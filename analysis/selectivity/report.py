"""What the selectivity runs write, built from tensors and labels (no file access): token rankings,
tokens.csv rows, summary pieces, the held-out eval lists, and the comparison of two saved runs."""

import statistics
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from analysis.selectivity.groups import ItemGroups
from analysis.selectivity.kinds import kind_of
from analysis.selectivity.scores import Groups, bridge_deviations, leave_subject_out
from analysis.tokens import token_texts

TOKENS_HEADER = ["bridge", "rank", "token_id", "token", "score", "threshold", "selective", "kind"]
COMPARE_HEADER = ["bridge", "direction", "token_id", "token", "kind", "score_a", "score_b",
                  "threshold_a", "threshold_b"]
GAINED, LOST = "gained", "lost"   # selective in b and not in a; in a and not in b


def _fmt(value: float) -> str:
    return f"{float(value):.6f}"


# ---- rankings -------------------------------------------------------------------------------

def top_ids(row: Tensor, n: int) -> Tensor:
    """The ids of the n highest values of row [V], best first; NaN is never ranked (+-inf is)."""
    valid = ~row.isnan()
    ranked = torch.where(valid, row, torch.tensor(float("-inf")))
    return ranked.topk(min(n, int(valid.sum()))).indices


def top_finite_ids(row: Tensor, n: int) -> list[int]:
    """The ids of the n highest finite values of row [V], best first (NaN and +-inf never ranked)."""
    finite = row.isfinite()
    ranked = torch.where(finite, row, torch.tensor(float("-inf")))
    return ranked.topk(min(n, int(finite.sum()))).indices.tolist()


def selective_ids(row: Tensor, threshold: float) -> list[int]:
    """Ids whose value is above threshold, best first (NaN never)."""
    ids = torch.nonzero(row > threshold).squeeze(1)
    return ids[row[ids].argsort(descending=True)].tolist()


def own_token_rank(row: Tensor, variant_ids: Sequence[int]) -> int | None:
    """0-based rank of the bridge's best variant among row's non-NaN values (number of values
    strictly above it); None when every variant is NaN (masked)."""
    values = row[list(variant_ids)]
    values = values[~values.isnan()]
    if len(values) == 0:
        return None
    return int((row > values.max()).sum())


# ---- per-run outputs ------------------------------------------------------------------------

def token_rows(bridge: str, row: Tensor, threshold: float, n_top: int, kinds: dict[int, str], tokenizer) -> list[list]:
    """tokens.csv rows of one bridge: every token in its top n_top by score or selective, by rank
    (selective tokens are a prefix of the ranking). selective is 1 or 0."""
    n = max(n_top, int((row > threshold).sum()))
    ids = top_ids(row, n).tolist()
    texts = token_texts(tokenizer, ids)
    return [[bridge, rank, i, text, _fmt(row[i]), _fmt(threshold), int(bool(row[i] > threshold)), kind_of(kinds, i)]
            for rank, (i, text) in enumerate(zip(ids, texts))]


def _mean_median(counts: list[int]) -> dict:
    return {"n_bridges": len(counts), "mean": statistics.fmean(counts) if counts else None,
            "median": statistics.median(counts) if counts else None}


def selective_aggregates(counts: dict[str, int], train_bridges: set[str]) -> dict:
    """{all, train, other: {n_bridges, mean, median}} of the selective counts (bridge -> count)."""
    return {"all": _mean_median(list(counts.values())),
            "train": _mean_median([c for b, c in counts.items() if b in train_bridges]),
            "other": _mean_median([c for b, c in counts.items() if b not in train_bridges])}


def kind_counts(selective: dict[str, list[int]], kinds: dict[str, dict[int, str]]) -> dict[str, int]:
    """{kind: selective tokens of that kind}, over every bridge (selective: bridge -> ids)."""
    counter = Counter(kind_of(kinds[b], i) for b, ids in selective.items() for i in ids)
    return dict(sorted(counter.items()))


# ---- eval lists -----------------------------------------------------------------------------

def subject_lists(x: Tensor, groups: Groups, bridge: int, masked: Sequence[int], min_others: int,
                  chunk_tokens: int, max_list: int) -> dict[int, list[int]]:
    """{subject: the max_list best token ids of the bridge's held-out score}: for each subject of
    the bridge's usable rows, the mean deviation over the bridge's OTHER subjects' rows, with the
    masked ids set to NaN; only finite values are ranked. A subject with no other subject is absent."""
    rows, e = bridge_deviations(x, groups, bridge, min_others, chunk_tokens)
    held_out = leave_subject_out(e, groups.subject[rows])
    lists = {}
    for subject, scores in held_out.items():
        scores[list(masked)] = float("nan")
        lists[subject] = top_finite_ids(scores, max_list)
    return lists


def selective_lists(x: Tensor, labelled: ItemGroups, bridges: Sequence[int], masked: Sequence[Sequence[int]],
                    min_others: int, chunk_tokens: int, max_list: int) -> dict[str, list[int]]:
    """{item name: ranked token ids} for every item of the given bridges whose subject has a held-out
    list (subject_lists); masked[b]: the ids masked for bridge b."""
    names = list(labelled.rows)
    ranked = {}
    for b in bridges:
        lists = subject_lists(x, labelled.groups, b, masked[b], min_others, chunk_tokens, max_list)
        for row in torch.nonzero(labelled.groups.bridge == b).squeeze(1).tolist():
            subject = int(labelled.groups.subject[row])
            if subject in lists:
                ranked[names[row]] = lists[subject]
    return ranked


# ---- comparison of two saved runs -----------------------------------------------------------

@dataclass(frozen=True, eq=False)
class SavedRun:
    """A run as written: bridges [n_bridges]; scores [n_bridges, V] (fp16); thresholds and scored
    [n_bridges]; selective[b]: selective ids, best first; tokens: (bridge, id) -> (text, kind) from
    tokens.csv."""
    bridges: list[str]
    scores: Tensor
    thresholds: Tensor
    scored: Tensor
    selective: list[list[int]]
    tokens: dict[tuple[str, int], tuple[str, str]]


def saved_run(payload: dict, csv_rows: list[list[str]]) -> SavedRun:
    """A SavedRun from scores.pt's dict and tokens.csv's rows (header first)."""
    header = csv_rows[0]
    col = {name: header.index(name) for name in ("bridge", "token_id", "token", "kind")}
    tokens = {(r[col["bridge"]], int(r[col["token_id"]])): (r[col["token"]], r[col["kind"]]) for r in csv_rows[1:]}
    return SavedRun(list(payload["bridges"]), payload["scores"], payload["thresholds"], payload["scored"],
                    [list(ids) for ids in payload["selective"]], tokens)


def _compare_rows(bridge: str, direction: str, ids: list[int], source: SavedRun, a: SavedRun, b: SavedRun) -> list[list]:
    ia, ib = a.bridges.index(bridge), b.bridges.index(bridge)
    return [[bridge, direction, i, *source.tokens[(bridge, i)], _fmt(a.scores[ia, i]), _fmt(b.scores[ib, i]),
             _fmt(a.thresholds[ia]), _fmt(b.thresholds[ib])] for i in ids]


def shared_bridges(a: SavedRun, b: SavedRun) -> list[str]:
    """Bridges scored in both runs, in a's order."""
    scored_b = {name for name, s in zip(b.bridges, b.scored.tolist()) if s}
    return [name for name, s in zip(a.bridges, a.scored.tolist()) if s and name in scored_b]


def compare_runs(a: SavedRun, b: SavedRun) -> tuple[list[list], dict]:
    """(COMPARE_HEADER rows, summary) for runs a and b: per bridge scored in both, the tokens
    selective in b only (gained) and in a only (lost); text and kind from the run they are selective in."""
    rows, per_bridge, by_kind = [], {}, {GAINED: Counter(), LOST: Counter()}
    for bridge in shared_bridges(a, b):
        sel_a, sel_b = a.selective[a.bridges.index(bridge)], b.selective[b.bridges.index(bridge)]
        set_a, set_b = set(sel_a), set(sel_b)
        gained, lost = [i for i in sel_b if i not in set_a], [i for i in sel_a if i not in set_b]
        rows += _compare_rows(bridge, GAINED, gained, b, a, b) + _compare_rows(bridge, LOST, lost, a, a, b)
        by_kind[GAINED].update(b.tokens[(bridge, i)][1] for i in gained)
        by_kind[LOST].update(a.tokens[(bridge, i)][1] for i in lost)
        per_bridge[bridge] = {"selective_a": len(sel_a), "selective_b": len(sel_b),
                              "both": len(set_a & set_b), GAINED: len(gained), LOST: len(lost)}
    totals = {key: sum(c[key] for c in per_bridge.values())
              for key in ("selective_a", "selective_b", "both", GAINED, LOST)}
    summary = {"bridges": per_bridge, "totals": totals, "gained_by_kind": dict(sorted(by_kind[GAINED].items())),
               "lost_by_kind": dict(sorted(by_kind[LOST].items())), "not_scored_in_both": _unshared(a, b)}
    return rows, summary


def _unshared(a: SavedRun, b: SavedRun) -> list[str]:
    """Bridges scored in exactly one of the runs, sorted."""
    scored = [{n for n, s in zip(run.bridges, run.scored.tolist()) if s} for run in (a, b)]
    return sorted(scored[0] ^ scored[1])
