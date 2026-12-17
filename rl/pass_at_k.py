"""pass@k of a model under each ablation: the unbiased estimators, one sampling record per
(item, condition), the per-split summary table and the markdown table comparing several models on
one split and condition. No file or command-line code here
(rl/run_pass_at_k.py writes the records, rl/plots.py draws them).

With c of n samples correct, both estimators are unbiased for any k, G <= n:
    pass@k            = 1 - C(n-c, k) / C(n, k)              at least one of k samples correct
    mixed group share = 1 - [C(c, G) + C(n-c, G)] / C(n, G)  a group of G has both rewards,
                                                              i.e. it gives GRPO any gradient
"""

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from math import comb

import torch

from evaluation.conditions import item_rng
from evaluation.data_loading import TwoHopItem
from evaluation.runner import score_one
from jspace import JSpace
from rl.config import PassAtKSettings
from rl.rollouts import RolloutGroup, condition_interventions, sample_group

PROMPT_FIELD = "prompt"     # the two-hop question; the only prompt GRPO trains on


def pass_at_k(c: int, n: int, k: int) -> float:
    """Chance that at least one of k samples drawn without replacement from n (c correct) is correct.
    ValueError if c is not in 0..n or k not in 1..n."""
    _check_counts(c, n, k, "k")
    return 1.0 - comb(n - c, k) / comb(n, k)


def mixed_group_share(c: int, n: int, group_size: int) -> float:
    """Chance that a group of group_size samples drawn without replacement from n (c correct) holds
    both a correct and a wrong one. ValueError if c is not in 0..n or group_size not in 1..n."""
    _check_counts(c, n, group_size, "G")
    return 1.0 - (comb(c, group_size) + comb(n - c, group_size)) / comb(n, group_size)


def _check_counts(c: int, n: int, size: int, name: str) -> None:
    if not 0 <= c <= n:
        raise ValueError(f"c = {c} correct must be in 0..n = {n}")
    if not 1 <= size <= n:
        raise ValueError(f"{name} = {size} must be in 1..n = {n}")


@dataclass(frozen=True)
class ItemRecord:
    """n samples of one item's two-hop prompt under one condition. asdict() is its JSON form and
    ItemRecord(**that) reads it back."""
    split: str
    name: str
    category: str
    bridge: str
    condition: str
    greedy_correct: bool        # score_one's exact match (EvalConfig seed and token budget), as run_eval
    n: int                      # samples drawn
    correct: int                # samples the reward scored correct
    first_lines: dict[str, int]  # distinct answer_line of the samples -> count, most common first


@dataclass(frozen=True)
class SamplingRun:
    """What every record of one pass@k run shares."""
    settings: PassAtKSettings
    temperature: float
    max_new_tokens: int         # EvalConfig.max_answer_tokens
    ablation_seed: int          # EvalConfig.seed, as in eval and training


def answer_line(text: str, eos_text: str | None) -> str:
    """The sample as `matches` reads it before lower-casing: EOS text dropped, leading whitespace
    stripped, first line, trimmed."""
    if eos_text:
        text = text.replace(eos_text, "")
    return text.strip().split("\n")[0].strip()


def record_from_group(split: str, condition: str, greedy_correct: bool, group: RolloutGroup,
                      eos_text: str | None) -> ItemRecord:
    """The ItemRecord of one sampled group."""
    lines = Counter(answer_line(t, eos_text) for t in group.texts)
    item = group.item
    return ItemRecord(split=split, name=item.name, category=item.category, bridge=item.bridge,
                      condition=condition, greedy_correct=bool(greedy_correct), n=len(group.rewards),
                      correct=sum(group.rewards), first_lines=dict(lines.most_common()))


def sampling_generator(device: torch.device, seed: int, item: TwoHopItem, condition: str) -> torch.Generator:
    """A generator on `device` seeded from (seed, item name, condition) through item_rng (a string
    seed, hashed with SHA-512 by `random`, not the salted hash()), so a record does not depend on
    item order, --limit or the other conditions."""
    return torch.Generator(device=device).manual_seed(item_rng(seed, item, condition).getrandbits(63))


RecordCallback = Callable[[int, ItemRecord], None]   # (0-based item index, its record)


def condition_records(js: JSpace, items: Sequence[TwoHopItem], split: str, condition: str, run: SamplingRun,
                      on_record: RecordCallback = lambda i, r: None) -> list[ItemRecord]:
    """One ItemRecord per item: greedy exact match from score_one, then n_samples completions from
    sample_group under the condition's ablation (built once per item, as in GRPO), each item with
    its own sampling_generator."""
    interventions_of = condition_interventions(js, condition, run.ablation_seed)
    records = []
    for i, item in enumerate(items):
        greedy = score_one(js, item, PROMPT_FIELD, condition, run.ablation_seed, run.max_new_tokens)["correct"]
        generator = sampling_generator(js.lm.device, run.settings.seed, item, condition)
        group = sample_group(js.lm, item, interventions_of(item), run.settings.n_samples, run.temperature,
                             run.max_new_tokens, generator)
        records.append(record_from_group(split, condition, greedy, group, js.lm.tokenizer.eos_token))
        on_record(i, records[-1])
    return records


@dataclass(frozen=True)
class ConditionSummary:
    """Means over the items of one split under one condition."""
    split: str
    condition: str
    items: int
    greedy_accuracy: float
    sample_accuracy: float          # mean of correct / n
    pass_at_k: dict[int, float]     # k -> mean pass@k
    mixed_share: dict[int, float]   # G -> mean mixed group share
    none_correct: float             # share of items with 0 of n correct
    all_correct: float              # share of items with n of n correct


def summarize(records: Sequence[ItemRecord], k_values: Sequence[int],
              group_sizes: Sequence[int]) -> list[ConditionSummary]:
    """One ConditionSummary per (split, condition), splits then conditions in order of first appearance."""
    keys = list(dict.fromkeys((r.split, r.condition) for r in records))
    return [_summary(s, c, [r for r in records if (r.split, r.condition) == (s, c)], k_values, group_sizes)
            for s, c in keys]


def _summary(split: str, condition: str, rs: list[ItemRecord], k_values: Sequence[int],
             group_sizes: Sequence[int]) -> ConditionSummary:
    def mean(values) -> float:
        return sum(values) / len(rs)
    return ConditionSummary(
        split=split, condition=condition, items=len(rs), greedy_accuracy=mean(r.greedy_correct for r in rs),
        sample_accuracy=mean(r.correct / r.n for r in rs),
        pass_at_k={k: mean(pass_at_k(r.correct, r.n, k) for r in rs) for k in k_values},
        mixed_share={g: mean(mixed_group_share(r.correct, r.n, g) for r in rs) for g in group_sizes},
        none_correct=mean(r.correct == 0 for r in rs), all_correct=mean(r.correct == r.n for r in rs),
    )


def format_summary(summaries: Sequence[ConditionSummary]) -> str:
    """A printable table: one row per (split, condition); columns items, greedy, mean sample accuracy,
    pass@k for each k, mixed share for each G, share of items 0/n and n/n correct."""
    if not summaries:
        return "(no records)"
    first = summaries[0]
    header = (["split", "condition", "items", "greedy", "sample"] + [f"pass@{k}" for k in first.pass_at_k]
              + [f"mixed@{g}" for g in first.mixed_share] + ["0/n", "n/n"])
    rows = [[s.split, s.condition, str(s.items)] + [f"{v:.2f}" for v in _row_values(s)] for s in summaries]
    widths = [max(len(row[i]) for row in [header, *rows]) for i in range(len(header))]

    def line(cells):
        return "  ".join(c.ljust(w) if i < 2 else c.rjust(w) for i, (c, w) in enumerate(zip(cells, widths)))
    return "\n".join(line(cells) for cells in [header, *rows])


def _row_values(s: ConditionSummary) -> list[float]:
    return [s.greedy_accuracy, s.sample_accuracy, *s.pass_at_k.values(), *s.mixed_share.values(),
            s.none_correct, s.all_correct]


# --- several models ----------------------------------------------------------------------

ModelSummaries = Mapping[str, Sequence[ConditionSummary]]     # model tag -> that model's summaries


def models_on_split(by_model: ModelSummaries, split: str) -> tuple[list[str], dict[str, dict[str, ConditionSummary]]]:
    """(conditions in order of first appearance across the models, {tag: {condition: summary}}) on one
    split, tags in the mapping's order. ValueError if there are no models, a model lacks the split, or
    a model lacks a condition another model has."""
    if not by_model:
        raise ValueError("no models given")
    grid = {tag: {s.condition: s for s in summaries if s.split == split} for tag, summaries in by_model.items()}
    conditions = list(dict.fromkeys(c for per_model in grid.values() for c in per_model))
    for tag, per_model in grid.items():
        if not per_model:
            raise ValueError(f"model {tag!r} has no summary for split {split!r}")
        missing = [c for c in conditions if c not in per_model]
        if missing:
            raise ValueError(f"model {tag!r} lacks condition(s) {missing} on split {split!r}")
    return conditions, grid


def pass_at_k_table(by_model: ModelSummaries, split: str, condition: str, labels: Mapping[str, str]) -> str:
    """A markdown table of one split and condition: one row per model (labels[tag], in the mapping's
    order); columns greedy, pass@k for every k of the first model's summary, share of questions with
    0 of n right; two decimals. ValueError as models_on_split, or if no model has the condition."""
    conditions, grid = models_on_split(by_model, split)
    if condition not in conditions:
        raise ValueError(f"no model has condition {condition!r} on split {split!r}; they have {conditions}")
    rows = {tag: per_model[condition] for tag, per_model in grid.items()}
    ks = list(next(iter(rows.values())).pass_at_k)
    header = ["model", "greedy", *(f"pass@{k}" for k in ks), "0 of n right"]
    body = [[labels[tag], *(f"{v:.2f}" for v in (s.greedy_accuracy, *(s.pass_at_k[k] for k in ks), s.none_correct))]
            for tag, s in rows.items()]
    rule = "|" + "|".join(["---"] * len(header)) + "|"
    return "\n".join([_markdown_row(header), rule, *map(_markdown_row, body)])


def _markdown_row(cells: Sequence[str]) -> str:
    return "| " + " | ".join(cells) + " |"
