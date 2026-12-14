"""Turn a LensComparison into table rows, the extremes text and the summary dict. Pure: no files."""

import torch

from analysis.lens_cosine import (
    LensComparison, group_stats, layer_quantiles, percentiles, rank_order, token_columns, token_ranks,
)
from analysis.tokens import TrackedToken, ids_of_role

LAYER_HEADER = ("rank", "token_id", "token", "cosine", "norm_ratio", "role")
TRACKED_HEADER = ("layer", "role", "word", "token_id", "token", "cosine", "norm_ratio", "rank", "percentile")
UNTRACKED = ""      # role column of a token in no tracked group


def _fmt(value: float) -> str:
    return f"{value:.6f}"


def layer_rows(cmp: LensComparison, row: int, texts: list[str],
               tracked: dict[int, TrackedToken]) -> list[tuple]:
    """One layer's rows (LAYER_HEADER), sorted by increasing cosine; rank 0 = lowest. `row` indexes
    cmp.layers; `texts[i]` is the shown text of cmp.token_ids[i]."""
    order = rank_order(cmp.cosine[row]).tolist()
    cosine, ratio = cmp.cosine[row].tolist(), cmp.norm_ratio[row].tolist()
    rows = []
    for rank, col in enumerate(order):
        token_id = cmp.token_ids[col]
        role = tracked[token_id].role if token_id in tracked else UNTRACKED
        rows.append((rank, token_id, texts[col], _fmt(cosine[col]), _fmt(ratio[col]), role))
    return rows


def extremes_text(cmp: LensComparison, texts: list[str], n: int, title: str) -> str:
    """For every layer, the n lowest- and n highest-cosine tokens, one per line."""
    lines = [title, "rank  cosine  norm_ratio  token_id  token", ""]
    for row, layer in enumerate(cmp.layers):
        order = rank_order(cmp.cosine[row]).tolist()
        for label, ranks in (("lowest", range(n)), ("highest", range(len(order) - n, len(order)))):
            lines.append(f"layer {layer:02d}, {n} {label}:")
            lines += [_extreme_line(cmp, row, rank, order[rank], texts) for rank in ranks]
            lines.append("")
    return "\n".join(lines)


def _extreme_line(cmp: LensComparison, row: int, rank: int, col: int, texts: list[str]) -> str:
    return (f"  {rank:6d}  {cmp.cosine[row, col]:+.4f}  {cmp.norm_ratio[row, col]:.4f}  "
            f"{cmp.token_ids[col]:6d}  {texts[col]}")


def tracked_rows(cmp: LensComparison, tracked: dict[int, TrackedToken], texts: list[str]) -> list[tuple]:
    """TRACKED_HEADER rows: one per (layer, tracked token), layers in order, tokens in tracked order."""
    ids = list(tracked)
    columns = token_columns(cmp, ids)
    ranks = token_ranks(cmp)[:, columns]
    cosine, ratio = cmp.cosine[:, columns].tolist(), cmp.norm_ratio[:, columns].tolist()
    pct = percentiles(ranks, len(cmp.token_ids)).tolist()
    rows = []
    for row, layer in enumerate(cmp.layers):
        for i, (token_id, col) in enumerate(zip(ids, columns.tolist())):
            tok = tracked[token_id]
            rows.append((layer, tok.role, tok.word, token_id, texts[col], _fmt(cosine[row][i]),
                         _fmt(ratio[row][i]), int(ranks[row, i]), f"{pct[row][i]:.3f}"))
    return rows


def all_group_stats(cmp: LensComparison, tracked: dict[int, TrackedToken], groups) -> dict[str, dict]:
    """{group: group_stats over its tracked tokens} for each group name in `groups` that has tokens."""
    ids = {group: ids_of_role(tracked, group) for group in groups}
    return {group: group_stats(cmp, group_ids) for group, group_ids in ids.items() if group_ids}


def comparison_summary(pair: tuple[str, str], cmp: LensComparison, quantiles,
                       stats: dict[str, dict]) -> dict:
    """The summary entry of one comparison: its lenses, layers, whole-vocabulary quantiles and group stats."""
    return {"lens_a": pair[0], "lens_b": pair[1], "layers": cmp.layers, "n_tokens": len(cmp.token_ids),
            "quantiles": _str_keys(layer_quantiles(cmp, quantiles)), "group_stats": _str_keys(stats),
            "nonfinite_cosines": int((~torch.isfinite(cmp.cosine)).sum())}


def group_summary(groups: dict[str, list[str]], tracked: dict[int, TrackedToken],
                  tokenless: dict[str, list[str]]) -> dict:
    """{group: {"n_words", "n_tokens", "n_words_without_tokens", "words_without_tokens"}}."""
    return {group: {"n_words": len(words), "n_tokens": len(ids_of_role(tracked, group)),
                    "n_words_without_tokens": len(tokenless[group]), "words_without_tokens": tokenless[group]}
            for group, words in groups.items()}


def stats_and_quantiles(entry: dict) -> tuple[dict[str, dict[int, dict]], dict[int, dict[float, float]]]:
    """(group stats, whole-vocabulary quantiles) of one comparison_summary entry read back from JSON, with
    the keys all_group_stats and layer_quantiles give: int layers, float quantiles."""
    stats = {group: {int(layer): values for layer, values in layers.items()}
             for group, layers in entry["group_stats"].items()}
    quantiles = {int(layer): {float(q): value for q, value in qs.items()} for layer, qs in entry["quantiles"].items()}
    return stats, quantiles


def _str_keys(value):
    """Nested dicts with every key a string (JSON object keys), values unchanged."""
    if isinstance(value, dict):
        return {str(key): _str_keys(inner) for key, inner in value.items()}
    return value
