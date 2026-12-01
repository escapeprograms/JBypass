"""Per-layer comparison of two J-lenses: for every token t and layer l, the cosine between
W_U[t] @ J_l under lens a and under lens b, and the length ratio |v_b| / |v_a|. Torch only, no files.

Percentile rank: a token's position in its layer's ascending cosine order, as 100 * rank / (n - 1);
0 = the least similar token, 100 = the most similar."""

from dataclasses import dataclass

import torch

from jspace import lens_vectors


@dataclass(frozen=True)
class LensComparison:
    layers: list[int]
    token_ids: list[int]
    cosine: torch.Tensor        # [n_layers, n_tokens] fp32 on CPU, cos(W_U[t] J_a, W_U[t] J_b)
    norm_ratio: torch.Tensor    # [n_layers, n_tokens] fp32 on CPU, |W_U[t] J_b| / |W_U[t] J_a|


def shared_layers(lens_a, lens_b) -> list[int]:
    """Sorted layers both lenses have a J matrix for."""
    return sorted(set(lens_a.jacobians) & set(lens_b.jacobians))


def compare_lenses(lens_a, lens_b, W_U: torch.Tensor, token_ids: list[int], layers: list[int],
                   chunk_tokens: int) -> LensComparison:
    """Cosine and norm ratio of every token's J-lens vector under the two lenses, at each layer,
    computed `chunk_tokens` tokens at a time on W_U's device and gathered on CPU. A zero-length
    vector gives NaN / inf (not hidden)."""
    cosine = torch.empty(len(layers), len(token_ids))
    ratio = torch.empty(len(layers), len(token_ids))
    for row, layer in enumerate(layers):
        for start in range(0, len(token_ids), chunk_tokens):
            chunk = token_ids[start:start + chunk_tokens]
            cos, rat = _chunk_measures(lens_a, lens_b, W_U, chunk, layer)
            cosine[row, start:start + len(chunk)] = cos
            ratio[row, start:start + len(chunk)] = rat
    return LensComparison(list(layers), list(token_ids), cosine, ratio)


def _chunk_measures(lens_a, lens_b, W_U, chunk: list[int], layer: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(cosine, |v_b| / |v_a|) of the chunk's vectors at one layer, on CPU. The cosine is clipped
    to [-1, 1] against rounding only; NaN stays NaN."""
    v_a = lens_vectors(lens_a, W_U, chunk, [layer])[layer]
    v_b = lens_vectors(lens_b, W_U, chunk, [layer])[layer]
    norm_a, norm_b = v_a.norm(dim=1), v_b.norm(dim=1)
    cosine = ((v_a * v_b).sum(dim=1) / (norm_a * norm_b)).clamp(-1.0, 1.0)
    return cosine.cpu(), (norm_b / norm_a).cpu()


def rank_order(values: torch.Tensor) -> torch.Tensor:
    """Indices that sort a 1-D tensor ascending; equal values keep their original order."""
    return torch.sort(values, stable=True).indices


def token_ranks(cmp: LensComparison) -> torch.Tensor:
    """[n_layers, n_tokens] long: each token's rank in its layer's rank_order (0 = lowest cosine)."""
    ranks = torch.empty(cmp.cosine.shape, dtype=torch.long)
    positions = torch.arange(cmp.cosine.shape[1])
    for row in range(len(cmp.layers)):
        ranks[row, rank_order(cmp.cosine[row])] = positions
    return ranks


def percentiles(ranks: torch.Tensor, n_tokens: int) -> torch.Tensor:
    """Percentile rank 100 * rank / (n_tokens - 1) of ranks among n_tokens tokens (fp64)."""
    return 100.0 * ranks.double() / (n_tokens - 1)


def layer_quantiles(cmp: LensComparison, quantiles) -> dict[int, dict[float, float]]:
    """{layer: {q: the q-quantile of that layer's cosine over every token}} (linear interpolation)."""
    q = torch.tensor(list(quantiles), dtype=torch.float64)
    values = torch.quantile(cmp.cosine.double(), q, dim=1)     # [n_quantiles, n_layers]
    return {layer: {float(qi): float(values[i, row]) for i, qi in enumerate(q)}
            for row, layer in enumerate(cmp.layers)}


def group_stats(cmp: LensComparison, token_ids: list[int]) -> dict[int, dict]:
    """{layer: {"median_cosine", "mean_percentile", "n_tokens"}} over the given tokens (which must
    be in cmp.token_ids); percentiles are over every compared token. The median interpolates
    like layer_quantiles (mean of the two middle values for an even count)."""
    columns = token_columns(cmp, token_ids)
    pct = percentiles(token_ranks(cmp)[:, columns], len(cmp.token_ids))
    medians = torch.quantile(cmp.cosine[:, columns].double(), 0.5, dim=1)
    return {layer: {"median_cosine": float(medians[row]), "mean_percentile": float(pct[row].mean()),
                    "n_tokens": len(columns)}
            for row, layer in enumerate(cmp.layers)}


def token_columns(cmp: LensComparison, token_ids: list[int]) -> torch.Tensor:
    """Column of each token id in the comparison's tensors; an id not compared raises KeyError."""
    column_of = {tid: col for col, tid in enumerate(cmp.token_ids)}
    return torch.tensor([column_of[tid] for tid in token_ids], dtype=torch.long)
