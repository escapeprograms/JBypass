"""Per-prompt J-lens values: for every prompt and every real vocabulary token, the linear J-lens
activation in z units of the reference statistics, averaged over the band layers, then reduced over
the prompt's positions (`REDUCERS`).

The question span of a prompt is its real tokens from the end of its prefix onwards; the prefix is
the text up to and including the first ":" ("Fact:"), counted with the model's own tokenizer.
"""

from collections.abc import Callable, Sequence

import torch
from torch import Tensor

from evaluation.conditions import per_row_interventions
from jspace import ReadoutStats
from jspace.vectors import lens_activations
from model.inference import encode, forward_residuals, position_ids

PREFIX_END = ":"   # the prefix is the prompt up to and including its first PREFIX_END


def final_token(z: Tensor, span: Tensor) -> Tensor:
    """[B, V]: the last column (padding is on the left, so it is every row's last real token)."""
    return z[:, -1]


def span_max(z: Tensor, span: Tensor) -> Tensor:
    """[B, V]: the max over each row's question span (span [B, T] bool); other positions never win."""
    return z.masked_fill(~span[:, :, None], float("-inf")).amax(dim=1)


# Position reducer: (band-mean z [B, T, V], question span [B, T] bool) -> [B, V].
Reducer = Callable[[Tensor, Tensor], Tensor]
REDUCERS: dict[str, Reducer] = {"final_token": final_token, "span_max": span_max}


def prefix_length(tokenizer, prompt: str) -> int:
    """Tokens of the prompt's prefix (up to and including its first PREFIX_END, no special tokens).
    Raises ValueError if the prompt has no PREFIX_END, the prefix's tokens are not the first tokens
    of the prompt, or nothing follows the prefix."""
    end = prompt.find(PREFIX_END)
    if end < 0:
        raise ValueError(f"prompt has no {PREFIX_END!r} ending its prefix: {prompt!r}")
    prefix_ids = tokenizer(prompt[:end + 1], add_special_tokens=False).input_ids
    prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
    if prompt_ids[:len(prefix_ids)] != prefix_ids or len(prompt_ids) == len(prefix_ids):
        raise ValueError(f"the prefix of {prompt!r} is not followed by a question in its own tokens")
    return len(prefix_ids)


def question_span(attention_mask: Tensor, prefix_lengths: Tensor) -> Tensor:
    """[B, T] bool: real tokens whose position (counted from the row's first real token) is at or
    after the row's prefix length."""
    positions = position_ids(attention_mask)
    return attention_mask.bool() & (positions >= prefix_lengths.to(positions.device)[:, None])


def band_statistics(stats: ReadoutStats, band: Sequence[int], n_vocab: int, device) -> tuple[Tensor, Tensor]:
    """(mean, std) [len(band), n_vocab] fp32 on device, rows in band order. Raises ValueError if
    the statistics lack a band layer."""
    missing = [layer for layer in band if layer not in stats.layers]
    if missing:
        raise ValueError(f"readout stats have no band layers {missing} (have {stats.layers})")
    rows = [stats.layers.index(layer) for layer in band]
    return stats.mean[rows, :n_vocab].to(device).float(), stats.std[rows, :n_vocab].to(device).float()


def band_mean_z(js, W: Tensor, resids: dict[int, Tensor], mean: Tensor, std: Tensor, start: int) -> Tensor:
    """[B, T - start, V]: the J-lens activations of columns start.. in z units, averaged over the
    band layers. Keeps one running sum, not every layer."""
    total = None
    for row, layer in enumerate(js.band):
        z = lens_activations(js.lens, W, resids[layer][:, start:], layer).sub_(mean[row]).div_(std[row])
        total = z if total is None else total.add_(z)
        del z
    return total.div_(len(js.band))


@torch.no_grad()
def batch_activations(js, W: Tensor, items, condition: str, positions: Sequence[str], mean: Tensor,
                      std: Tensor, seed) -> dict[str, Tensor]:
    """{position: [len(items), V] fp32 on CPU} for one batch of items under `condition`."""
    enc = encode(js.lm, [item.prompt for item in items])
    prefix = torch.tensor([prefix_length(js.lm.tokenizer, item.prompt) for item in items])
    span = question_span(enc.attention_mask, prefix)
    start = int(span.any(0).int().argmax())
    interventions = [per_row_interventions(js, items, enc, condition, seed)]
    resids = forward_residuals(js.lm, enc, js.band, interventions)
    z = band_mean_z(js, W, resids, mean, std, start)
    return {name: REDUCERS[name](z, span[:, start:]).cpu() for name in positions}


@torch.no_grad()
def prompt_activations(js, items, condition: str, positions: Sequence[str], stats: ReadoutStats,
                       batch_size: int, seed) -> dict[str, Tensor]:
    """{position: X [len(items), n_vocab] fp32 on CPU}, row i for items[i], n_vocab =
    len(tokenizer) (W_U's padding rows left out): each prompt's band-mean z of every J-lens
    activation (z = (a - mean) / std with `stats`), reduced by REDUCERS[position], with `condition`'s
    interventions (evaluation.conditions) applied per row. `batch_size` prompts per forward pass."""
    n_vocab = len(js.lm.tokenizer)
    W = js.lm.unembedding_matrix[:n_vocab].float()   # once: lens_activations' own .float() is then a no-op
    mean, std = band_statistics(stats, js.band, n_vocab, W.device)
    parts: dict[str, list[Tensor]] = {name: [] for name in positions}
    for start in range(0, len(items), batch_size):
        batch = batch_activations(js, W, items[start:start + batch_size], condition, positions, mean, std, seed)
        for name, values in batch.items():
            parts[name].append(values)
    return {name: torch.cat(chunks) for name, chunks in parts.items()}
