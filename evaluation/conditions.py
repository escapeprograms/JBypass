"""Ablation conditions. Each builder takes (js, item, enc, rng) and returns a sequence
of `model.hooks.Intervention`s, `()` for the clean run. `enc` is the current token
sequence (`model.inference.Encoded`, one row). Add a new condition by writing a builder
and registering it in CONDITIONS. Training uses the same builders (finetune/ablated.py).

  none          clean model
  bridge        project out the bridge's J-lens vectors over the band   (the intervention)
  wrong_bridge  same for item.swap_to, another bridge of the same kind  (specificity control)
  bridge_clamp  lower the bridge's J-lens readout over the band to its reference level
                mu + z*sigma (readout statistics, z = JSpaceConfig.clamp_z) only where it
                exceeds it; other positions untouched                    (in-distribution ablation)
  wrong_bridge_clamp
                same clamp for item.swap_to                             (specificity control)
  random_tok    same number of J-lens vectors of random word tokens     (Mrand-style control)
  random_dir    same number of random Gaussian directions               (any-ablation control)
  topk_light / topk_medium / topk_heavy
                paper's ablation: top-k active J-lens vectors per position, excluding
                the clean pass's top-k output tokens, over the first third / two
                thirds / all of the band                                (positive control)

The clamp conditions need `js.readout_stats` (python -m evaluation.run_readout_stats);
NEEDS_STATS names them.

Three-hop items (item.bridge2 set) also get BRIDGE2_CONDITIONS, the same ablations aimed at
the second bridge or at both bridges at once (one joint projection / clamp over the union of
their token variants); random controls are sized from the same token count:
  bridge2 / wrong_bridge2 / bridge2_clamp / wrong_bridge2_clamp / random_tok_bridge2 / random_dir_bridge2
  both_bridges / wrong_both_bridges / both_bridges_clamp / wrong_both_bridges_clamp /
  random_tok_both / random_dir_both
wrong_* use item.swap_to2 (and item.swap_to for both). applicable_conditions drops them for
two-hop items; ALL_CONDITIONS is every builder by name.

Conditions that need per-run data (a file, a sweep size) are not registered here: their
builders are made at run time (make_bridge_plus_builder; evaluation/selective.py) and passed
as `builders` to interventions_for_item / per_row_interventions / runner.evaluate.
"""

import random
from collections.abc import Callable, Collection, Mapping, Sequence

import torch

from evaluation.data_loading import TwoHopItem
from jspace import (
    JSpace, ProjectOut, ReadoutClamp, ReadoutStats, TopKAblation, band_prefix, lens_vectors, token_variants,
)
from jspace.config import JSpaceConfig
from model.hooks import Intervention, PerRow
from model.inference import Encoded, InterventionsFor, forward_logits

Builder = Callable[[JSpace, TwoHopItem, Encoded, random.Random], Sequence[Intervention]]


def item_rng(seed, item: TwoHopItem, condition: str) -> random.Random:
    """The per-item random source for a condition; one seeding rule for eval and training."""
    return random.Random(f"{seed}-{item.name}-{condition}")


def build_none(js, item, enc, rng):
    return ()


def build_bridge(js, item, enc, rng):
    return (_project_words(js, (item.bridge,)),)


def build_wrong_bridge(js, item, enc, rng):
    return (_project_words(js, (item.swap_to,)),)


def build_bridge_clamp(js, item, enc, rng):
    return (_clamp_words(js, (item.bridge,)),)


def build_wrong_bridge_clamp(js, item, enc, rng):
    return (_clamp_words(js, (item.swap_to,)),)


def build_random_tok(js, item, enc, rng):
    n = len(token_variants(js.lm.tokenizer, item.bridge))
    return (_random_token_ablation(js, n, rng),)


def build_random_dir(js, item, enc, rng):
    n = len(token_variants(js.lm.tokenizer, item.bridge))
    return (_random_direction_ablation(js, n, rng),)


# Which words a three-hop builder targets: item -> words.
Words = Callable[[TwoHopItem], Sequence[str]]


def second_bridge(item: TwoHopItem) -> tuple[str, ...]:
    return (item.bridge2,)


def both_bridges(item: TwoHopItem) -> tuple[str, ...]:
    return (item.bridge, item.bridge2)


def second_swap(item: TwoHopItem) -> tuple[str, ...]:
    return (item.swap_to2,)


def both_swaps(item: TwoHopItem) -> tuple[str, ...]:
    return (item.swap_to, item.swap_to2)


def make_project_builder(words: Words) -> Builder:
    """Project out the J-lens vectors of every word in words(item), jointly, over the band."""
    def build_project(js, item, enc, rng):
        return (_project_words(js, words(item)),)
    return build_project


def make_clamp_builder(words: Words) -> Builder:
    """Clamp the readout of every word in words(item) to its reference cap, over the band."""
    def build_clamp(js, item, enc, rng):
        return (_clamp_words(js, words(item)),)
    return build_clamp


def make_random_tok_builder(words: Words) -> Builder:
    """random_tok sized to the token variants of words(item)."""
    def build_random_tok_for(js, item, enc, rng):
        return (_random_token_ablation(js, len(_words_ids(js, words(item))), rng),)
    return build_random_tok_for


def make_random_dir_builder(words: Words) -> Builder:
    """random_dir sized to the token variants of words(item)."""
    def build_random_dir_for(js, item, enc, rng):
        return (_random_direction_ablation(js, len(_words_ids(js, words(item))), rng),)
    return build_random_dir_for


# Extra token ids to ablate alongside the bridge: (js, item, rng) -> ids.
ExtraIds = Callable[[JSpace, TwoHopItem, random.Random], Sequence[int]]


def make_bridge_plus_builder(extra_ids: ExtraIds, vectors: Mapping[int, torch.Tensor] | None = None) -> Builder:
    """Project out, jointly over the band, the bridge's J-lens vectors plus those of
    extra_ids(js, item, rng) (repeats dropped), plus the fixed `vectors` ({layer: [k, d]},
    every band layer) when given. With no extra ids and no vectors this is `bridge`."""
    # TODO(debt): the builder (one QR per band layer) reruns at every decode step; cache it per
    # item if an eval with many extra ids is slow.
    def build_bridge_plus(js, item, enc, rng):
        ids = list(dict.fromkeys([*_word_ids(js, item.bridge), *extra_ids(js, item, rng)]))
        if vectors is None:
            return (_project_ids(js, ids),)
        return (_project_ids_and_vectors(js, ids, vectors),)
    return build_bridge_plus


def make_topk_builder(fraction: float) -> Builder:
    def build_topk(js, item, enc, rng):
        exclude = _clean_top_tokens_mask(js, enc, js.cfg.ablation_exclude_top_k)
        layers = band_prefix(js.band, fraction)
        return (TopKAblation(js, layers, js.cfg.ablation_top_k, exclude),)
    return build_topk


CONDITIONS: dict[str, Builder] = {
    "none": build_none,
    "bridge": build_bridge,
    "wrong_bridge": build_wrong_bridge,
    "bridge_clamp": build_bridge_clamp,
    "wrong_bridge_clamp": build_wrong_bridge_clamp,
    "random_tok": build_random_tok,
    "random_dir": build_random_dir,
}
# TODO(debt): strengths are read from the default JSpaceConfig at import time, so a
# `jspace.ablation_strengths` override in run.yaml is not seen here (topk_* keep the defaults).
for _name, _fraction in JSpaceConfig().ablation_strengths:
    CONDITIONS[f"topk_{_name}"] = make_topk_builder(_fraction)

# Conditions that only exist for items with a second bridge (item.bridge2 set).
# TODO(debt-003): one registry per extra bridge; a tuple of bridges would need one.
BRIDGE2_CONDITIONS: dict[str, Builder] = {
    "bridge2": make_project_builder(second_bridge),
    "wrong_bridge2": make_project_builder(second_swap),
    "bridge2_clamp": make_clamp_builder(second_bridge),
    "wrong_bridge2_clamp": make_clamp_builder(second_swap),
    "random_tok_bridge2": make_random_tok_builder(second_bridge),
    "random_dir_bridge2": make_random_dir_builder(second_bridge),
    "both_bridges": make_project_builder(both_bridges),
    "wrong_both_bridges": make_project_builder(both_swaps),
    "both_bridges_clamp": make_clamp_builder(both_bridges),
    "wrong_both_bridges_clamp": make_clamp_builder(both_swaps),
    "random_tok_both": make_random_tok_builder(both_bridges),
    "random_dir_both": make_random_dir_builder(both_bridges),
}
ALL_CONDITIONS: dict[str, Builder] = {**CONDITIONS, **BRIDGE2_CONDITIONS}

# Conditions whose builders read js.readout_stats.
NEEDS_STATS = frozenset({"bridge_clamp", "wrong_bridge_clamp", "bridge2_clamp", "wrong_bridge2_clamp",
                         "both_bridges_clamp", "wrong_both_bridges_clamp"})


def applicable_conditions(item: TwoHopItem, conditions) -> list[str]:
    """The conditions in `conditions` that exist for the item: BRIDGE2_CONDITIONS only when
    item.bridge2 is set; every other condition is kept."""
    return [c for c in conditions if c not in BRIDGE2_CONDITIONS or item.bridge2 is not None]


def interventions_for_item(js, item: TwoHopItem, condition: str, seed: int,
                           builders: Mapping[str, Builder] = ALL_CONDITIONS) -> InterventionsFor:
    """enc -> the condition's interventions on that sequence, built by builders[condition]
    (default: every registered condition). A fresh item_rng on every call, so random
    ablations stay fixed across decode steps."""
    def interventions_for(enc: Encoded) -> Sequence[Intervention]:
        return builders[condition](js, item, enc, item_rng(seed, item, condition))
    return interventions_for


def per_row_interventions(js, items: Sequence[TwoHopItem], enc: Encoded, condition: str, seed,
                          builders: Mapping[str, Builder] = ALL_CONDITIONS) -> PerRow:
    """One PerRow for a batch: row i gets builders[condition] for items[i], built on its own
    row of enc (left padding included) and seeded by item_rng(seed, item, condition) as in eval."""
    rows = [builders[condition](js, item, _encoded_row(enc, i), item_rng(seed, item, condition))
            for i, item in enumerate(items)]
    return PerRow(rows)


def _encoded_row(enc: Encoded, i: int) -> Encoded:
    """Row i of enc as a one-row Encoded."""
    return Encoded(enc.input_ids[i:i + 1], enc.attention_mask[i:i + 1])


def require_stats(js) -> ReadoutStats:
    """js.readout_stats, or a ValueError saying how to get them."""
    if js.readout_stats is None:
        raise ValueError("this condition needs readout statistics: run "
                         "`python -m evaluation.run_readout_stats` or pass --stats_path")
    return js.readout_stats


def _word_ids(js, word: str) -> list[int]:
    """The word's single-token variants; raises if it has none."""
    ids = token_variants(js.lm.tokenizer, word)
    if not ids:
        raise ValueError(f"{word!r} has no single-token spelling; the J-lens cannot read it")
    return ids


def _words_ids(js, words: Sequence[str]) -> list[int]:
    """Every word's single-token variants, in order, without repeats; raises if a word has none."""
    return list(dict.fromkeys(i for word in words for i in _word_ids(js, word)))


def _project_ids(js, ids: Sequence[int]) -> ProjectOut:
    """Project out the J-lens vectors of the token ids, jointly, over the band."""
    return ProjectOut(js, lens_vectors(js.lens, js.lm.unembedding_matrix, list(ids), js.band))


def _project_ids_and_vectors(js, ids: Sequence[int], vectors: Mapping[int, torch.Tensor]) -> ProjectOut:
    """One joint projection over the band of the token ids' J-lens vectors and the fixed
    vectors[layer] ([k, d]; moved to the lens vectors' device and dtype)."""
    token_vectors = lens_vectors(js.lens, js.lm.unembedding_matrix, list(ids), js.band)
    return ProjectOut(js, {l: torch.cat([v, vectors[l].to(device=v.device, dtype=v.dtype)])
                           for l, v in token_vectors.items()})


def _project_words(js, words: Sequence[str]):
    return _project_ids(js, _words_ids(js, words))


def _clamp_words(js, words: Sequence[str]):
    ids = _words_ids(js, words)
    caps = require_stats(js).caps(ids, js.band, js.cfg.clamp_z)
    return ReadoutClamp(js, lens_vectors(js.lens, js.lm.unembedding_matrix, ids, js.band), caps)


def _random_token_ablation(js, n: int, rng: random.Random) -> ProjectOut:
    """Project out the J-lens vectors of n random word tokens over the band."""
    return _project_ids(js, random_word_tokens(js.lm.tokenizer, n, rng))


def _random_direction_ablation(js, n: int, rng: random.Random) -> ProjectOut:
    """Project out n random Gaussian directions (one seed from rng) over the band."""
    gen = torch.Generator().manual_seed(rng.randrange(2**31))
    d = js.lm.d_model
    return ProjectOut(js, {l: torch.randn(n, d, generator=gen) for l in js.band})


def random_word_tokens(tokenizer, n: int, rng: random.Random, exclude: Collection[int] = ()) -> list[int]:
    """n random space-prefixed alphabetic tokens with at least 4 letters, none of them in
    `exclude`. With nothing excluded the draws are those of earlier runs."""
    ids: list[int] = []
    while len(ids) < n:
        i = rng.randrange(len(tokenizer))
        text = tokenizer.decode([i])
        if (text.startswith(" ") and text[1:].isalpha() and len(text) >= 5
                and i not in ids and i not in exclude):
            ids.append(i)
    return ids


@torch.no_grad()
def _clean_top_tokens_mask(js, enc: Encoded, k: int) -> torch.Tensor:
    """[batch, seq_len, vocab] bool: the clean pass's top-k output tokens at each position.
    TODO(debt): paper says "tokens that appear in the top-10 tokens of a clean
    forward pass" without saying per position or final position; we use per position."""
    logits = forward_logits(js.lm, enc.input_ids, enc.attention_mask).float()
    mask = torch.zeros_like(logits, dtype=torch.bool)
    return mask.scatter_(-1, logits.topk(k, dim=-1).indices, True)
