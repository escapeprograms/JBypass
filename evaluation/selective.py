"""Selective entity ablation: zero-ablate the bridge plus the top N tokens of a per-item
ranked list of "selective" tokens (J-lens tokens more active for this bridge than for
other bridges; written by the selectivity analysis), against the bridge plus N random word
tokens. One `sel_<N>` / `rand_sel_<N>` condition pair per size N.

Every sweep condition also removes the shared direction (`shared_direction`: the mean J-lens
vector of many random word tokens, a component all word tokens' vectors share). Projecting
out the bridge alone leaves bridge information in the plane of the bridge vector and that
direction, so removing any other word token with the bridge would complete the ablation.
`bridge_shared` (the bridge plus the shared direction) is the sweep's N = 0.

Tokens that would trivially break the item are never among the N extras (`protected_ids`):
the bridge's own variants, every token of every spelling of the expected answers, and the
tokens of the prompts (with their case and space variants).

The builders ignore `enc`: an item's ablated set is the same at every decode step and for
every prompt field. They are not registered in evaluation.conditions; pass
`selective_builders(...)` as `builders` to runner.evaluate (see run_selective_eval).
"""

import json
import random
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch

from evaluation.conditions import Builder, ExtraIds, make_bridge_plus_builder, random_word_tokens
from evaluation.data_loading import TwoHopItem
from evaluation.runner import field_answers
from evaluation.scoring import answer_spellings
from jspace import lens_vectors, token_variants

BRIDGE_SHARED = "bridge_shared"


@dataclass(frozen=True)
class SelectiveSets:
    """ranked: {item name: token ids, most selective first}.
    meta: free-form provenance written by the analysis (models, condition, position, ...)."""

    ranked: dict[str, list[int]]
    meta: dict


def write_selective_sets(sets: SelectiveSets, path: str | Path) -> None:
    """UTF-8 JSON {"meta": ..., "ranked": ...} at `path`, creating its folder."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps({"meta": sets.meta, "ranked": sets.ranked}, ensure_ascii=False, indent=1)
    path.write_text(text, encoding="utf-8")


def read_selective_sets(path: str | Path) -> SelectiveSets:
    """The SelectiveSets saved by `write_selective_sets`."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return SelectiveSets(ranked={name: list(ids) for name, ids in data["ranked"].items()}, meta=data["meta"])


def sel_name(n: int) -> str:
    return f"sel_{n}"


def rand_sel_name(n: int) -> str:
    return f"rand_sel_{n}"


def selective_conditions(sizes: Sequence[int]) -> list[str]:
    """Run and print order: none, bridge, bridge_shared, sel_<N> for each N, then
    rand_sel_<N> for each N."""
    return ["none", "bridge", BRIDGE_SHARED, *(sel_name(n) for n in sizes), *(rand_sel_name(n) for n in sizes)]


def shared_direction(js, n_tokens: int, seed: int) -> dict[int, torch.Tensor]:
    """{band layer: [1, d_model]}: the mean J-lens vector of n_tokens random word tokens
    (conditions.random_word_tokens with random.Random(seed)). One layer at a time, so only one
    [n_tokens, d_model] block is held at once."""
    ids = random_word_tokens(js.lm.tokenizer, n_tokens, random.Random(seed))
    W_U = js.lm.unembedding_matrix
    return {l: lens_vectors(js.lens, W_U, ids, [l])[l].mean(dim=0, keepdim=True) for l in js.band}


def answer_ids(tokenizer, answers: Iterable[str]) -> set[int]:
    """Every token of every spelling (scoring.answer_spellings) of every answer."""
    return {i for a in answers for text in answer_spellings(a)
            for i in tokenizer(text, add_special_tokens=False).input_ids}


def _prompt_ids(tokenizer, prompt: str) -> set[int]:
    """Every token of the prompt, plus the token_variants of each token's stripped text."""
    ids = set(tokenizer(prompt, add_special_tokens=False).input_ids)
    words = {tokenizer.decode([i]).strip() for i in ids}
    return ids | {v for w in words if w for v in token_variants(tokenizer, w)}


def protected_ids(tokenizer, item: TwoHopItem, fields: Sequence[str]) -> set[int]:
    """Ids that may never be extras for the item: the bridge's token variants, and for each
    field in `fields` the item has, its expected answers' tokens and its prompt's tokens."""
    ids = set(token_variants(tokenizer, item.bridge))
    for field in fields:
        prompt = getattr(item, field)
        if prompt is None:
            continue
        ids |= answer_ids(tokenizer, field_answers(item, field))
        ids |= _prompt_ids(tokenizer, prompt)
    return ids


def selective_ids(sets: SelectiveSets, tokenizer, item: TwoHopItem, n: int, fields: Sequence[str]) -> list[int]:
    """The first n unprotected ids of the item's ranked list (repeats dropped). ValueError if
    the list has fewer than n."""
    protected = protected_ids(tokenizer, item, fields)
    allowed = [i for i in dict.fromkeys(sets.ranked[item.name]) if i not in protected]
    if len(allowed) < n:
        raise ValueError(f"item {item.name!r}: {n} selective ids wanted, only {len(allowed)} "
                         f"unprotected ids in its ranked list")
    return allowed[:n]


def random_ids(tokenizer, item: TwoHopItem, n: int, rng: random.Random, fields: Sequence[str]) -> list[int]:
    """n random word tokens (conditions.random_word_tokens), none of them protected."""
    return random_word_tokens(tokenizer, n, rng, exclude=protected_ids(tokenizer, item, fields))


def check_lists_long_enough(sets: SelectiveSets, tokenizer, items: Iterable[TwoHopItem], n: int,
                            fields: Sequence[str]) -> None:
    """Raise selective_ids' ValueError now, before a long eval, if any item's list is too short for n."""
    for item in items:
        selective_ids(sets, tokenizer, item, n, fields)


def _selective_extra(sets: SelectiveSets, n: int, fields: Sequence[str]) -> ExtraIds:
    def extra(js, item, rng):
        return selective_ids(sets, js.lm.tokenizer, item, n, fields)
    return extra


def _random_extra(n: int, fields: Sequence[str]) -> ExtraIds:
    def extra(js, item, rng):
        return random_ids(js.lm.tokenizer, item, n, rng, fields)
    return extra


def _no_extra(js, item, rng) -> list[int]:
    return []


def selective_builders(sets: SelectiveSets, sizes: Sequence[int], fields: Sequence[str],
                       shared: Mapping[int, torch.Tensor]) -> dict[str, Builder]:
    """{bridge_shared: bridge + shared, sel_<N>: bridge + shared + top N selective ids,
    rand_sel_<N>: bridge + shared + N random word tokens} for each N in sizes; `shared` is
    shared_direction's {layer: [1, d]}. bridge_shared projects out len(bridge variants) + 1
    vectors, sel_<N> and rand_sel_<N> exactly len(bridge variants) + 1 + N."""
    builders: dict[str, Builder] = {BRIDGE_SHARED: make_bridge_plus_builder(_no_extra, shared)}
    for n in sizes:  # the _extra factories bind n now (no late-binding closure over the loop)
        builders[sel_name(n)] = make_bridge_plus_builder(_selective_extra(sets, n, fields), shared)
        builders[rand_sel_name(n)] = make_bridge_plus_builder(_random_extra(n, fields), shared)
    return builders


def items_with_sets(items: Iterable[TwoHopItem], sets: SelectiveSets) -> tuple[list[TwoHopItem], list[str]]:
    """(items that have a ranked list, names of those that do not)."""
    items = list(items)
    kept = [it for it in items if it.name in sets.ranked]
    dropped = [it.name for it in items if it.name not in sets.ranked]
    return kept, dropped
