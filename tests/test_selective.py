"""Selective entity ablation (evaluation/selective.py, evaluation/run_selective_eval.py):
protected ids, the shared direction, the bridge_shared / sel_<N> / rand_sel_<N> builders on
a tiny model with an identity lens, the ranked-list JSON, and the CLI's pure pieces.

python -m pytest tests/test_selective.py
"""

import argparse
import json
import random

import pytest
import torch

from conftest import synthetic_js
from evaluation.conditions import (
    ALL_CONDITIONS, build_bridge, interventions_for_item, item_rng, make_bridge_plus_builder, random_word_tokens,
)
from evaluation.config import EvalConfig
from evaluation.data_loading import TwoHopItem
from evaluation.run_selective_eval import build_result, output_path, parse_args, parse_sizes
from evaluation.runner import evaluate
from evaluation.selective import (
    BRIDGE_SHARED, SelectiveSets, check_lists_long_enough, items_with_sets, protected_ids, random_ids,
    read_selective_sets, selective_builders, selective_conditions, selective_ids, shared_direction,
    write_selective_sets,
)
from evaluation.show_table import describe, load_result
from jspace import token_variants
from model.inference import encode

FIELDS = ("prompt", "hop2_prompt")
ITEM = TwoHopItem(name="x-0", category="test", prompt="Fact: The capital of the country where the Eiffel Tower stands is",
                  bridge="France", answers=("Buenos Aires",), swap_to="Spain",
                  hop1_prompt="Fact: The Eiffel Tower stands in", hop2_prompt="Fact: The capital of France is",
                  bridge_aliases=("French Republic",))


def _tokens(tokenizer, text):
    return tokenizer(text, add_special_tokens=False).input_ids


def _filler(tokenizer, n, item=ITEM):
    """n word-token ids that are not protected for the item (deterministic)."""
    return random_ids(tokenizer, item, n, random.Random(123), FIELDS)


def _sets(tokenizer, n_filler=12, lead=()):
    """A list for ITEM: `lead` ids first, then unprotected filler."""
    return SelectiveSets(ranked={ITEM.name: [*lead, *_filler(tokenizer, n_filler)]}, meta={"source": "test"})


def _protected_lead(tokenizer):
    """Protected ids of each kind: bridge variants, answer tokens, prompt tokens."""
    return [*token_variants(tokenizer, "France"), *_tokens(tokenizer, " Buenos Aires"),
            *_tokens(tokenizer, " capital"), *token_variants(tokenizer, "Capital"), *_tokens(tokenizer, " Eiffel")]


def _build(js, builders, condition, item=ITEM):
    [proj] = builders[condition](js, item, encode(js.lm, [item.prompt]), item_rng(0, item, condition))
    return proj


SHARED_TOKENS = 40


def _shared(js, seed=0):
    return shared_direction(js, SHARED_TOKENS, seed)


def _builders(js, sets, sizes):
    return selective_builders(sets, sizes, FIELDS, _shared(js))


def _bridge_and_shared(js):
    """[n_bridge + 1, d]: the bridge variants' unembedding rows and the shared direction."""
    rows = js.lm.unembedding_matrix[token_variants(js.lm.tokenizer, "France")].float()
    return torch.cat([rows, _shared(js)[js.band[0]]])


def _residual(vectors, basis):
    return (vectors - vectors @ basis @ basis.T).abs().max()


# --- protected ids ---

def test_protected_ids_cover_bridge_answers_and_prompt_tokens(tokenizer):
    protected = protected_ids(tokenizer, ITEM, FIELDS)
    assert set(token_variants(tokenizer, "France")) <= protected
    for spelling in ("Buenos Aires", " Buenos Aires", "buenos aires", " buenos aires", " Buenos aires"):
        assert set(_tokens(tokenizer, spelling)) <= protected, spelling
    assert set(_tokens(tokenizer, ITEM.prompt)) | set(_tokens(tokenizer, ITEM.hop2_prompt)) <= protected
    assert set(token_variants(tokenizer, "Capital")) <= protected  # variant of the prompt's " capital"


def test_protected_ids_follow_the_fields(tokenizer):
    republic = set(_tokens(tokenizer, " Republic"))
    assert not republic & protected_ids(tokenizer, ITEM, FIELDS)
    assert republic <= protected_ids(tokenizer, ITEM, (*FIELDS, "hop1_prompt"))  # hop 1 accepts the alias
    assert protected_ids(tokenizer, ITEM, (*FIELDS, "hop3_prompt")) == protected_ids(tokenizer, ITEM, FIELDS)
    assert protected_ids(tokenizer, ITEM, ()) == set(token_variants(tokenizer, "France"))


# --- picking the extras ---

def test_selective_ids_skip_protected_ids_and_keep_list_order(tokenizer):
    lead = _protected_lead(tokenizer)
    sets = _sets(tokenizer, lead=lead)
    picked = selective_ids(sets, tokenizer, ITEM, 5, FIELDS)
    assert picked == sets.ranked[ITEM.name][len(lead):len(lead) + 5]


def test_selective_ids_are_nested_in_n(tokenizer):
    sets = _sets(tokenizer, lead=_protected_lead(tokenizer))
    small, large = (selective_ids(sets, tokenizer, ITEM, n, FIELDS) for n in (3, 8))
    assert large[:3] == small and len(large) == 8


def test_too_short_list_raises_naming_item_and_counts(tokenizer):
    sets = _sets(tokenizer, n_filler=4, lead=_protected_lead(tokenizer))
    with pytest.raises(ValueError, match=r"'x-0'.*5 selective ids wanted, only 4"):
        selective_ids(sets, tokenizer, ITEM, 5, FIELDS)
    with pytest.raises(ValueError, match="x-0"):
        check_lists_long_enough(sets, tokenizer, [ITEM], 5, FIELDS)
    check_lists_long_enough(sets, tokenizer, [ITEM], 4, FIELDS)


def test_random_ids_avoid_protected_ids(tokenizer):
    protected = protected_ids(tokenizer, ITEM, FIELDS)
    for seed in range(5):
        ids = random_ids(tokenizer, ITEM, 30, random.Random(seed), FIELDS)
        assert len(set(ids)) == 30 and not set(ids) & protected


# --- builders on the tiny model (identity lens: J-lens vector = unembedding row) ---

def test_shared_direction_is_the_mean_of_the_sampled_tokens(qwen_lm):
    js = synthetic_js(qwen_lm, band=(1, 2))
    shared = _shared(js, seed=3)
    ids = random_word_tokens(qwen_lm.tokenizer, SHARED_TOKENS, random.Random(3))
    expected = qwen_lm.unembedding_matrix[ids].float().mean(dim=0, keepdim=True)
    assert sorted(shared) == [1, 2]
    for layer in (1, 2):
        assert shared[layer].shape == (1, qwen_lm.d_model)
        torch.testing.assert_close(shared[layer], expected)
    torch.testing.assert_close(_shared(js, seed=3)[1], shared[1])
    assert not torch.allclose(_shared(js, seed=4)[1], shared[1])


def test_bridge_plus_nothing_equals_bridge(qwen_lm):
    js = synthetic_js(qwen_lm)
    plain = {"bridge": build_bridge, "plus": make_bridge_plus_builder(lambda js, item, rng: [])}
    bridge, plus = (_build(js, plain, c) for c in ("bridge", "plus"))
    torch.testing.assert_close(plus.bases[js.band[0]], bridge.bases[js.band[0]])


def test_sel_0_equals_bridge_shared(qwen_lm):
    js = synthetic_js(qwen_lm)
    builders = _builders(js, _sets(qwen_lm.tokenizer), (0,))
    zero, shared = (_build(js, builders, c) for c in ("sel_0", BRIDGE_SHARED))
    torch.testing.assert_close(zero.bases[js.band[0]], shared.bases[js.band[0]])


def test_bridge_shared_removes_exactly_the_bridge_and_the_shared_direction(qwen_lm):
    js = synthetic_js(qwen_lm)
    proj = _build(js, _builders(js, _sets(qwen_lm.tokenizer), (5,)), BRIDGE_SHARED)
    layer, vectors = js.band[0], _bridge_and_shared(js)
    assert proj.bases[layer].shape[1] == vectors.shape[0]
    assert proj.edit(vectors, layer).abs().max() < 1e-3
    q = torch.linalg.qr(vectors.T).Q
    h = torch.randn(1, qwen_lm.d_model, generator=torch.Generator().manual_seed(0))
    orthogonal = h - h @ q @ q.T
    torch.testing.assert_close(proj.edit(orthogonal, layer), orthogonal, atol=1e-4, rtol=1e-4)


def test_sel_n_removes_exactly_the_bridge_shared_and_the_n_selective_vectors(qwen_lm):
    js, tokenizer = synthetic_js(qwen_lm), qwen_lm.tokenizer
    sets = _sets(tokenizer, lead=_protected_lead(tokenizer))
    proj = _build(js, _builders(js, sets, (5,)), "sel_5")
    extras = qwen_lm.unembedding_matrix[selective_ids(sets, tokenizer, ITEM, 5, FIELDS)].float()
    vectors = torch.cat([_bridge_and_shared(js), extras])
    basis = proj.bases[js.band[0]]
    assert basis.shape[1] == vectors.shape[0]
    assert _residual(vectors, basis) < 1e-3


def test_rand_sel_n_removes_the_bridge_and_the_shared_direction(qwen_lm):
    js = synthetic_js(qwen_lm)
    basis = _build(js, _builders(js, _sets(qwen_lm.tokenizer), (5,)), "rand_sel_5").bases[js.band[0]]
    vectors = _bridge_and_shared(js)
    assert basis.shape[1] == vectors.shape[0] + 5
    assert _residual(vectors, basis) < 1e-3


@pytest.mark.parametrize("condition", ["sel_5", "rand_sel_5"])
def test_extras_never_include_protected_ids(qwen_lm, condition):
    """Every protected vector that is not a bridge variant survives the projection."""
    js, tokenizer = synthetic_js(qwen_lm), qwen_lm.tokenizer
    proj = _build(js, _builders(js, _sets(tokenizer, lead=_protected_lead(tokenizer)), (5,)), condition)
    basis = proj.bases[js.band[0]].cpu()
    bridge = set(token_variants(tokenizer, "France"))
    extras_span = basis.shape[1] - len(bridge) - 1  # minus the shared direction
    assert extras_span == 5
    lead = [i for i in _protected_lead(tokenizer) if i not in bridge]
    vectors = qwen_lm.unembedding_matrix[lead].float()
    residual = (vectors - vectors @ basis @ basis.T).norm(dim=1) / vectors.norm(dim=1)
    assert residual.min() > 0.5  # random 64-d vectors: none lies in the 10-d ablated span


def test_sel_and_rand_sel_ablate_the_same_number_of_vectors(qwen_lm):
    js = synthetic_js(qwen_lm)
    builders = _builders(js, _sets(qwen_lm.tokenizer), (3, 7))
    n_bridge = len(token_variants(qwen_lm.tokenizer, "France"))
    assert _build(js, builders, BRIDGE_SHARED).bases[js.band[0]].shape[1] == n_bridge + 1
    for n in (3, 7):
        sel, rand = (_build(js, builders, f"{prefix}_{n}") for prefix in ("sel", "rand_sel"))
        assert sel.bases[js.band[0]].shape[1] == rand.bases[js.band[0]].shape[1] == n_bridge + 1 + n


def test_rand_sel_repeats_with_the_same_seed_and_ignores_enc(qwen_lm):
    js = synthetic_js(qwen_lm)
    builders = {**ALL_CONDITIONS, **_builders(js, _sets(qwen_lm.tokenizer), (5,))}
    layer = js.band[0]
    first, again = (_build(js, builders, "rand_sel_5").bases[layer] for _ in range(2))
    torch.testing.assert_close(first, again)
    provider = interventions_for_item(js, ITEM, "rand_sel_5", seed=0, builders=builders)
    other_enc = encode(qwen_lm, [ITEM.hop2_prompt])
    torch.testing.assert_close(provider(other_enc)[0].bases[layer], first)


def test_builders_bind_each_size(qwen_lm):
    """No late-binding: each sel_<N> ablates its own N."""
    js = synthetic_js(qwen_lm)
    builders = _builders(js, _sets(qwen_lm.tokenizer), (1, 2, 4))
    n_bridge = len(token_variants(qwen_lm.tokenizer, "France"))
    for n in (1, 2, 4):
        assert _build(js, builders, f"sel_{n}").bases[js.band[0]].shape[1] == n_bridge + 1 + n


def test_evaluate_runs_selective_conditions(qwen_lm):
    js = synthetic_js(qwen_lm)
    builders = {**ALL_CONDITIONS, **_builders(js, _sets(qwen_lm.tokenizer), (2,))}
    records = evaluate(js, [ITEM], selective_conditions((2,)), FIELDS, n_tokens=2, builders=builders)
    assert [(r["field"], r["condition"]) for r in records] == [
        (f, c) for f in FIELDS for c in ("none", "bridge", "bridge_shared", "sel_2", "rand_sel_2")]
    assert all(isinstance(r["correct"], bool) for r in records)


# --- names, sets file, item filter ---

def test_selective_conditions_order():
    assert selective_conditions((5, 10)) == [
        "none", "bridge", "bridge_shared", "sel_5", "sel_10", "rand_sel_5", "rand_sel_10"]


def test_condition_names_fit_the_table_columns():
    sizes = EvalConfig().selective_sizes
    assert all(len(c) <= 13 for c in selective_conditions(sizes))
    builders = selective_builders(SelectiveSets({}, {}), sizes, FIELDS, shared={})
    assert set(builders) == set(selective_conditions(sizes)[2:])


def test_sets_json_round_trip(tmp_path):
    sets = SelectiveSets(ranked={"a-1": [5, 3, 9], "b-2": []}, meta={"model": "mclamp", "note": "但丁 é"})
    path = tmp_path / "deep" / "selective_sets.json"
    write_selective_sets(sets, path)
    assert read_selective_sets(path) == sets
    assert "但丁" in path.read_text(encoding="utf-8")


def test_items_with_sets_splits_kept_and_dropped():
    other = TwoHopItem(name="y-0", category="test", prompt="p", bridge="Italy", answers=("Rome",))
    sets = SelectiveSets(ranked={ITEM.name: [1]}, meta={})
    assert items_with_sets([other, ITEM], sets) == ([ITEM], ["y-0"])


# --- run_selective_eval's pure pieces ---

def test_parse_args_defaults_come_from_config():
    args = parse_args(["--sets", "s.json"])
    cfg = EvalConfig()
    assert parse_sizes(args.sizes) == list(cfg.selective_sizes)
    assert args.fields.split(",") == list(cfg.selective_fields)
    assert (args.tag, args.dataset, args.split) == ("selective", "jbypass", None)
    assert parse_sizes("5,25") == [5, 25]


def test_build_result_writes_what_show_table_reads(tmp_path):
    args = argparse.Namespace(tag="t", dataset="jbypass", split="test_unseen", adapter=None, sets="s.json",
                              out_dir=tmp_path)
    records = [{"name": "x-0", "field": "prompt", "condition": c, "correct": c == "none",
                "next_token_correct": False, "output": " o"} for c in ("none", "bridge", "sel_5", "rand_sel_5")]
    sets = SelectiveSets(ranked={}, meta={"model": "mclamp"})
    result = build_result(args, [1], records, [5], ["prompt"], sets, ["y-0"], shared_tokens=2000, shared_seed=0)
    path = output_path(args)
    assert path == tmp_path / "eval_t_jbypass_test_unseen.json"
    path.write_text(json.dumps(result), encoding="utf-8")
    loaded = load_result(path)
    assert {"tag", "dataset", "split", "adapter", "band", "table", "next_token_table", "records"} <= set(loaded)
    assert (loaded["sizes"], loaded["fields"], loaded["sets_path"]) == ([5], ["prompt"], "s.json")
    assert (loaded["sets_meta"], loaded["dropped_items"]) == ({"model": "mclamp"}, ["y-0"])
    assert (loaded["shared_tokens"], loaded["shared_seed"]) == (2000, 0)
    text = describe(path, loaded)
    assert "rand_sel_5" in text and "items=1" in text
