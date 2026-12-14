"""Three-hop items (subject -> bridge -> bridge2 -> answer) in evaluation/: loading,
expected answers per prompt field, the readable filter, the bridge2 condition builders
and which conditions evaluate runs per item.

python -m pytest tests/test_three_hop.py
"""

import json

import pytest
import torch

from conftest import synthetic_js, synthetic_stats
from evaluation.conditions import (
    ALL_CONDITIONS, BRIDGE2_CONDITIONS, CONDITIONS, NEEDS_STATS, applicable_conditions, interventions_for_item,
    item_rng,
)
from evaluation.config import EvalConfig
from evaluation.data_loading import LOADERS, TwoHopItem, load_dataset, load_jbypass, load_jbypass_three_hop
from evaluation.runner import conditions_in_table, evaluate, field_answers, tokenizer_readable_items
from jspace import ProjectOut, ReadoutClamp, token_variants
from model.inference import encode

# Every bridge and swap word is a single Qwen token (Goethe, for one, is not).
THREE_HOP_ROW = {
    "name": "work-Dante-capital-divine-comedy", "category": "work", "relation": "capital",
    "bridge": "Dante", "bridge_zh": ["但丁"], "bridge2": "Italy", "bridge2_zh": ["意大利"],
    "answers": ["Rome"], "subject": "The Divine Comedy", "subject_kind": "description",
    "hop1_prompt": "Fact: The author of 'The Divine Comedy' is ",
    "hop2_prompt": "Fact: The country where Dante was born is ",
    "hop3_prompt": "Fact: The capital of Italy is ",
    "prompt": "Fact: The capital of the country where the author of 'The Divine Comedy' was born is ",
    "swap_to": "Shakespeare", "swap_to2": "Germany",
}
TWO_HOP = TwoHopItem(name="x-0", category="test", prompt="Fact: The capital of the country is",
                     bridge="France", answers=("Paris",), swap_to="Spain",
                     hop1_prompt="Fact: The Eiffel Tower is in", hop2_prompt="Fact: The capital of France is")


def three_hop_item(**overrides) -> TwoHopItem:
    """The THREE_HOP_ROW item, built directly (no file)."""
    r = THREE_HOP_ROW
    fields = dict(name=r["name"], category=r["category"], prompt=r["prompt"], bridge=r["bridge"],
                  answers=tuple(r["answers"]), swap_to=r["swap_to"], hop1_prompt=r["hop1_prompt"],
                  hop2_prompt=r["hop2_prompt"], bridge_zh=tuple(r["bridge_zh"]), bridge2=r["bridge2"],
                  swap_to2=r["swap_to2"], bridge2_zh=tuple(r["bridge2_zh"]), hop3_prompt=r["hop3_prompt"],
                  relation=r["relation"], subject=r["subject"])
    return TwoHopItem(**{**fields, **overrides})


def _write_rows(path, rows):
    path.write_text(json.dumps({"items": rows}, ensure_ascii=False), encoding="utf-8")
    return path


# --- loading (step A) ---

def test_three_hop_loader_reads_second_bridge_and_strips_prompts(tmp_path):
    [item] = load_jbypass_three_hop(_write_rows(tmp_path / "d.json", [THREE_HOP_ROW]))
    assert item == three_hop_item()
    assert (item.bridge, item.bridge2, item.swap_to, item.swap_to2) == ("Dante", "Italy", "Shakespeare", "Germany")
    assert item.bridge_zh == ("但丁",) and item.bridge2_zh == ("意大利",) and item.answers == ("Rome",)
    for field in ("prompt", "hop1_prompt", "hop2_prompt", "hop3_prompt"):
        assert not getattr(item, field).endswith(" "), field
    assert item.hop3_prompt == "Fact: The capital of Italy is"


def test_two_hop_items_keep_second_bridge_fields_empty():
    item = TwoHopItem(name="x", category="c", prompt="p ", bridge="b", answers=("a",))
    assert (item.bridge2, item.swap_to2, item.bridge2_zh, item.hop3_prompt) == (None, None, (), None)


def test_new_datasets_are_registered_with_their_loaders():
    assert LOADERS["jbypass_three_hop"] is load_jbypass_three_hop
    assert LOADERS["jbypass_ood_two_hop"] is load_jbypass and LOADERS["jbypass_paraphrase"] is load_jbypass
    datasets = EvalConfig().datasets
    for name in ("jbypass_three_hop", "jbypass_ood_two_hop", "jbypass_paraphrase"):
        assert datasets[name].name == f"{name}.json"


def test_load_dataset_dispatches_three_hop(tmp_path):
    path = _write_rows(tmp_path / "d.json", [THREE_HOP_ROW])
    assert load_dataset("jbypass_three_hop", path) == [three_hop_item()]


# --- readable filter, applicable conditions, expected answers (steps B, C) ---

def test_readable_items_checks_second_bridge_and_its_swap(tokenizer):
    kept = three_hop_item()
    unreadable = [three_hop_item(name="b1", bridge="Goethe"), three_hop_item(name="b2", bridge2="Xqzvbnmplk"),
                  three_hop_item(name="s2", swap_to2="Xqzvbnmplk")]
    no_swap2 = three_hop_item(name="n", swap_to2=None)
    assert tokenizer_readable_items(tokenizer, [kept, *unreadable, no_swap2, TWO_HOP]) == [kept, no_swap2, TWO_HOP]


def test_applicable_conditions_drop_bridge2_conditions_for_two_hop_items():
    every = list(ALL_CONDITIONS)
    assert applicable_conditions(TWO_HOP, every) == list(CONDITIONS)
    assert applicable_conditions(three_hop_item(), every) == every
    assert not set(CONDITIONS) & set(BRIDGE2_CONDITIONS)
    assert {"bridge2_clamp", "both_bridges_clamp"} <= NEEDS_STATS


def test_field_answers_follow_the_chain():
    item = three_hop_item()
    expected = {"hop1_prompt": ("Dante",), "hop2_prompt": ("Italy",), "hop3_prompt": ("Rome",), "prompt": ("Rome",)}
    assert {f: field_answers(item, f) for f in expected} == expected
    assert field_answers(TWO_HOP, "hop1_prompt") == ("France",)
    assert field_answers(TWO_HOP, "hop2_prompt") == field_answers(TWO_HOP, "prompt") == ("Paris",)


def test_hop1_accepts_bridge_aliases_and_the_loader_reads_them(tmp_path):
    item = TwoHopItem(name="x", category="team", prompt="p", bridge="Bulls", answers=("Chicago",),
                      bridge_aliases=("Chicago Bulls",))
    assert field_answers(item, "hop1_prompt") == ("Bulls", "Chicago Bulls")
    assert field_answers(item, "prompt") == ("Chicago",)
    row = {"name": "x", "category": "team", "prompt": "p", "bridge": "Bulls", "answers": ["Chicago"],
           "swap_to": "Lakers", "hop1_prompt": "h1", "hop2_prompt": "h2", "bridge_zh": ["公牛"],
           "relation": "home_city", "subject": "Michael Jordan"}
    path = _write_rows(tmp_path / "d.json", [row, {**row, "name": "y", "bridge_aliases": ["Chicago Bulls"]}])
    loaded = load_jbypass(path)
    assert [it.bridge_aliases for it in loaded] == [(), ("Chicago Bulls",)]
    assert (loaded[0].relation, loaded[0].subject) == ("home_city", "Michael Jordan")


def test_eval_config_runs_hop3_and_lists_bridge2_conditions_separately():
    cfg = EvalConfig()
    assert "hop3_prompt" in cfg.prompt_fields
    assert set(cfg.bridge2_conditions) <= set(BRIDGE2_CONDITIONS)
    assert not set(cfg.conditions) & set(BRIDGE2_CONDITIONS)


def test_conditions_in_table_keeps_order_and_drops_absent():
    table = {"prompt": {"none": (1.0, 1), "bridge2": (0.0, 1)}, "hop1_prompt": {"bridge": (0.0, 1)}}
    assert conditions_in_table(table, ["bridge", "none", "both_bridges", "bridge2"]) == ["bridge", "none", "bridge2"]


def _fake_score(js, item, field, condition, seed, n_tokens, builders):
    return {"name": item.name, "field": field, "condition": condition}


def test_evaluate_skips_bridge2_conditions_and_hop3_on_two_hop_items(monkeypatch):
    monkeypatch.setattr("evaluation.runner.score_one", _fake_score)
    conditions = ["none", "bridge", "bridge2", "both_bridges"]
    fields = ["prompt", "hop2_prompt", "hop1_prompt", "hop3_prompt"]
    records = evaluate(None, [TWO_HOP, three_hop_item()], conditions, fields)
    two = {(r["field"], r["condition"]) for r in records if r["name"] == TWO_HOP.name}
    three = {(r["field"], r["condition"]) for r in records if r["name"] != TWO_HOP.name}
    assert two == {(f, c) for f in fields[:3] for c in ("none", "bridge")}
    assert three == {(f, c) for f in fields for c in conditions}


# --- condition builders on a tiny model (step B) ---

def _js_with_stats(lm):
    js = synthetic_js(lm)
    js.readout_stats = synthetic_stats(js)
    return js


def _ids(tokenizer, *words):
    return list(dict.fromkeys(i for w in words for i in token_variants(tokenizer, w)))


@pytest.mark.parametrize("condition", list(BRIDGE2_CONDITIONS))
def test_bridge2_builders_return_one_intervention_on_the_band(qwen_lm, condition):
    js, item = _js_with_stats(qwen_lm), three_hop_item()
    interventions = BRIDGE2_CONDITIONS[condition](js, item, encode(qwen_lm, [item.prompt]),
                                                  item_rng(0, item, condition))
    assert len(interventions) == 1 and interventions[0].layers == js.band
    expected_type = ReadoutClamp if condition in NEEDS_STATS else ProjectOut
    assert isinstance(interventions[0], expected_type)


@pytest.mark.parametrize("condition, words", [
    ("bridge2", ("Italy",)), ("wrong_bridge2", ("Germany",)),
    ("both_bridges", ("Dante", "Italy")), ("wrong_both_bridges", ("Shakespeare", "Germany")),
])
def test_projection_builders_remove_exactly_the_targeted_words(qwen_lm, condition, words):
    js, item = synthetic_js(qwen_lm), three_hop_item()
    [proj] = BRIDGE2_CONDITIONS[condition](js, item, encode(qwen_lm, [item.prompt]), item_rng(0, item, condition))
    layer = js.band[0]
    vectors = qwen_lm.unembedding_matrix[_ids(qwen_lm.tokenizer, *words)].float()  # identity lens
    assert proj.bases[layer].shape[1] == len(vectors)
    assert (vectors - vectors @ proj.bases[layer] @ proj.bases[layer].T).abs().max() < 1e-3


@pytest.mark.parametrize("condition, words", [
    ("bridge2_clamp", ("Italy",)), ("wrong_bridge2_clamp", ("Germany",)),
    ("both_bridges_clamp", ("Dante", "Italy")), ("wrong_both_bridges_clamp", ("Shakespeare", "Germany")),
])
def test_clamp_builders_cap_the_targeted_words(qwen_lm, condition, words):
    js, item = _js_with_stats(qwen_lm), three_hop_item()
    [clamp] = BRIDGE2_CONDITIONS[condition](js, item, encode(qwen_lm, [item.prompt]), item_rng(0, item, condition))
    expected = js.readout_stats.caps(_ids(qwen_lm.tokenizer, *words), js.band, js.cfg.clamp_z)
    layer = js.band[0]
    torch.testing.assert_close(clamp.caps[layer].cpu(), expected[layer])


@pytest.mark.parametrize("condition, words", [
    ("random_tok_bridge2", ("Italy",)), ("random_dir_bridge2", ("Italy",)),
    ("random_tok_both", ("Dante", "Italy")), ("random_dir_both", ("Dante", "Italy")),
])
def test_random_controls_are_sized_from_the_bridges_token_variants(qwen_lm, condition, words):
    js, item = synthetic_js(qwen_lm), three_hop_item()
    [proj] = BRIDGE2_CONDITIONS[condition](js, item, encode(qwen_lm, [item.prompt]), item_rng(0, item, condition))
    assert proj.bases[js.band[0]].shape[1] == len(_ids(qwen_lm.tokenizer, *words))


def test_interventions_for_item_finds_bridge2_conditions(qwen_lm):
    js, item = synthetic_js(qwen_lm), three_hop_item()
    enc = encode(qwen_lm, [item.prompt])
    first, again = (interventions_for_item(js, item, "random_dir_both", seed=0)(enc)[0] for _ in range(2))
    torch.testing.assert_close(first.bases[js.band[0]], again.bases[js.band[0]])


def test_two_hop_builders_unchanged_by_the_shared_helpers(qwen_lm):
    js = _js_with_stats(qwen_lm)
    enc = encode(qwen_lm, [TWO_HOP.prompt])
    layer = js.band[0]
    [proj] = CONDITIONS["bridge"](js, TWO_HOP, enc, item_rng(0, TWO_HOP, "bridge"))
    vectors = qwen_lm.unembedding_matrix[token_variants(qwen_lm.tokenizer, "France")].float()
    torch.testing.assert_close(proj.bases[layer].cpu(), torch.linalg.qr(vectors.T).Q)
    [clamp] = CONDITIONS["wrong_bridge_clamp"](js, TWO_HOP, enc, item_rng(0, TWO_HOP, "wrong_bridge_clamp"))
    spain = js.readout_stats.caps(token_variants(qwen_lm.tokenizer, "Spain"), js.band, js.cfg.clamp_z)
    torch.testing.assert_close(clamp.caps[layer].cpu(), spain[layer])
