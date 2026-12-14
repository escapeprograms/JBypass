"""Selective entity analysis on the tiny CPU model and hand-made tensors: per-prompt activations
(batching, z units, the bridge ablation, position reducers), item groups, token kinds, the mask
table, the held-out eval lists, the config, a whole run on the tiny model, and the comparison of
saved runs. analysis/selectivity/scores.py itself is tested in test_selectivity_scores.py."""

import dataclasses

import pytest
import torch
import yaml

from analysis import files
from analysis.run_selectivity import analyse_model
from analysis.run_selectivity_compare import write_comparisons
from analysis.selectivity import files as score_files
from analysis.selectivity.collect import (
    REDUCERS, final_token, prefix_length, prompt_activations, question_span, span_max,
)
from analysis.selectivity.config import DEFAULT_SELECTIVITY_CONFIG, RunKey, load_selectivity_config
from analysis.selectivity.groups import item_groups, movable_subjects
from analysis.selectivity.kinds import ABLATED_WORDS, OTHER, ablated_ids, kind_of, mask_scores, token_kinds
from analysis.selectivity.report import COMPARE_HEADER, TOKENS_HEADER, selective_lists
from analysis.selectivity.scores import usable_prompt_counts
from evaluation.data_loading import TwoHopItem
from evaluation.selective import read_selective_sets
from jspace import token_variants
from jspace.vectors import lens_activations
from model.inference import encode, forward_residuals
from tests.conftest import synthetic_js, synthetic_stats

BAND = (1, 2)


def _item(name, bridge, relation, subject, category="country", answers=("x",), bridge_zh=()):
    prompt = f"Fact: The {relation} of the country where {subject} is located is"
    return TwoHopItem(name=name, category=category, prompt=prompt, bridge=bridge, answers=tuple(answers),
                      bridge_zh=tuple(bridge_zh), relation=relation, subject=subject)


SUBJECTS = {"France": ("the Louvre", "Mont Saint-Michel"), "Germany": ("the Black Forest", "Cologne Cathedral"),
            "Spain": ("the Alhambra", "the Prado museum"), "Italy": ("the Colosseum",)}


def _items() -> list[TwoHopItem]:
    """Four country bridges (Italy with one subject) over two relations, plus a lone planet item."""
    items = [_item(f"{bridge}-{relation}-{k}", bridge, relation, subject)
             for bridge, subjects in SUBJECTS.items() for k, subject in enumerate(subjects)
             for relation in ("capital", "language")]
    return items + [_item("Mars-position", "Mars", "position", "the red planet", category="planet")]


@pytest.fixture
def js(qwen_lm):
    js = synthetic_js(qwen_lm, band=BAND)
    js.readout_stats = synthetic_stats(js)
    return js


def _activations(js, items, condition="none", batch_size=4):
    return prompt_activations(js, items, condition, list(REDUCERS), js.readout_stats, batch_size, seed=0)


def _zero_z(js, ids) -> torch.Tensor:
    """[len(ids)] the band-mean z of a zero activation."""
    stats = js.readout_stats
    rows = [stats.layers.index(layer) for layer in js.band]
    return (-stats.mean[rows][:, ids] / stats.std[rows][:, ids]).mean(0)


# ---- collect --------------------------------------------------------------------------------

@pytest.mark.parametrize("condition", ["none", "bridge"])
def test_batched_equals_one_at_a_time(js, condition):
    items = _items()[:5] + _items()[-1:]   # prompts of different lengths, so rows are padded
    batched = _activations(js, items, condition, batch_size=4)
    for i, item in enumerate(items):
        single = _activations(js, [item], condition, batch_size=1)
        for name in REDUCERS:
            assert batched[name].shape == (len(items), len(js.lm.tokenizer))
            assert torch.allclose(batched[name][i], single[name][0], atol=1e-4)


def test_final_token_under_none_is_the_band_mean_z_at_the_last_token(js):
    items = _items()[:3]
    x = _activations(js, items)["final_token"]
    n_vocab = len(js.lm.tokenizer)
    stats = js.readout_stats
    for i, item in enumerate(items):
        resids = forward_residuals(js.lm, encode(js.lm, [item.prompt]), js.band)
        z = [(lens_activations(js.lens, js.lm.unembedding_matrix, resids[layer][0, -1], layer)[:n_vocab]
              - stats.mean[stats.layers.index(layer), :n_vocab]) / stats.std[stats.layers.index(layer), :n_vocab]
             for layer in js.band]
        assert torch.allclose(x[i], torch.stack(z).mean(0), atol=1e-4)


def test_bridge_condition_gives_the_own_variants_the_z_of_zero(js):
    items = [_items()[0], _items()[4]]   # France, Germany
    xs = _activations(js, items, "bridge")
    clean = _activations(js, items, "none")
    for i, item in enumerate(items):
        own = token_variants(js.lm.tokenizer, item.bridge)
        for name in REDUCERS:
            assert torch.allclose(xs[name][i, own], _zero_z(js, own), atol=1e-4)
        assert not torch.allclose(clean["final_token"][i, own], _zero_z(js, own), atol=1e-4)


def test_prefix_length_counts_fact_and_colon(tokenizer):
    assert prefix_length(tokenizer, "Fact: The capital of France is") == 2
    with pytest.raises(ValueError, match="no ':'"):
        prefix_length(tokenizer, "The capital of France is")
    with pytest.raises(ValueError, match="not followed by a question"):
        prefix_length(tokenizer, "Fact:")


def test_span_max_never_picks_padding_or_prefix(qwen_lm):
    prompts = ["Fact: A b", "Fact: The capital of the country is"]
    enc = encode(qwen_lm, prompts)
    prefix = torch.tensor([prefix_length(qwen_lm.tokenizer, p) for p in prompts])
    span = question_span(enc.attention_mask, prefix)
    lengths = enc.attention_mask.sum(1)
    T = enc.input_ids.shape[1]
    for row in range(2):
        expected = torch.zeros(T, dtype=torch.bool)
        expected[T - lengths[row] + prefix[row]:] = True
        assert torch.equal(span[row].cpu(), expected)
    z = torch.randn(2, T, 7, generator=torch.Generator().manual_seed(0))
    z[~span] = 1e6                       # poison padding and prefix positions
    reduced = span_max(z, span)
    assert (reduced < 1e6).all()
    manual = torch.stack([z[row][span[row]].amax(0) for row in range(2)])
    assert torch.equal(reduced, manual)
    assert (reduced >= final_token(z, span)).all()


def test_span_max_is_at_least_final_token(js):
    xs = _activations(js, _items()[:6])
    assert (xs["span_max"] >= xs["final_token"]).all()


# ---- groups ---------------------------------------------------------------------------------

def test_item_groups_labels():
    items = _items()
    labelled = item_groups(items)
    assert labelled.bridges == ["France", "Germany", "Spain", "Italy", "Mars"]
    assert labelled.cells == [("country", "capital"), ("country", "language"), ("planet", "position")]
    assert labelled.subjects[0] == ("France", "the Louvre") and len(labelled.subjects) == 8
    groups = labelled.groups
    assert groups.cell.tolist()[:4] == [0, 1, 0, 1]
    assert groups.stratum.tolist() == [0] * 7 + [1]       # country subjects share one relation set
    assert labelled.rows[items[3].name] == 3
    assert usable_prompt_counts(groups, 3).tolist() == [4, 4, 4, 2, 0]   # Mars's cell has no other bridge
    assert movable_subjects(groups).tolist() == [True] * 7 + [False]


def test_strata_split_by_relation_set():
    items = _items()[:4] + [_item("France-extra", "France", "currency", "Lyon")]
    groups = item_groups(items).groups
    assert groups.stratum.tolist() == [0, 0, 1]   # Lyon has only `currency`


def test_items_without_relation_or_subject_are_named():
    items = _items()[:2] + [dataclasses.replace(_items()[2], name="bad", relation=None)]
    with pytest.raises(ValueError, match="bad"):
        item_groups(items)


# ---- kinds and masking ----------------------------------------------------------------------

def test_kind_precedence(tokenizer):
    def one(text):
        ids = tokenizer(text, add_special_tokens=False).input_ids
        assert len(ids) == 1, text
        return ids[0]
    france = [_item("f1", "France", "capital", "Mont Saint-Michel", answers=("France", "Germany"), bridge_zh=("法国",)),
              _item("f2", "France", "capital", "the Black Forest", answers=("Paris",))]
    items = france + [_item("g1", "Germany", "capital", "Cologne"), _item("s1", "Spain", "capital", "Seville")]
    kinds = token_kinds(tokenizer, "France", items)
    assert kind_of(kinds, one(" France")) == "bridge"            # also an answer and in no prompt
    zh = tokenizer("法国", add_special_tokens=False).input_ids
    if len(zh) == 1:
        assert kind_of(kinds, zh[0]) == "bridge_zh"
    assert kind_of(kinds, one(" Germany")) == "bridge_answer"    # an answer beats other_bridge
    assert kind_of(kinds, one(" Paris")) == "bridge_answer"
    assert kind_of(kinds, one(" Mont")) == "subject"
    assert kind_of(kinds, one(" Forest")) == "subject"           # in the prompt too: subject wins
    assert kind_of(kinds, one("Forest")) == "subject"            # a space variant of a subject token
    assert kind_of(kinds, one(" capital")) == "template"
    assert kind_of(kinds, one(" Spain")) == "other_bridge"
    assert kind_of(kinds, one(" Cologne")) == OTHER               # another bridge's subject
    assert kind_of(kinds, one(" banana")) == OTHER


def test_mask_table(tokenizer):
    assert set(ABLATED_WORDS) == {"none", "bridge"}
    assert ablated_ids(tokenizer, "none", "France") == []
    assert ablated_ids(tokenizer, "bridge", "France") == token_variants(tokenizer, "France")
    scores = torch.zeros(2, 6)
    masked = mask_scores(scores, [[1, 3], []])
    assert masked[0].isnan().tolist() == [False, True, False, True, False, False]
    assert not masked[1].isnan().any() and not scores.isnan().any()


# ---- eval lists -----------------------------------------------------------------------------

def test_eval_lists_come_from_the_other_subjects_only():
    items = _items()
    labelled = item_groups(items)
    x = torch.randn(len(items), 40, generator=torch.Generator().manual_seed(0))
    masked = [[0, 1]] + [[] for _ in labelled.bridges[1:]]
    scored = [0, 1, 2, 3]
    lists = selective_lists(x, labelled, scored, masked, 3, 16, 10)
    assert not any(name.startswith(("Italy", "Mars")) for name in lists)   # single subject / unscored
    france_louvre = [name for name in lists if name.startswith("France") and name.endswith("-0")]
    assert len(france_louvre) == 2 and all(len(lists[n]) == 10 for n in lists)
    assert not {0, 1} & set(lists[france_louvre[0]])                    # masked ids never ranked
    louvre_rows = [labelled.rows[n] for n in france_louvre]
    changed = x.clone()
    changed[louvre_rows] = torch.randn(2, 40, generator=torch.Generator().manual_seed(1)) * 5
    again = selective_lists(changed, labelled, scored, masked, 3, 16, 10)
    assert all(again[n] == lists[n] for n in france_louvre)             # built without its own prompts
    other = [n for n in lists if n.startswith("France") and n.endswith("-1")]
    assert any(again[n] != lists[n] for n in other)                    # the other subject's list uses them


# ---- config ---------------------------------------------------------------------------------

def test_committed_config_loads():
    cfg = load_selectivity_config()
    assert list(cfg.models) == ["M", "mctrl", "exp2"] and cfg.models["M"] is None
    assert cfg.models["exp2"].name == "mclamp"
    assert cfg.conditions == ("none", "bridge") and cfg.positions == ("final_token", "span_max")
    assert cfg.eval_set == RunKey("exp2", "bridge", "span_max")
    assert cfg.stats_file.name == "qwen3-1.7b.pt" and cfg.out_dir.parts[-2:] == ("analysis", "selectivity")
    assert cfg.comparisons["bypass_exp2"] == (RunKey("exp2", "none", "span_max"), RunKey("exp2", "bridge", "span_max"))
    assert len(cfg.comparisons) == 5 and cfg.n_permutations == 100 and cfg.max_list == 400


def _write_config(tmp_path, change):
    data = yaml.safe_load(DEFAULT_SELECTIVITY_CONFIG.read_text(encoding="utf-8"))
    change(data)
    path = tmp_path / "selectivity.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


@pytest.mark.parametrize("change, message", [
    (lambda d: d.update(extra=1), "unknown keys"),
    (lambda d: d.pop("seed"), "missing keys"),
    (lambda d: d.update(conditions=["none", "bridge_clamp"]), "unknown condition"),
    (lambda d: d.update(positions=["mean"]), "unknown position"),
    (lambda d: d["models"].update(bad="../runs/x"), "model 'bad'"),
    (lambda d: d.update(eval_set={"model": "exp3", "condition": "bridge", "position": "span_max"}), "eval_set"),
    (lambda d: d["comparisons"].update(x=["exp2/bridge/final_token", "exp2/wrong/span_max"]), "comparison 'x'"),
    (lambda d: d["comparisons"].update(x=["exp2/bridge"]), "comparison 'x'"),
    (lambda d: d.update(null_top_m=50), "top_m"),
])
def test_config_validation(tmp_path, change, message):
    with pytest.raises(ValueError, match=message):
        load_selectivity_config(_write_config(tmp_path, change))


# ---- a whole run on the tiny model, then the comparison --------------------------------------

def _tiny_config(tmp_path, items):
    split = tmp_path / "splits.json"
    split.write_text('{"train": ["%s", "%s"]}' % (items[0].name, items[4].name), encoding="utf-8")
    return dataclasses.replace(
        load_selectivity_config(), models={"exp2": None}, split_file=split, out_dir=tmp_path / "out",
        min_other_prompts=3, n_permutations=3, null_top_m=3, n_top=5, max_list=20,
        comparisons={"bypass": (RunKey("exp2", "none", "span_max"), RunKey("exp2", "bridge", "span_max"))})


def test_run_writes_every_output(js, tmp_path):
    items = _items()
    cfg = _tiny_config(tmp_path, items)
    analyse_model(js, items, cfg, "exp2")
    for key in cfg.run_keys("exp2"):
        folder = key.folder(cfg.out_dir)
        payload = score_files.load_scores(folder / "scores.pt")
        assert payload["bridges"] == ["France", "Germany", "Spain", "Italy", "Mars"]
        assert payload["scores"].dtype == torch.float16 and payload["scores"].shape == (5, len(js.lm.tokenizer))
        assert payload["scored"].tolist() == [True, True, True, True, False]
        rows = files.read_csv(folder / "tokens.csv")
        assert rows[0] == TOKENS_HEADER and {r[0] for r in rows[1:]} == {"France", "Germany", "Spain", "Italy"}
        summary = files.read_json(folder / "summary.json")
        assert summary["bridges_skipped"].keys() == {"Mars"} and summary["n_items"] == len(items)
        france = summary["per_bridge"]["France"]
        assert france["prompts_used"] == 4 and france["n_subjects"] == 2 and france["shuffle_can_move"]
        assert (france["own_token_rank"] is None) == (key.condition == "bridge")
        assert france["train_split"] and not summary["per_bridge"]["Spain"]["train_split"]
        assert summary["selective_count"]["train"]["n_bridges"] == 2
        assert {"n_masked_scores", "n_nonfinite_scores", "selective_by_kind", "config"} <= summary.keys()
        if key.condition == "bridge":
            assert payload["scores"][0, token_variants(js.lm.tokenizer, "France")].isnan().all()
        assert (folder / "selective_sets.json").exists() == (key == cfg.eval_set)
    sets = read_selective_sets(cfg.eval_set.folder(cfg.out_dir) / "selective_sets.json")
    assert set(sets.ranked) == {it.name for it in items if it.bridge in ("France", "Germany", "Spain")}
    assert sets.meta["hold_out"] == "subject" and sets.meta["n_items_with_list"] == 12
    summary = write_comparisons(cfg)
    assert files.read_csv(cfg.out_dir / "compare" / "bypass.csv")[0] == COMPARE_HEADER
    assert summary["bypass"]["a"] == "exp2/none/span_max" and "totals" in summary["bypass"]


def _save_run(cfg, key, bridges, scored, selective, tokens):
    """A hand-made run on disk: scores 1.0 where selective, thresholds 0.5."""
    scores = torch.zeros(len(bridges), 10)
    for b, ids in enumerate(selective):
        scores[b, ids] = 1.0
    folder = key.folder(cfg.out_dir)
    score_files.save_scores({"bridges": bridges, "scores": scores.half(), "thresholds": torch.full((len(bridges),), 0.5),
                             "scored": torch.tensor(scored), "selective": selective}, folder / "scores.pt")
    rows = [[b, 0, i, text, "1.0", "0.5", 1, kind] for (b, i), (text, kind) in tokens.items()]
    files.write_csv(folder / "tokens.csv", TOKENS_HEADER, rows)


def test_compare_gained_and_lost(tmp_path):
    a, b = RunKey("M", "none", "span_max"), RunKey("M", "bridge", "span_max")
    cfg = dataclasses.replace(load_selectivity_config(), out_dir=tmp_path, comparisons={"pair": (a, b)})
    _save_run(cfg, a, ["A", "B", "C"], [True, True, False], [[1, 2], [3], []],
              {("A", 1): ("t1", "bridge"), ("A", 2): ("t2", "other"), ("B", 3): ("t3", "template")})
    _save_run(cfg, b, ["B", "A", "C"], [True, True, True], [[], [2, 5], [4]],
              {("A", 2): ("t2", "other"), ("A", 5): ("t5", "subject"), ("C", 4): ("t4", "other")})
    summary = write_comparisons(cfg)["pair"]
    rows = files.read_csv(tmp_path / "compare" / "pair.csv")
    assert rows[0] == COMPARE_HEADER
    assert [r[:5] for r in rows[1:]] == [["A", "gained", "5", "t5", "subject"], ["A", "lost", "1", "t1", "bridge"],
                                         ["B", "lost", "3", "t3", "template"]]
    assert rows[1][5:] == ["0.000000", "1.000000", "0.500000", "0.500000"]
    assert summary["bridges"]["A"] == {"selective_a": 2, "selective_b": 2, "both": 1, "gained": 1, "lost": 1}
    assert summary["totals"]["lost"] == 2 and summary["gained_by_kind"] == {"subject": 1}
    assert summary["lost_by_kind"] == {"bridge": 1, "template": 1} and summary["not_scored_in_both"] == ["C"]
