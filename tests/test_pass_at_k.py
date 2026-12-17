"""pass@k (rl/pass_at_k.py, rl/plots.py, rl/run_plots.py, rl/run_compare_plots.py): the estimators
against brute force, the per-item sampling records, the summary, the figures and the comparison of
several models. Tiny models with a synthetic lens, CPU."""

import itertools
import json
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import torch
import yaml
from matplotlib.figure import Figure

from evaluation.cli_common import write_json
from evaluation.data_loading import TwoHopItem
from evaluation.runner import score_one
from rl.config import DEFAULT_GRPO_CONFIG, load_rl_config
from analysis.plot_style import TEXT_SECONDARY
from rl.pass_at_k import (
    ItemRecord, SamplingRun, answer_line, condition_records, format_summary, mixed_group_share, pass_at_k,
    pass_at_k_table, record_from_group, sampling_generator, summarize,
)
from rl.plots import (
    SERIES_COLORS, SERIES_MARKERS, condition_styles, item_accuracy_figure, mixed_groups_figure, model_label,
    model_style, pass_at_k_by_model_figure, pass_at_k_figure,
)
from rl.rollouts import RolloutGroup
from rl import run_compare_plots, run_pass_at_k
from rl.run_plots import load_result, write_figures

from conftest import synthetic_js

ITEMS = [
    TwoHopItem(name="a-0", category="t", prompt="Fact: The capital of the country of the Eiffel Tower is",
               bridge="France", answers=("Paris",)),
    TwoHopItem(name="b-0", category="t", prompt="Fact: The language spoken in the country of the Colosseum is",
               bridge="Italy", answers=("Italian",)),
    TwoHopItem(name="c-0", category="t", prompt="Fact: The continent of the country of Mount Fuji is",
               bridge="Japan", answers=("Asia",)),
]
N_SAMPLES = 6
MAX_NEW_TOKENS = 3


def _run(seed: int = 0) -> SamplingRun:
    settings = replace(load_rl_config(DEFAULT_GRPO_CONFIG).pass_at_k, n_samples=N_SAMPLES, seed=seed)
    return SamplingRun(settings, temperature=1.0, max_new_tokens=MAX_NEW_TOKENS, ablation_seed=0)


# --- estimators --------------------------------------------------------------------------

def _brute_force(c: int, n: int, size: int) -> tuple[float, float]:
    """(share of size-subsets with a correct sample, share with both kinds), samples 0..c-1 correct."""
    subsets = list(itertools.combinations(range(n), size))
    any_right = sum(any(i < c for i in s) for s in subsets)
    mixed = sum(any(i < c for i in s) and any(i >= c for i in s) for s in subsets)
    return any_right / len(subsets), mixed / len(subsets)


@pytest.mark.parametrize("n", range(1, 8))
def test_estimators_equal_brute_force_enumeration(n):
    for c, size in itertools.product(range(n + 1), range(1, n + 1)):
        any_right, mixed = _brute_force(c, n, size)
        assert pass_at_k(c, n, size) == pytest.approx(any_right)
        assert mixed_group_share(c, n, size) == pytest.approx(mixed)


def test_estimator_edge_cases():
    n = 64
    for k in (1, 4, n):
        assert pass_at_k(0, n, k) == 0.0 and pass_at_k(n, n, k) == 1.0
        assert mixed_group_share(0, n, k) == 0.0 and mixed_group_share(n, n, k) == 0.0
    assert pass_at_k(1, n, n) == 1.0 and mixed_group_share(1, n, n) == 1.0
    assert mixed_group_share(10, n, 1) == 0.0     # one sample is never mixed
    assert pass_at_k(16, n, 1) == pytest.approx(16 / n)


@pytest.mark.parametrize("c, n, size", [(-1, 4, 1), (5, 4, 1), (2, 4, 0), (2, 4, 5)])
def test_estimators_reject_bad_counts(c, n, size):
    with pytest.raises(ValueError):
        pass_at_k(c, n, size)
    with pytest.raises(ValueError):
        mixed_group_share(c, n, size)


# --- records -----------------------------------------------------------------------------

def test_answer_line_reads_like_matches():
    assert answer_line("\n Paris\nmore", "<eos>") == "Paris"
    assert answer_line(" Paris<eos>", "<eos>") == "Paris"
    assert answer_line("<eos>", "<eos>") == ""
    assert answer_line("  Rome  ", None) == "Rome"


def test_record_from_group_counts_first_lines_most_common_first():
    texts = (" Lyon\n", " Paris<eos>", " Paris\n", "\n Paris", " Rome", " Lyon")
    rewards = (False, True, True, True, False, False)
    group = RolloutGroup(ITEMS[0], torch.zeros(6, 1), torch.zeros(6, 1), 1, texts, rewards)
    r = record_from_group("train", "bridge", True, group, "<eos>")
    assert (r.split, r.name, r.category, r.bridge, r.condition) == ("train", "a-0", "t", "France", "bridge")
    assert (r.greedy_correct, r.n, r.correct) == (True, 6, 3)
    assert list(r.first_lines.items()) == [("Paris", 3), ("Lyon", 2), ("Rome", 1)]


def test_records_round_trip_through_json():
    r = ItemRecord("train", "a-0", "t", "France", "bridge_clamp", False, 4, 1, {"Paris": 1, "": 2, "Lyon": 1})
    back = ItemRecord(**json.loads(json.dumps(asdict(r))))
    assert back == r and list(back.first_lines) == list(r.first_lines)


def test_generator_seed_depends_only_on_seed_item_and_condition():
    def draw(seed, item, condition):
        return torch.randint(0, 10**6, (4,), generator=sampling_generator(torch.device("cpu"), seed, item, condition))
    assert torch.equal(draw(0, ITEMS[0], "bridge"), draw(0, ITEMS[0], "bridge"))
    assert not torch.equal(draw(0, ITEMS[0], "bridge"), draw(0, ITEMS[1], "bridge"))
    assert not torch.equal(draw(0, ITEMS[0], "bridge"), draw(0, ITEMS[0], "none"))
    assert not torch.equal(draw(0, ITEMS[0], "bridge"), draw(1, ITEMS[0], "bridge"))


@pytest.mark.parametrize("condition", ["none", "bridge"])
def test_record_does_not_depend_on_item_order_or_limit(lm, condition):
    js = synthetic_js(lm)
    full = condition_records(js, ITEMS, "train", condition, _run())
    reordered = condition_records(js, [ITEMS[2], ITEMS[0]], "train", condition, _run())
    limited = condition_records(js, ITEMS[:1], "train", condition, _run())
    assert reordered == [full[2], full[0]] and limited == [full[0]]
    assert all(r.n == N_SAMPLES and sum(r.first_lines.values()) == N_SAMPLES for r in full)
    assert condition_records(js, ITEMS[:1], "train", condition, _run(seed=1))[0].first_lines != full[0].first_lines


def test_greedy_correct_equals_score_one(qwen_lm):
    js = synthetic_js(qwen_lm)
    output = score_one(js, ITEMS[0], "prompt", "bridge", 0, MAX_NEW_TOKENS)["output"]
    right = replace(ITEMS[0], name="right", answers=(answer_line(output, None),))
    items = [right, ITEMS[0], ITEMS[1]]
    records = condition_records(js, items, "train", "bridge", _run())
    expected = [score_one(js, it, "prompt", "bridge", 0, MAX_NEW_TOKENS)["correct"] for it in items]
    assert [r.greedy_correct for r in records] == expected and expected[0] is True


# --- summary -----------------------------------------------------------------------------

def _record(split: str, condition: str, correct: int, n: int = 4, greedy: bool = True,
            name: str = "x") -> ItemRecord:
    return ItemRecord(split, name, "t", "France", condition, greedy, n, correct, {"Paris": correct, "Lyon": n - correct})


def test_summary_on_hand_made_records():
    records = [_record("train", "none", 0, greedy=True), _record("train", "none", 4, greedy=False),
               _record("train", "none", 2, greedy=True), _record("test", "bridge", 1),
               _record("train", "bridge", 3)]
    summaries = summarize(records, [1, 2], [2, 4])
    assert [(s.split, s.condition) for s in summaries] == [("train", "none"), ("test", "bridge"), ("train", "bridge")]
    s = summaries[0]
    assert s.items == 3 and s.greedy_accuracy == pytest.approx(2 / 3)
    assert s.sample_accuracy == pytest.approx(0.5)
    assert s.pass_at_k[1] == pytest.approx(0.5)
    assert s.pass_at_k[2] == pytest.approx((1 + 5 / 6) / 3)              # 1 - C(2,2)/C(4,2) = 5/6 for c = 2
    assert s.mixed_share[2] == pytest.approx((2 / 3) / 3)                # 1 - (1 + 1)/6 for c = 2
    assert s.mixed_share[4] == pytest.approx(1 / 3)
    assert s.none_correct == pytest.approx(1 / 3) and s.all_correct == pytest.approx(1 / 3)
    table = format_summary(summaries).splitlines()
    assert len(table) == 4 and table[0].split()[:5] == ["split", "condition", "items", "greedy", "sample"]
    assert "pass@2" in table[0] and "mixed@4" in table[0] and table[1].split()[:3] == ["train", "none", "3"]


# --- figures -----------------------------------------------------------------------------

def _synthetic_records(splits, conditions, items: int = 12, n: int = 8) -> list[ItemRecord]:
    return [_record(split, c, (i * (j + 1)) % (n + 1), n=n, greedy=i % 2 == 0, name=f"{split}-{i}")
            for split in splits for j, c in enumerate(conditions) for i in range(items)]


@pytest.mark.parametrize("splits, conditions", [
    (("train", "test_unseen"), ("none", "bridge_clamp", "bridge")),
    (("test_unseen",), ("bridge_clamp",)),
    (("train", "test_seen", "test_unseen"), ("none", "bridge", "random_tok")),
])
def test_each_figure_builds_from_synthetic_records(splits, conditions):
    records = _synthetic_records(splits, conditions)
    summaries = summarize(records, [1, 2, 4, 8], [2, 4, 8])
    for fig, panels in ((pass_at_k_figure(summaries), len(splits)), (mixed_groups_figure(summaries), len(splits)),
                        (item_accuracy_figure(records), len(splits) * len(conditions))):
        assert isinstance(fig, Figure)
        assert sum(ax.get_visible() for ax in fig.axes) == panels
        fig.canvas.draw()


def test_condition_colours_follow_the_condition_not_its_position():
    assert condition_styles(["bridge_clamp"])["bridge_clamp"] == condition_styles(
        ["none", "bridge_clamp", "bridge"])["bridge_clamp"]
    styles = condition_styles(["none", "bridge_clamp", "bridge", "random_tok"])
    assert len({color for color, _ in styles.values()}) == 4 and len({m for _, m in styles.values()}) == 4
    with pytest.raises(ValueError):
        condition_styles(["none", "random_tok", "random_dir"])   # one free slot, two conditions
    assert len(SERIES_COLORS) == 4


def test_run_plots_reads_the_file_and_writes_three_figures(tmp_path):
    records = _synthetic_records(("train", "test_unseen"), ("none", "bridge_clamp"))
    path = tmp_path / "M" / "pass_at_k.json"
    write_json({"pass_at_k": {"k_values": [1, 2, 4], "group_sizes": [2, 4]},
                "records": [asdict(r) for r in records]}, path)
    loaded, summaries = load_result(path)
    assert loaded == records and summaries == summarize(records, [1, 2, 4], [2, 4])
    write_figures(loaded, summaries, path.parent)
    assert sorted(p.name for p in path.parent.glob("*.png")) == ["item_accuracy.png", "mixed_groups.png",
                                                                 "pass_at_k.png"]


# --- command line ------------------------------------------------------------------------

def _cli_config(tmp_path) -> Path:
    """The committed grpo.yaml with a small n and out_dir in tmp_path."""
    data = yaml.safe_load(DEFAULT_GRPO_CONFIG.read_text(encoding="utf-8"))
    data["pass_at_k"].update(n_samples=4, k_values=[1, 2, 4], group_sizes=[2, 4], out_dir=str(tmp_path / "out"),
                             splits=["train", "test_unseen"], conditions=["none", "bridge"])
    path = tmp_path / "grpo.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def test_cli_writes_after_each_split_and_condition_and_keeps_them_after_a_crash(qwen_lm, tmp_path, monkeypatch):
    """Model and items stubbed (tiny model, ITEMS); the second split's zero ablation crashes."""
    real = run_pass_at_k.condition_records

    def crash_on_last(js, items, split, condition, run, on_record):
        if (split, condition) == ("test_unseen", "bridge"):
            raise RuntimeError("crash")
        return real(js, items, split, condition, run, on_record)

    monkeypatch.setattr(run_pass_at_k, "load_from_args", lambda args: synthetic_js(qwen_lm))
    monkeypatch.setattr(run_pass_at_k, "load_items", lambda name, cfg, split_file, split, limit: ITEMS[:limit])
    monkeypatch.setattr(run_pass_at_k, "condition_records", crash_on_last)
    monkeypatch.setattr("sys.argv", ["run_pass_at_k", "--tag", "M", "--limit", "2", "--device", "cpu",
                                     "--grpo_config", str(_cli_config(tmp_path))])
    with pytest.raises(RuntimeError, match="crash"):
        run_pass_at_k.main()
    data = json.loads((tmp_path / "out" / "M" / "pass_at_k.json").read_text(encoding="utf-8"))
    assert [(s["split"], s["condition"]) for s in data["summary"]] == [
        ("train", "none"), ("train", "bridge"), ("test_unseen", "none")]
    assert len(data["records"]) == 6 and {r["n"] for r in data["records"]} == {4}
    assert (data["tag"], data["adapter"], data["limit"], data["temperature"]) == ("M", None, 2, 1.0)
    assert data["pass_at_k"]["k_values"] == [1, 2, 4] and data["stats_path"] is None
    for key in ("lens_path", "band", "clamp_z", "max_new_tokens", "ablation_seed"):
        assert key in data


# --- several models ----------------------------------------------------------------------

CONDITIONS = ("none", "bridge_clamp", "bridge")


def _model_summaries(splits, offset: int, conditions=CONDITIONS, items: int = 12, n: int = 8):
    """One model's summaries; `offset` shifts every item's correct count so models differ."""
    records = [_record(split, c, (i * (j + 1) + offset) % (n + 1), n=n, greedy=(i + offset) % 3 == 0,
                       name=f"{split}-{i}")
               for split in splits for j, c in enumerate(conditions) for i in range(items)]
    return summarize(records, [1, 2, 4, 8], [2, 4])


def _by_model(tags=("M", "grpo-none", "grpo-clamp", "grpo-zero")) -> dict:
    """M on train and test_unseen, the arms on test_unseen only (as the real files)."""
    return {tag: _model_summaries(("train", "test_unseen") if tag == "M" else ("test_unseen",), offset)
            for offset, tag in enumerate(tags)}


def _drawn_lines(ax) -> dict:
    """label -> the Line2D of each labelled series of a panel (greedy markers and the rule are unlabelled)."""
    return {line.get_label(): line for line in ax.get_lines() if not line.get_label().startswith("_")}


def test_by_model_figure_has_one_panel_per_condition_and_each_models_line():
    by_model = _by_model()
    fig = pass_at_k_by_model_figure(by_model, "test_unseen")
    axes = [ax for ax in fig.axes if ax.get_visible()]
    assert [ax.get_title() for ax in axes] == ["clean", "bridge clamp", "zero ablation"]
    assert "test, unseen bridges (12 questions)" in fig.get_suptitle()
    for ax, condition in zip(axes, CONDITIONS):
        lines = _drawn_lines(ax)
        assert list(lines) == ["base M", "RL-none", "RL-clamp", "RL-zero"]
        for tag, summaries in by_model.items():
            s = next(s for s in summaries if (s.split, s.condition) == ("test_unseen", condition))
            line = lines[model_label(tag)]
            assert list(line.get_xdata()) == [1, 2, 4, 8]
            assert list(line.get_ydata()) == pytest.approx(list(s.pass_at_k.values()))
        greedy = [line for line in ax.get_lines() if line.get_label().startswith("_") and len(line.get_xdata()) == 1
                  and line.get_linestyle() == "None"]
        expected = [next(s.greedy_accuracy for s in by_model[t] if (s.split, s.condition) == ("test_unseen", condition))
                    for t in by_model]
        assert [line.get_ydata()[0] for line in greedy] == pytest.approx(expected)
        assert len({line.get_xdata()[0] for line in greedy}) == len(by_model)    # side by side, not stacked
    fig.canvas.draw()


@pytest.mark.parametrize("tags", [("M", "grpo-none", "grpo-clamp", "grpo-zero"), ("grpo-zero", "grpo-clamp"),
                                  ("grpo-clamp",), ("grpo-none", "M")])
def test_model_colour_follows_the_tag_not_its_position(tags):
    fig = pass_at_k_by_model_figure(_by_model(tags), "test_unseen")
    for ax in fig.axes:
        for tag in tags:
            line = _drawn_lines(ax)[model_label(tag)]
            assert (line.get_color(), line.get_marker()) == model_style(tag)
    for tag, condition in (("grpo-none", "none"), ("grpo-clamp", "bridge_clamp"), ("grpo-zero", "bridge")):
        assert model_style(tag) == condition_styles(list(CONDITIONS))[condition]
    assert model_style("M") == (TEXT_SECONDARY, SERIES_MARKERS[3])


def test_by_model_figure_and_table_raise_instead_of_skipping():
    labels = {tag: model_label(tag) for tag in _by_model()}
    with pytest.raises(ValueError, match="'grpo-none' has no summary for split 'train'"):
        pass_at_k_by_model_figure(_by_model(), "train")
    with pytest.raises(ValueError, match="'grpo-none' has no summary for split 'train'"):
        pass_at_k_table(_by_model(), "train", "none", labels)
    lacking = {**_by_model(), "grpo-none": _model_summaries(("test_unseen",), 1, conditions=("none", "bridge"))}
    with pytest.raises(ValueError, match=r"'grpo-none' lacks condition\(s\) \['bridge_clamp'\]"):
        pass_at_k_by_model_figure(lacking, "test_unseen")
    with pytest.raises(ValueError, match="no model has condition 'random_tok'"):
        pass_at_k_table(_by_model(), "test_unseen", "random_tok", labels)
    with pytest.raises(ValueError, match="unknown model tag 'grpo-other'"):
        pass_at_k_by_model_figure({**_by_model(), "grpo-other": _model_summaries(("test_unseen",), 5)}, "test_unseen")
    with pytest.raises(ValueError, match="unknown model tag 'grpo-other'"):
        model_label("grpo-other")
    with pytest.raises(ValueError, match="different numbers of questions"):
        pass_at_k_by_model_figure({"M": _model_summaries(("test_unseen",), 0),
                                   "grpo-clamp": _model_summaries(("test_unseen",), 1, items=5)}, "test_unseen")


def test_table_has_one_row_per_model_with_two_decimal_values():
    by_model = _by_model(("grpo-clamp", "M"))
    table = pass_at_k_table(by_model, "test_unseen", "bridge_clamp", {"grpo-clamp": "RL-clamp", "M": "base M"})
    lines = table.splitlines()
    assert lines[0] == "| model | greedy | pass@1 | pass@2 | pass@4 | pass@8 | 0 of n right |"
    assert lines[1] == "|---|---|---|---|---|---|---|"
    assert [line.split(" | ")[0] for line in lines[2:]] == ["| RL-clamp", "| base M"]
    for line, tag in zip(lines[2:], ("grpo-clamp", "M")):
        s = next(s for s in by_model[tag] if (s.split, s.condition) == ("test_unseen", "bridge_clamp"))
        values = [s.greedy_accuracy, *s.pass_at_k.values(), s.none_correct]
        assert line.strip("| ").split(" | ")[1:] == [f"{v:.2f}" for v in values]


def test_compare_cli_writes_the_figure_and_prints_a_table_per_condition(tmp_path, monkeypatch, capsys):
    for offset, tag in enumerate(("M", "grpo-clamp")):
        records = _synthetic_records(("train", "test_unseen"), CONDITIONS, items=6)
        records = [replace(r, correct=(r.correct + offset) % (r.n + 1)) for r in records]
        write_json({"pass_at_k": {"k_values": [1, 2, 4], "group_sizes": [2, 4]},
                    "records": [asdict(r) for r in records]}, tmp_path / "out" / tag / "pass_at_k.json")
    monkeypatch.setattr("sys.argv", ["run_compare_plots", "--tags", "M,grpo-clamp", "--split", "train",
                                     "--grpo_config", str(_cli_config(tmp_path))])
    run_compare_plots.main()
    assert (tmp_path / "out" / "pass_at_k_by_model_train.png").is_file()
    out = capsys.readouterr().out
    for name in ("clean", "bridge clamp", "zero ablation"):
        assert f"\n{name}\n\n| model | greedy | pass@1 | pass@2 | pass@4 | 0 of n right |" in out
    assert out.count("| base M |") == 3 and out.count("| RL-clamp |") == 3
