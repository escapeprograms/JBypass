"""analysis/ without a real model: lens comparison maths on tiny synthetic lenses, ranks and stats,
rows and text, token text and word groups (real Qwen tokenizer), config, CSV round trip, figures."""

import json
import math
from pathlib import Path

import jlens
import pytest
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import PolyCollection
from matplotlib.colors import to_rgba

from analysis import files, run_replot
from analysis.config import DEFAULT_ANALYSIS_CONFIG, PAPER_FIGURE_KINDS, load_analysis_config
from analysis.lens_cosine import (
    LensComparison, compare_lenses, group_stats, layer_quantiles, percentiles, rank_order, shared_layers,
    token_ranks,
)
from analysis.plots import (
    EXTRAS, MIDDLE_LABEL, MIDDLE_PERCENTILE, PAPER_INK, PAPER_SIZES, REFERENCE, group_cosines_figure, group_ranks_figure,
    layer_summary_figure, rank_curves_figure,
)
from analysis.report import (
    LAYER_HEADER, UNTRACKED, comparison_summary, extremes_text, layer_rows, stats_and_quantiles, tracked_rows,
)
from analysis.run_lens_cosine import (
    PAPER_FIGURE_BUILDERS, summary_figure, titled_panels, write_figures, write_paper_figures,
)
from analysis.tokens import (
    COMMON_WORD, OTHER_BRIDGE, TRAIN_BRIDGE, TrackedToken, dropped_common_words, ids_of_role, token_texts,
    tokenless_words, tracked_tokens, visible_text, vocab_ids, word_groups,
)
from evaluation.cli_common import write_json
from evaluation.data_loading import TwoHopItem

D = 4
N_VOCAB = 10


def _lens(matrices: dict[int, torch.Tensor]) -> jlens.JacobianLens:
    d = next(iter(matrices.values())).shape[0]
    return jlens.JacobianLens(matrices, n_prompts=1, d_model=d)


def _random_lens(seed: int, layers=(0, 1, 2), d: int = D) -> jlens.JacobianLens:
    generator = torch.Generator().manual_seed(seed)
    return _lens({l: torch.randn(d, d, generator=generator) for l in layers})


def _W_U(d: int = D, n: int = N_VOCAB) -> torch.Tensor:
    return torch.randn(n, d, generator=torch.Generator().manual_seed(7))


def _compare(lens_a, lens_b, W_U=None, chunk_tokens: int = 4) -> LensComparison:
    W_U = _W_U() if W_U is None else W_U
    ids = list(range(W_U.shape[0]))
    return compare_lenses(lens_a, lens_b, W_U, ids, shared_layers(lens_a, lens_b), chunk_tokens)


def _hand_made() -> LensComparison:
    """Two layers, five tokens (ids 10-14) with known cosines."""
    cosine = torch.tensor([[0.9, 0.1, 0.5, 0.3, 0.7], [0.2, 0.4, 0.6, 0.8, 1.0]])
    return LensComparison([3, 5], [10, 11, 12, 13, 14], cosine, torch.ones_like(cosine) * 2)


def _item(name, bridge, swap_to=None, answers=("x",)) -> TwoHopItem:
    return TwoHopItem(name=name, category="c", prompt="p", bridge=bridge, answers=tuple(answers), swap_to=swap_to)


# ---- lens_cosine --------------------------------------------------------------------------

def test_identical_lenses_give_cosine_one_and_ratio_one():
    lens = _random_lens(0)
    cmp = _compare(lens, lens)
    assert cmp.cosine.shape == (3, N_VOCAB) == cmp.norm_ratio.shape
    assert torch.allclose(cmp.cosine, torch.ones_like(cmp.cosine))
    assert torch.allclose(cmp.norm_ratio, torch.ones_like(cmp.norm_ratio))


def test_negated_lens_gives_minus_one():
    lens = _random_lens(0)
    negated = _lens({l: -J for l, J in lens.jacobians.items()})
    cmp = _compare(lens, negated)
    assert torch.allclose(cmp.cosine, -torch.ones_like(cmp.cosine))
    assert torch.allclose(cmp.norm_ratio, torch.ones_like(cmp.norm_ratio))


def test_a_2d_rotation_gives_the_cosine_of_its_angle():
    angle = 0.7
    rotation = torch.tensor([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    cmp = _compare(_lens({0: torch.eye(2)}), _lens({0: rotation}), W_U=_W_U(d=2))
    assert torch.allclose(cmp.cosine, torch.full_like(cmp.cosine, math.cos(angle)), atol=1e-6)
    assert torch.allclose(cmp.norm_ratio, torch.ones_like(cmp.norm_ratio), atol=1e-6)


def test_a_scaled_lens_gives_cosine_one_and_the_scale_as_ratio():
    lens = _random_lens(1)
    scaled = _lens({l: 3.0 * J for l, J in lens.jacobians.items()})
    cmp = _compare(lens, scaled)
    assert torch.allclose(cmp.cosine, torch.ones_like(cmp.cosine))
    assert torch.allclose(cmp.norm_ratio, torch.full_like(cmp.norm_ratio, 3.0))


def test_chunk_size_does_not_change_the_result():
    lens_a, lens_b = _random_lens(2), _random_lens(3)
    reference = _compare(lens_a, lens_b, chunk_tokens=N_VOCAB)
    for chunk in (1, 3, 7, 100):
        cmp = _compare(lens_a, lens_b, chunk_tokens=chunk)
        assert torch.allclose(cmp.cosine, reference.cosine) and torch.allclose(cmp.norm_ratio, reference.norm_ratio)


def test_shared_layers_are_the_sorted_intersection():
    assert shared_layers(_random_lens(0, layers=(2, 0, 1)), _random_lens(1, layers=(1, 2, 3))) == [1, 2]


def test_rank_order_is_ascending_with_stable_ties():
    assert rank_order(torch.tensor([0.5, 0.1, 0.5, 0.1, -1.0])).tolist() == [4, 1, 3, 0, 2]


def test_token_ranks_and_percentiles():
    ranks = token_ranks(_hand_made())
    assert ranks.tolist() == [[4, 0, 2, 1, 3], [0, 1, 2, 3, 4]]
    assert percentiles(ranks, 5)[0].tolist() == [100.0, 0.0, 50.0, 25.0, 75.0]


def test_layer_quantiles_on_a_hand_made_comparison():
    q = layer_quantiles(_hand_made(), (0.0, 0.5, 1.0))
    assert q[3] == pytest.approx({0.0: 0.1, 0.5: 0.5, 1.0: 0.9})
    assert q[5] == pytest.approx({0.0: 0.2, 0.5: 0.6, 1.0: 1.0})


def test_group_stats_on_a_hand_made_comparison():
    stats = group_stats(_hand_made(), [11, 13])     # layer 3 cosines 0.1, 0.3 (ranks 0, 1); layer 5: 0.4, 0.8
    assert stats[3] == pytest.approx({"median_cosine": 0.2, "mean_percentile": 12.5, "n_tokens": 2})
    assert stats[5] == pytest.approx({"median_cosine": 0.6, "mean_percentile": 50.0, "n_tokens": 2})


def test_group_stats_rejects_a_token_not_compared():
    with pytest.raises(KeyError):
        group_stats(_hand_made(), [99])


# ---- report -------------------------------------------------------------------------------

def test_layer_rows_are_sorted_increasing_with_roles():
    texts = ["a", "b", "c", "d", "e"]
    tracked = {13: TrackedToken(TRAIN_BRIDGE, "Dee")}
    rows = layer_rows(_hand_made(), 0, texts, tracked)
    assert len(rows[0]) == len(LAYER_HEADER)
    assert [r[0] for r in rows] == [0, 1, 2, 3, 4]
    assert [r[1] for r in rows] == [11, 13, 12, 14, 10]
    cosines = [float(r[3]) for r in rows]
    assert cosines == sorted(cosines) and rows[0][2] == "b"
    assert [r[5] for r in rows] == [UNTRACKED, TRAIN_BRIDGE, UNTRACKED, UNTRACKED, UNTRACKED]


def test_tracked_rows_give_one_row_per_layer_and_token():
    tracked = {12: TrackedToken(COMMON_WORD, "see"), 11: TrackedToken(TRAIN_BRIDGE, "Bee")}
    rows = tracked_rows(_hand_made(), tracked, ["a", "b", "c", "d", "e"])
    assert [(r[0], r[3]) for r in rows] == [(3, 12), (3, 11), (5, 12), (5, 11)]
    assert rows[0][1:3] == (COMMON_WORD, "see") and rows[0][7] == 2 and rows[0][8] == "50.000"
    assert rows[3][7] == 1 and rows[3][8] == "25.000"


def test_extremes_text_lists_lowest_and_highest_per_layer():
    text = extremes_text(_hand_made(), ["a", "b", "c", "d", "e"], 2, "title")
    lines = text.splitlines()
    assert lines[0] == "title" and "layer 03, 2 lowest:" in lines and "layer 05, 2 highest:" in lines
    low = lines[lines.index("layer 03, 2 lowest:") + 1]
    assert low.split()[-1] == "b" and low.split()[0] == "0"


def test_stats_and_quantiles_restore_the_keys_json_turned_into_strings():
    cmp = _hand_made()
    stats = {TRAIN_BRIDGE: group_stats(cmp, [11, 13])}
    quantiles = layer_quantiles(cmp, (0.05, 0.5))
    entry = json.loads(json.dumps(comparison_summary(("a", "b"), cmp, (0.05, 0.5), stats)))
    assert stats_and_quantiles(entry) == (stats, quantiles)


# ---- tokens -------------------------------------------------------------------------------

def test_visible_text_shows_whitespace_and_control_characters():
    assert visible_text(" a\nb\tc\r") == "␣a\\nb\\tc\\r"
    assert visible_text("x​y ") == "x\\u{200B}y\\u{00A0}"
    assert visible_text("中国") == "中国"


def test_token_texts_decode_each_id_without_clean_up(tokenizer):
    ids = tokenizer(" the", add_special_tokens=False).input_ids
    assert token_texts(tokenizer, ids) == ["␣the"]
    assert vocab_ids(tokenizer) == list(range(len(tokenizer)))


def test_a_chinese_token_survives_the_csv_round_trip(tokenizer, tmp_path):
    ids = tokenizer("中国", add_special_tokens=False).input_ids
    assert len(ids) == 1
    rows = [(0, ids[0], token_texts(tokenizer, ids)[0], "0.500000", "1.000000", "")]
    path = tmp_path / "layer_00.csv"
    files.write_csv(path, LAYER_HEADER, rows)
    assert files.read_csv(path) == [list(LAYER_HEADER), [str(v) for v in rows[0]]]
    assert files.read_csv(path)[1][2] == "中国"


def test_word_groups_split_bridges_and_drop_dataset_words_from_common_words():
    items = [_item("a1", "Paris", swap_to="Rome", answers=("bread",)), _item("a2", "Paris"),
             _item("b1", "Oslo", answers=("River",)), _item("b2", "Rome")]
    common = ["table", "rome", "river", "Bread", "walk", "table"]
    groups = word_groups(items, {"a1", "a2"}, common)
    assert groups == {TRAIN_BRIDGE: ["Paris"], OTHER_BRIDGE: ["Oslo", "Rome"], COMMON_WORD: ["table", "walk"]}
    assert dropped_common_words(common, items) == {
        "rome": ["bridge", "swap_to"], "river": ["answer"], "Bread": ["answer"]}


def test_a_token_in_two_groups_keeps_the_earlier_group(tokenizer):
    groups = {TRAIN_BRIDGE: ["Paris"], COMMON_WORD: ["paris", "table"]}
    tracked = tracked_tokens(tokenizer, groups)
    paris_ids = set(tokenizer(" Paris", add_special_tokens=False).input_ids)
    assert all(tracked[i] == TrackedToken(TRAIN_BRIDGE, "Paris") for i in paris_ids)
    common = ids_of_role(tracked, COMMON_WORD)
    assert common and all(tracked[i].word == "table" for i in common)


def test_tokenless_words_lists_words_without_a_single_token_spelling(tokenizer):
    groups = {COMMON_WORD: ["table", "antidisestablishmentarianism"]}
    assert tokenless_words(tokenizer, groups) == {COMMON_WORD: ["antidisestablishmentarianism"]}


# ---- config -------------------------------------------------------------------------------

CONFIG_TEXT = """\
lenses:
  pre: {prefit: true}
  base: {file: ../lenses/base.pt}
  tuned: {file: ../lenses/tuned.pt, adapter: ../runs/tuned}
comparisons:
  main_cmp: [base, tuned]
  noise: [pre, base]
main: main_cmp
control: noise
panels: [main_cmp, noise]
titles: {main_cmp: Main, noise: Noise}
band_label: layers clamped
out_dir: ../out
bridge_dataset: jbypass
split_file: s.json
train_split: train
common_words_file: words.txt
chunk_tokens: 16
n_extremes: 3
quantiles: [0.05, 0.5, 0.95]
"""


def _write_config(tmp_path: Path, text: str = CONFIG_TEXT) -> Path:
    path = tmp_path / "c" / "analysis.yaml"
    path.parent.mkdir(parents=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_analysis_config_resolves_paths_against_its_folder(tmp_path):
    cfg = load_analysis_config(_write_config(tmp_path))
    assert cfg.lenses["pre"].is_prefit and cfg.lenses["pre"].adapter is None
    assert cfg.lenses["tuned"].file == (tmp_path / "lenses" / "tuned.pt").resolve()
    assert cfg.lenses["tuned"].adapter == (tmp_path / "runs" / "tuned").resolve()
    assert cfg.lenses["base"].adapter is None
    assert cfg.out_dir == (tmp_path / "out").resolve()
    assert cfg.split_file == (tmp_path / "c" / "s.json").resolve()
    assert cfg.common_words_file == (tmp_path / "c" / "words.txt").resolve()
    assert cfg.comparisons == {"main_cmp": ("base", "tuned"), "noise": ("pre", "base")}
    assert cfg.panels == ("main_cmp", "noise")
    assert cfg.paper_figures == ()                             # optional, none when absent
    assert cfg.quantiles == (0.05, 0.5, 0.95) and cfg.chunk_tokens == 16


@pytest.mark.parametrize("old, new", [
    ("noise: [pre, base]", "noise: [pre, nothing]"),
    ("control: noise", "control: other"),
    ("titles: {main_cmp: Main, noise: Noise}", "titles: {main_cmp: Main}"),
    ("pre: {prefit: true}", "pre: {prefit: true, file: x.pt}"),
    ("pre: {prefit: true}", "pre: {adapter: ../runs/x}"),
    ("panels: [main_cmp, noise]", "panels: [main_cmp]"),                    # control not a panel
    ("panels: [main_cmp, noise]", "panels: [main_cmp, noise, other]"),      # unknown panel
    ("panels: [main_cmp, noise]", "panels: [main_cmp, noise, main_cmp]"),   # panel listed twice
    ("band_label:", "paper_figures: {group_ranks: {s: {panels: [other], title: T, legend_loc: best}}}\nband_label:"),
    ("band_label:", "paper_figures: {group_ranks: {s: {panels: [], title: T, legend_loc: best}}}\nband_label:"),
    ("band_label:", "paper_figures: {group_ranks: {s: {panels: [noise], legend_loc: best}}}\nband_label:"),
    ("band_label:", "paper_figures: {group_ranks: {s: {panels: [noise], title: T, legend_loc: best, x: 1}}}\nband_label:"),
    ("band_label:", "paper_figures: {group_ranks: {s: {panels: [noise], title: T, legend_loc: best, legend_panel: 1}}}\nband_label:"),
    ("band_label:", "paper_figures: {group_ranks: {s: {panels: [noise], title: T, legend_loc: best, file: x.png}},"
                    " group_cosines: {t: {panels: [noise], title: T, legend_loc: best, file: x.png}}}\nband_label:"),
    ("band_label:", "paper_figures: {group_ranks: {s: {panels: [noise], title: T, legend_loc: best,"
                    " panel_titles: {main_cmp: X}}}}\nband_label:"),
    ("band_label:", "paper_figures: {rank_curves: {s: {panels: [noise], title: T, legend_loc: best}}}\nband_label:"),
])
def test_analysis_config_rejects_bad_names_and_lens_specs(tmp_path, old, new):
    with pytest.raises(ValueError):
        load_analysis_config(_write_config(tmp_path, CONFIG_TEXT.replace(old, new)))


def test_committed_analysis_config_loads():
    cfg = load_analysis_config(DEFAULT_ANALYSIS_CONFIG)
    assert cfg.comparisons[cfg.main] == ("base_refit", "exp2")
    assert cfg.comparisons[cfg.control] == ("prefit", "base_refit")
    assert cfg.lenses["exp2"].adapter.name == "mclamp" and cfg.lenses["prefit"].is_prefit
    assert cfg.panels == ("exp2_vs_base", "mctrl_vs_base", "exp2_vs_mctrl", "refit_noise")
    assert cfg.comparisons["mctrl_vs_base"] == ("base_refit", "mctrl")
    assert cfg.comparisons["exp2_vs_mctrl"] == ("mctrl", "exp2")
    assert [(s.kind, s.name, s.panels) for s in cfg.paper_figures] == [
        ("group_ranks", "exp2_vs_mctrl", ("exp2_vs_mctrl",)), ("group_cosines", "exp2_vs_mctrl", ("exp2_vs_mctrl",)),
        ("group_cosines", "all", cfg.panels)]
    assert all("ctrl" in s.title for s in cfg.paper_figures[:2])
    assert cfg.paper_figures[2].file == "group_cosines.png" and cfg.paper_figures[0].file == "group_ranks_exp2_vs_mctrl.png"
    assert cfg.paper_figures[2].legend_panel is None and set(cfg.paper_figures[2].panel_titles) == set(cfg.panels)
    assert set(PAPER_FIGURE_BUILDERS) == set(PAPER_FIGURE_KINDS)        # every configurable kind has a builder
    assert cfg.lenses["mctrl"].adapter.name == "mctrl" and cfg.lenses["mctrl"].file.name == "mctrl.pt"
    assert len(cfg.panels) - 2 <= len(EXTRAS)                  # main and control are not extra lines
    assert cfg.split_file.name == "splits_expanded.json" and cfg.train_split == "train"
    assert {0.05, 0.5, 0.95} <= set(cfg.quantiles)
    words = files.read_word_list(cfg.common_words_file)
    assert len(words) >= 250 and len(set(words)) == len(words) and all(w == w.lower() for w in words)


# ---- figures ------------------------------------------------------------------------------

Q = (0.05, 0.5, 0.95)       # the quantiles layer_summary_figure draws


def _comparisons(n: int, layers=(0, 1, 2)) -> list[LensComparison]:
    """n comparisons of distinct random lenses over `layers`."""
    return [_compare(_random_lens(2 * i, layers), _random_lens(2 * i + 1, layers)) for i in range(n)]


def _size(fig) -> list[float]:
    return list(fig.get_size_inches())


def test_rank_curves_figure_has_one_line_per_layer_in_each_panel():
    main, control = _comparisons(2)
    fig = rank_curves_figure([("Main", main), ("Control", control)])
    left, right = fig.axes[:2]
    assert len(left.get_lines()) == len(right.get_lines()) == len(main.layers)
    assert not left.collections and not right.collections and left.get_legend() is None     # no dots, no legend
    assert left.get_title() == "Main" and right.get_title() == "Control"
    assert len(fig.axes) == 3                                                               # the shared colour bar
    assert _size(fig) == pytest.approx([13, 5.6])


def test_four_panels_make_a_two_by_two_grid():
    cmps = _comparisons(4)
    titles = ["A", "B", "C", "D"]
    fig = rank_curves_figure(list(zip(titles, cmps)))
    panels = fig.axes[:4]
    assert len(fig.axes) == 5                                                               # the shared colour bar
    assert [ax.get_title() for ax in panels] == titles
    assert all(len(ax.get_lines()) == len(cmps[0].layers) for ax in panels)
    assert len({ax.get_ylim() for ax in panels}) == 1
    assert _size(fig) == pytest.approx([13, 11.2])
    ranks = group_ranks_figure(list(zip(titles, map(_figure_stats, cmps))), [1, 2], "band")
    assert [ax.get_title() for ax in ranks.axes] == titles and _size(ranks) == pytest.approx([13, 11.2])
    assert all(ax.get_ylim() == (0, 100) for ax in ranks.axes) and len(ranks.legends) == 1


def test_three_panels_hide_the_unused_slot():
    cmps = _comparisons(3)
    for fig in (rank_curves_figure(list(zip("ABC", cmps))),
                group_ranks_figure(list(zip("ABC", map(_figure_stats, cmps))), [1, 2], "band")):
        assert [ax.get_visible() for ax in fig.axes[:4]] == [True, True, True, False]
        assert [ax.get_title() for ax in fig.axes[:3]] == ["A", "B", "C"]


def test_rank_curves_figure_rejects_panels_with_different_layers():
    (wide,), (narrow,) = _comparisons(1), _comparisons(1, layers=(0, 1))
    with pytest.raises(ValueError, match="same layers"):
        rank_curves_figure([("A", wide), ("B", narrow)])


def _figure_stats(cmp: LensComparison) -> dict:
    return {TRAIN_BRIDGE: group_stats(cmp, [1, 2]), OTHER_BRIDGE: group_stats(cmp, [3]),
            COMMON_WORD: group_stats(cmp, [4, 5, 6])}


def _series_colors(ax) -> dict:
    """{gid: colour} of the gid-tagged lines of an axes."""
    return {line.get_gid(): line.get_color() for line in ax.get_lines() if line.get_gid() is not None}


def test_group_ranks_figure_has_one_line_per_group_per_panel_and_a_reference_line():
    main, control = _comparisons(2)
    stats = _figure_stats(main)
    fig = group_ranks_figure([("Main", stats), ("Control", _figure_stats(control))], [1, 2], "band")
    assert _size(fig) == pytest.approx([13, 5.6])
    left, right = fig.axes
    for ax in (left, right):
        groups = [line for line in ax.get_lines() if line.get_gid() in stats]
        assert sorted(line.get_gid() for line in groups) == sorted(stats)
        assert all(list(line.get_xdata()) == main.layers for line in groups)
        reference = [line for line in ax.get_lines() if line.get_gid() == REFERENCE]
        assert len(reference) == 1 and list(reference[0].get_ydata()) == [MIDDLE_PERCENTILE] * 2
        assert any(t.get_text() == "band (1-2)" for t in ax.texts)
    assert left.get_ylim() == (0, 100) and right.get_ylim() == (0, 100)
    pct = [line for line in left.get_lines() if line.get_gid() == TRAIN_BRIDGE][0].get_ydata()
    assert list(pct) == [stats[TRAIN_BRIDGE][l]["mean_percentile"] for l in main.layers]
    legend = [t.get_text() for t in fig.legends[0].get_texts()]
    assert len(legend) == len(stats) + 1 and MIDDLE_LABEL in legend[-1]
    summary = layer_summary_figure(("Main", layer_quantiles(main, Q)), stats, [],
                                   ("Control", layer_quantiles(control, Q)), [1, 2], "band")
    summary_colors = _series_colors(summary.axes[0])
    assert all(_series_colors(ax)[group] == summary_colors[group] for ax in (left, right) for group in stats)


def _cosine_panels(cmps: list[LensComparison], titles) -> list[tuple]:
    return [(title, (_figure_stats(cmp), layer_quantiles(cmp, Q))) for title, cmp in zip(titles, cmps)]


def test_group_cosines_figure_has_group_lines_a_vocab_median_and_a_wash_on_one_shared_axis():
    cmps = _comparisons(4)
    panels = _cosine_panels(cmps, "ABCD")
    fig = group_cosines_figure(panels, [1, 2], "band")
    assert [ax.get_title() for ax in fig.axes] == list("ABCD") and _size(fig) == pytest.approx([13, 11.2])
    for ax, (_, (stats, quantiles)) in zip(fig.axes, panels):
        lines = {line.get_gid(): line for line in ax.get_lines()}
        assert set(lines) == set(stats) | {REFERENCE}
        assert list(lines[TRAIN_BRIDGE].get_ydata()) == [stats[TRAIN_BRIDGE][l]["median_cosine"] for l in cmps[0].layers]
        assert list(lines[REFERENCE].get_ydata()) == [quantiles[l][0.5] for l in cmps[0].layers]
        assert sum(isinstance(c, PolyCollection) for c in ax.collections) == 1      # the 5-95% wash
        assert any(t.get_text() == "band (1-2)" for t in ax.texts)
    low, high = fig.axes[0].get_ylim()
    assert len({ax.get_ylim() for ax in fig.axes}) == 1 and (low, high) != (0, 100)
    assert low <= min(quantiles[l][0.05] for _, (_, quantiles) in panels for l in quantiles) and high <= 1.1
    legend = [t.get_text() for t in fig.legends[0].get_texts()]
    assert len(legend) == len(panels[0][1][0]) + 2 and "whole vocabulary (median)" in legend


def test_group_cosines_figure_needs_the_spread_quantiles():
    cmp = _comparisons(1)[0]
    with pytest.raises(ValueError, match="quantile"):
        group_cosines_figure([("A", (_figure_stats(cmp), layer_quantiles(cmp, (0.5,))))], [1], "band")


def test_layer_summary_figure_has_one_line_per_group():
    main, control = _comparisons(2)
    stats = _figure_stats(main)
    fig = layer_summary_figure(("Main", layer_quantiles(main, Q)), stats, [], ("Control", layer_quantiles(control, Q)),
                               [1, 2], "band")
    ax = fig.axes[0]
    assert len(ax.get_lines()) == 1 + len(stats) + 1          # whole vocabulary, each group, control
    assert all(len(line.get_xdata()) == len(main.layers) for line in ax.get_lines())
    assert sum(isinstance(c, PolyCollection) for c in ax.collections) >= 1   # the 5-95% wash
    assert len(fig.legends[0].get_texts()) == 1 + 1 + len(stats) + 1
    assert any(t.get_text() == "band (1-2)" for t in ax.texts)
    assert ax.get_title() == "Median cosine similarity per layer: Main" and _size(fig) == pytest.approx([13, 5.6])


def test_layer_summary_figure_draws_one_median_line_per_extra():
    main, *extras, control = _comparisons(4)
    stats = _figure_stats(main)
    titled = [("Extra one", layer_quantiles(extras[0], Q)), ("Extra two", layer_quantiles(extras[1], Q))]
    fig = layer_summary_figure(("Main", layer_quantiles(main, Q)), stats, titled,
                               ("Control", layer_quantiles(control, Q)), [1, 2], "band")
    ax = fig.axes[0]
    lines = {line.get_gid(): line for line in ax.get_lines()}
    for key, (_, quantiles) in zip(EXTRAS, titled):
        assert list(lines[key].get_ydata()) == [quantiles[l][0.5] for l in main.layers]
    legend = [t.get_text() for t in fig.legends[0].get_texts()]
    assert legend[-3:] == ["Extra one (whole vocabulary)", "Extra two (whole vocabulary)", "Control (whole vocabulary)"]
    colors = list(_series_colors(ax).values())
    assert len(colors) == len(set(colors)) == 1 + len(stats) + len(EXTRAS) + 1


def test_layer_summary_figure_rejects_more_extras_than_styles():
    q = layer_quantiles(_comparisons(1)[0], Q)
    with pytest.raises(ValueError, match="extra"):
        layer_summary_figure(("Main", q), {}, [(f"E{i}", q) for i in range(len(EXTRAS) + 1)], ("Control", q),
                             [1], "band")


def test_layer_summary_figure_needs_the_spread_quantiles():
    main = _compare(_random_lens(0), _random_lens(1))
    q = layer_quantiles(main, (0.5,))
    with pytest.raises(ValueError, match="quantile"):
        layer_summary_figure(("Main", q), {}, [], ("Control", q), [1], "band")


def _figure_inputs(cfg) -> tuple[dict, dict, dict]:
    """(results, stats, quantiles) for every comparison of cfg, on distinct random lenses."""
    results = dict(zip(cfg.comparisons, _comparisons(len(cfg.comparisons))))
    return (results, {name: _figure_stats(cmp) for name, cmp in results.items()},
            {name: layer_quantiles(cmp, Q) for name, cmp in results.items()})


def test_layer_summary_legend_fits_the_figure_with_the_committed_titles():
    cfg = load_analysis_config(DEFAULT_ANALYSIS_CONFIG)
    _, stats, quantiles = _figure_inputs(cfg)
    fig = summary_figure(cfg, quantiles, stats, [1, 2])
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    legend = fig.legends[0].get_window_extent(canvas.get_renderer())
    assert fig.bbox.x0 <= legend.x0 and legend.x1 <= fig.bbox.x1
    assert fig.bbox.y0 <= legend.y0 and legend.y1 <= fig.bbox.y1


FOUR_PANEL_CONFIG = (CONFIG_TEXT
                     .replace("  noise: [pre, base]\n", "  noise: [pre, base]\n  plain_cmp: [base, plain]\n"
                                                        "  cross: [plain, tuned]\n")
                     .replace("comparisons:", "  plain: {file: ../lenses/plain.pt, adapter: ../runs/plain}\ncomparisons:")
                     .replace("panels: [main_cmp, noise]", "panels: [main_cmp, plain_cmp, cross, noise]")
                     .replace("titles: {main_cmp: Main, noise: Noise}",
                              "titles: {main_cmp: Main, noise: Noise, plain_cmp: Plain, cross: Cross}"))


def test_titled_panels_follow_the_panels_order(tmp_path):
    cfg = load_analysis_config(_write_config(tmp_path, FOUR_PANEL_CONFIG))
    assert list(cfg.comparisons) == ["main_cmp", "noise", "plain_cmp", "cross"]
    assert titled_panels(cfg, {name: name for name in cfg.comparisons}) == [
        ("Main", "main_cmp"), ("Plain", "plain_cmp"), ("Cross", "cross"), ("Noise", "noise")]


PNGS = ["group_ranks.png", "layer_summary.png", "rank_curves.png"]   # group_cosines only via paper_figures
SOLO_CONFIG = FOUR_PANEL_CONFIG.replace(
    "band_label:", "paper_figures:\n"
                   "  group_ranks: {cross: {panels: [cross], title: 'Paper $M_{x}$', legend_loc: upper left}}\n"
                   "  group_cosines: {cross: {panels: [cross], title: 'Cos', legend_loc: lower right,"
                   " legend_anchor: [1.0, 0.06]}}\nband_label:")
GRID_CONFIG = FOUR_PANEL_CONFIG.replace(
    "band_label:", "paper_figures:\n"
                   "  group_cosines: {grid: {panels: [main_cmp, plain_cmp, cross, noise], title: Grid,"
                   " legend_loc: outside lower center, legend_panel: null, text_scale: 2.0,"
                   " panel_titles: {cross: Renamed}, band_label: short, file: group_cosines.png}}\nband_label:")
PAPER_PNGS = ["group_cosines_cross.png", "group_ranks_cross.png"]


def test_write_figures_writes_the_fixed_pngs_for_four_panels(tmp_path):
    cfg = load_analysis_config(_write_config(tmp_path, FOUR_PANEL_CONFIG))
    write_figures(cfg, *_figure_inputs(cfg), [1, 2])
    assert sorted(p.name for p in cfg.out_dir.iterdir()) == PNGS


def test_write_figures_adds_one_png_per_paper_figures_entry(tmp_path):
    cfg = load_analysis_config(_write_config(tmp_path, SOLO_CONFIG))
    write_figures(cfg, *_figure_inputs(cfg), [1, 2])
    assert sorted(p.name for p in cfg.out_dir.iterdir()) == sorted(PNGS + PAPER_PNGS)


@pytest.mark.parametrize("png, title", [("group_ranks_cross.png", "Paper $M_{x}$"), ("group_cosines_cross.png", "Cos")])
def test_paper_figure_is_one_panel_restyled_for_print(tmp_path, monkeypatch, png, title):
    cfg = load_analysis_config(_write_config(tmp_path, SOLO_CONFIG))
    saved = {}
    monkeypatch.setattr(files, "save_figure", lambda fig, path: saved.__setitem__(path.name, fig))
    write_paper_figures(cfg, *_figure_inputs(cfg)[1:], [1, 2])
    assert sorted(saved) == PAPER_PNGS
    fig = saved[png]
    (ax,) = [ax for ax in fig.axes if ax.get_visible()]
    assert fig.get_suptitle() == title and ax.get_title() == ""              # one title, the configured one
    assert not fig.legends and ax.get_legend() is not None                   # legend moved inside the panel
    assert ax.yaxis.label.get_fontsize() == PAPER_SIZES["label"]
    assert all(t.get_fontsize() == PAPER_SIZES["tick"] for t in ax.get_yticklabels())
    assert ax.spines["left"].get_edgecolor() == to_rgba(PAPER_INK)
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    legend = ax.get_legend().get_window_extent(canvas.get_renderer())
    assert ax.bbox.x0 <= legend.x0 and legend.x1 <= ax.bbox.x1               # inside the plot area


def test_one_panel_group_ranks_legend_fits_the_figure():
    stats = _figure_stats(_comparisons(1)[0])
    fig = group_ranks_figure([("Only", stats)], [1, 2], "band")
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    legend = fig.legends[0].get_window_extent(canvas.get_renderer())
    assert fig.bbox.x0 <= legend.x0 and legend.x1 <= fig.bbox.x1


def test_grid_paper_figure_keeps_a_scaled_legend_below_and_uses_its_own_titles(tmp_path, monkeypatch):
    cfg = load_analysis_config(_write_config(tmp_path, GRID_CONFIG))
    saved = {}
    monkeypatch.setattr(files, "save_figure", lambda fig, path: saved.__setitem__(path.name, fig))
    write_paper_figures(cfg, *_figure_inputs(cfg)[1:], [1, 2])
    assert sorted(saved) == ["group_cosines.png"]                               # `file` overrides the name
    fig = saved["group_cosines.png"]
    panels = [ax for ax in fig.axes if ax.get_visible()]
    assert [ax.get_title() for ax in panels] == ["Main", "Plain", "Renamed", "Noise"]   # panel_titles override
    assert len(fig.legends) == 1 and all(ax.get_legend() is None for ax in panels)   # legend_panel null: below
    assert fig.legends[0].get_texts()[0].get_fontsize() == 2.0 * PAPER_SIZES["legend"]
    assert panels[0].yaxis.label.get_fontsize() == 2.0 * PAPER_SIZES["label"]
    assert all(text.get_text() == "short (1-2)" for ax in panels for text in ax.texts)  # band_label override


def test_replot_redraws_the_fixed_pngs_from_saved_results(tmp_path):
    cfg = load_analysis_config(_write_config(tmp_path, FOUR_PANEL_CONFIG))
    results, stats, _ = _figure_inputs(cfg)
    comparisons = {}
    for name, cmp in results.items():
        files.save_comparison(cmp, cfg.out_dir / name / "comparison.pt")
        comparisons[name] = comparison_summary(cfg.comparisons[name], cmp, Q, stats[name])
    write_json({"band": [1, 2], "comparisons": comparisons}, cfg.out_dir / "summary.json")
    run_replot.main(["--analysis_config", str(tmp_path / "c" / "analysis.yaml")])
    assert sorted(p.name for p in cfg.out_dir.glob("*.png")) == PNGS
