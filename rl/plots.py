"""The pass@k figures, built on matplotlib.figure.Figure directly (no pyplot, no global rcParams) in
the house style of analysis/plot_style.py. Each function returns the Figure; rl/run_plots.py (one
model) and rl/run_compare_plots.py (several models) save it. Splits and conditions come from the data,
in order of first appearance; nothing assumes how many.

Style: a fixed colour and marker per condition, the same in every figure (clean, bridge clamp and zero
ablation keep their slot even when the file holds only some of them; other conditions take the free
slots in order); text only in the text colours. Reader-facing names replace the code names. In the
figure that compares models, each RL arm takes the colour of the condition it was trained under and
base M a neutral gray, whichever models are drawn."""

import itertools
from collections.abc import Mapping, Sequence
from typing import NamedTuple

import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, MaxNLocator, NullLocator, PercentFormatter

from analysis.plot_style import (
    AXIS_LINE, LEGEND_ONE_ROW, MARKER_RING, MARKER_SIZE, SERIES_LINE_WIDTH, SIZES, SURFACE, TEXT_MUTED, TEXT_PRIMARY,
    TEXT_SECONDARY, figure_legend, finish, style_axes,
)
from rl.pass_at_k import ConditionSummary, ItemRecord, models_on_split

# TODO(debt): the same hues as analysis/plots.py's COLORS; move the palette to analysis/plot_style.py.
SERIES_COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")   # blue, orange, aqua, yellow
SERIES_MARKERS = ("o", "s", "D", "^")
FIXED_SLOTS = {"none": 0, "bridge_clamp": 1, "bridge": 2}         # condition -> slot, kept in every figure
CONDITION_LABELS = {"none": "clean", "bridge_clamp": "bridge clamp", "bridge": "zero ablation"}
SPLIT_LABELS = {"train": "train", "test_unseen": "test, unseen bridges", "test_seen": "test, seen bridges"}
LABELLED_CONDITIONS = ("bridge_clamp",)     # conditions whose mixed-group shares are printed at each point
MODEL_LABELS = {"M": "base M", "grpo-none": "RL-none", "grpo-clamp": "RL-clamp", "grpo-zero": "RL-zero"}
MODEL_CONDITIONS = {"grpo-none": "none", "grpo-clamp": "bridge_clamp", "grpo-zero": "bridge"}  # arm -> trained under
REFERENCE_MODEL = "M"                       # the untrained reference: neutral gray, the fourth marker
REFERENCE_STYLE = (TEXT_SECONDARY, SERIES_MARKERS[3])

PANEL_WIDTH, PANEL_HEIGHT = 5.0, 4.2        # inches per panel, pass@k and mixed-group figures
CELL_WIDTH, CELL_HEIGHT = 4.4, 2.5          # inches per histogram cell
MIN_WIDTH = 8.0                             # inches: a one-panel figure still fits its title and legend
NARROW_LEGEND_COLUMNS = 1                   # legend columns under a figure one panel wide
SHARE_TOP = 1.04                            # y limit of the 0-to-1 share axes
LABELLED_SHARE_TOP = 1.1                    # same, with room for value labels above the line
GREEDY_X = 0.5                               # pass@k figure: x position of the greedy column (log2 axis)
SEPARATOR_X = 2 ** -0.5                      # rule between the greedy column and k = 1
GREEDY_DODGE = 0.22                          # log2 units between neighbouring models' greedy markers
INTERIOR_BINS = 10                           # histogram bins strictly between 0 and 1
END_BAR_X = (-0.16, 1.16)                    # histogram: centres of the "none right" and "all right" bars
END_BAR_WIDTH = 0.1
END_HATCH = "////"
BAR_GAP = 1.0                                # points of surface between adjacent bars
HEADROOM = 1.22                              # histogram y limit over the tallest bar, room for its label


def condition_label(condition: str) -> str:
    return CONDITION_LABELS.get(condition, condition.replace("_", " "))


def split_label(split: str) -> str:
    return SPLIT_LABELS.get(split, split.replace("_", " "))


def condition_styles(conditions: Sequence[str]) -> dict[str, tuple[str, str]]:
    """condition -> (colour, marker): FIXED_SLOTS first, the rest the free slots in order. ValueError
    past len(SERIES_COLORS) conditions (hues are never cycled)."""
    free = [s for s in range(len(SERIES_COLORS)) if s not in FIXED_SLOTS.values()]
    others = [c for c in conditions if c not in FIXED_SLOTS]
    if len(others) > len(free):
        raise ValueError(f"at most {len(free)} conditions besides {list(FIXED_SLOTS)}, got {others}")
    slots = {**{c: FIXED_SLOTS[c] for c in conditions if c in FIXED_SLOTS}, **dict(zip(others, free))}
    return {c: (SERIES_COLORS[slots[c]], SERIES_MARKERS[slots[c]]) for c in conditions}


def _check_model(tag: str) -> None:
    if tag not in MODEL_LABELS:
        raise ValueError(f"unknown model tag {tag!r}: no label or style for it (known: {list(MODEL_LABELS)})")


def model_label(tag: str) -> str:
    """The reader-facing name of a model tag; ValueError for a tag not in MODEL_LABELS."""
    _check_model(tag)
    return MODEL_LABELS[tag]


def model_style(tag: str) -> tuple[str, str]:
    """(colour, marker) of a model tag, the same in every figure whatever the other models: an RL arm
    takes the style of the condition it was trained under, the reference model REFERENCE_STYLE.
    ValueError for a tag not in MODEL_LABELS."""
    _check_model(tag)
    if tag == REFERENCE_MODEL:
        return REFERENCE_STYLE
    slot = FIXED_SLOTS[MODEL_CONDITIONS[tag]]
    return SERIES_COLORS[slot], SERIES_MARKERS[slot]


def _ordered(values) -> list:
    return list(dict.fromkeys(values))


def _summary_grid(summaries: Sequence[ConditionSummary]) -> tuple[list[str], list[str], dict]:
    """(splits, conditions, {(split, condition): summary})."""
    return (_ordered(s.split for s in summaries), _ordered(s.condition for s in summaries),
            {(s.split, s.condition): s for s in summaries})


def _panel_row(n_panels: int) -> tuple[Figure, list]:
    """One row of PANEL_WIDTH x PANEL_HEIGHT panels sharing y."""
    fig = Figure(figsize=(max(PANEL_WIDTH * n_panels, MIN_WIDTH), PANEL_HEIGHT), layout="constrained",
                 facecolor=SURFACE)
    return fig, list(fig.subplots(1, n_panels, sharey=True, squeeze=False)[0])


def _series(ax, xs, ys, style: tuple[str, str], label: str) -> Line2D:
    color, marker = style
    return ax.plot(xs, ys, color=color, linewidth=SERIES_LINE_WIDTH, marker=marker, markersize=MARKER_SIZE,
                   markeredgecolor=SURFACE, markeredgewidth=MARKER_RING, zorder=3, label=label)[0]


def _condition_handles(conditions: Sequence[str], styles: dict) -> list[Line2D]:
    """One legend line per condition, in its colour and marker."""
    return _style_handles([(styles[c], condition_label(c)) for c in conditions])


def _style_handles(entries: Sequence[tuple[tuple[str, str], str]]) -> list[Line2D]:
    """One legend line per ((colour, marker), label)."""
    return [Line2D([], [], color=color, marker=marker, linewidth=SERIES_LINE_WIDTH, markersize=MARKER_SIZE,
                   markeredgecolor=SURFACE, markeredgewidth=MARKER_RING, label=label)
            for (color, marker), label in entries]


def _log2_axis(ax, ticks: Sequence[float], labels: Sequence[str]) -> None:
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator(list(ticks)))
    ax.set_xticks(list(ticks), list(labels))
    ax.xaxis.set_minor_locator(NullLocator())


def _share_axis(ax, label: str | None, top: float = SHARE_TOP) -> None:
    """y from 0 to `top` shown as percent; `label` on the first panel only."""
    ax.set_ylim(0, top)
    _percent_ticks(ax)
    if label:
        ax.set_ylabel(label, color=TEXT_SECONDARY, fontsize=SIZES["label"])


def _percent_ticks(ax) -> None:
    """Shares on y as whole percents at round steps (no 2.5% ticks shown as "2%")."""
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))


def _legend(fig: Figure, handles: list, n_panel_columns: int) -> None:
    """figure_legend, in one column under a figure one panel wide."""
    figure_legend(fig, handles, LEGEND_ONE_ROW if n_panel_columns > 1 else NARROW_LEGEND_COLUMNS)


def _panel_title(split: str, by_key: dict, conditions: list[str]) -> str:
    items = next(by_key[split, c].items for c in conditions if (split, c) in by_key)
    return f"{split_label(split)} ({items} questions)"


def _suptitle(fig: Figure, text: str) -> None:
    fig.suptitle(text, color=TEXT_PRIMARY, fontsize=SIZES["title"])


# --- 1. pass@k ----------------------------------------------------------------------

class _Line(NamedTuple):
    """One line of a pass@k panel."""
    summary: ConditionSummary
    style: tuple[str, str]      # (colour, marker)
    label: str
    greedy_x: float = GREEDY_X  # x of the hollow greedy marker


def pass_at_k_figure(summaries: Sequence[ConditionSummary]) -> Figure:
    """pass@k against k (log2 axis, the k values as ticks), one panel per split and one line per
    condition; each condition's greedy accuracy as a hollow marker in a "greedy" column left of k = 1."""
    splits, conditions, by_key = _summary_grid(summaries)
    styles = condition_styles(conditions)
    fig, axes = _panel_row(len(splits))
    for i, (ax, split) in enumerate(zip(axes, splits)):
        ks = _pass_at_k_panel(ax, [_Line(by_key[split, c], styles[c], condition_label(c))
                                   for c in conditions if (split, c) in by_key])
        _pass_at_k_axes(ax, _panel_title(split, by_key, conditions), ks, first=i == 0)
    _legend(fig, [*_condition_handles(conditions, styles), _greedy_handle()], len(splits))
    _suptitle(fig, "pass@k: share of questions answered right at least once in k samples")
    return finish(fig)


def pass_at_k_by_model_figure(by_model: Mapping[str, Sequence[ConditionSummary]], split: str) -> Figure:
    """pass@k of several models on one split: one panel per condition (in order of first appearance),
    one line per model (in the mapping's order, a fixed style per tag, model_style), greedy accuracy
    hollow as in pass_at_k_figure but side by side in the mapping's order, so equal values stay
    visible; the legend on one row. ValueError for an unknown tag, a model without the split or
    without a condition another model has, or models with different question counts."""
    styles = {tag: model_style(tag) for tag in by_model}
    conditions, grid = models_on_split(by_model, split)
    items, greedy_xs = _common_items(grid), dict(zip(grid, _dodged_greedy_xs(len(grid))))
    fig, axes = _panel_row(len(conditions))
    for i, (ax, c) in enumerate(zip(axes, conditions)):
        lines = [_Line(grid[tag][c], styles[tag], model_label(tag), greedy_xs[tag]) for tag in grid]
        _pass_at_k_axes(ax, condition_label(c), _pass_at_k_panel(ax, lines), first=i == 0)
    handles = [*_style_handles([(styles[tag], model_label(tag)) for tag in grid]), _greedy_handle()]
    figure_legend(fig, handles, len(handles))
    _suptitle(fig, f"pass@k per model on {split_label(split)} ({items} questions), one panel per ablation")
    return finish(fig)


def _dodged_greedy_xs(n: int) -> list[float]:
    """n greedy-marker x positions centred on GREEDY_X, GREEDY_DODGE apart on the log2 axis."""
    return [GREEDY_X * 2 ** (GREEDY_DODGE * (i - (n - 1) / 2)) for i in range(n)]


def _common_items(grid: dict[str, dict[str, ConditionSummary]]) -> int:
    """The question count shared by every summary in the grid; ValueError if they differ."""
    counts = {tag: {s.items for s in per_model.values()} for tag, per_model in grid.items()}
    shared = set().union(*counts.values())
    if len(shared) != 1:
        raise ValueError(f"models were sampled on different numbers of questions: {counts}")
    return shared.pop()


def _pass_at_k_panel(ax, lines: Sequence[_Line]) -> list[int]:
    """Draw the lines, their greedy markers and the separator; return the k values drawn."""
    ks: list[int] = []
    ax.axvline(SEPARATOR_X, color=AXIS_LINE, linewidth=0.8, zorder=1)
    for s, style, label, greedy_x in lines:
        ks = _ordered([*ks, *s.pass_at_k])
        _series(ax, list(s.pass_at_k), list(s.pass_at_k.values()), style, label)
        ax.plot([greedy_x], [s.greedy_accuracy], linestyle="none", marker=style[1], markersize=MARKER_SIZE + 2,
                markerfacecolor=SURFACE, markeredgecolor=style[0], markeredgewidth=MARKER_RING, zorder=4)
    ax.set_xlim(GREEDY_X / 1.4, max(ks) * 1.4)
    return sorted(ks)


def _pass_at_k_axes(ax, title: str, ks: Sequence[int], first: bool) -> None:
    """Title, the greedy column and k values on a log2 x axis, shares on y (labelled on the first panel)."""
    style_axes(ax, title, "k, answers sampled per question (log scale)")
    _log2_axis(ax, [GREEDY_X, *ks], ["greedy", *map(str, ks)])
    _share_axis(ax, "questions with at least one right answer in k" if first else None)


def _greedy_handle() -> Line2D:
    """The legend entry explaining the hollow greedy markers."""
    return Line2D([], [], color=TEXT_MUTED, marker="o", linestyle="none", markersize=MARKER_SIZE,
                  markerfacecolor=SURFACE, markeredgewidth=MARKER_RING,
                  label="hollow: greedy answer (temperature 0, one per question)")


# --- 2. per-item accuracy histogram ---------------------------------------------------

def item_accuracy_figure(records: Sequence[ItemRecord]) -> Figure:
    """Histogram of per-item sample accuracy (correct / n), conditions as rows and splits as columns,
    y = share of the cell's items. Items with 0 of n and n of n right get their own hatched bars,
    set apart from the INTERIOR_BINS bins in between and labelled with their share."""
    splits, conditions = _ordered(r.split for r in records), _ordered(r.condition for r in records)
    styles, n = condition_styles(conditions), _common_n(records)
    cells = {(s, c): [r for r in records if (r.split, r.condition) == (s, c)] for s in splits for c in conditions}
    fig = Figure(figsize=(max(CELL_WIDTH * len(splits), MIN_WIDTH), CELL_HEIGHT * len(conditions) + 1.0),
                 layout="constrained", facecolor=SURFACE)
    grid = fig.subplots(len(conditions), len(splits), sharey=True, squeeze=False)
    for (row, c), (col, split) in itertools.product(enumerate(conditions), enumerate(splits)):
        ax, cell = grid[row, col], cells[split, c]
        _accuracy_bars(ax, cell, styles[c][0])
        style_axes(ax, f"{split_label(split)} ({len(cell)} questions)" if row == 0 else "",
                   f"right answers among a question's {n} samples" if row == len(conditions) - 1 else "")
        _accuracy_axes(ax, n, f"{condition_label(c)}\nshare of questions" if col == 0 else None)
    grid[0, 0].set_ylim(0, HEADROOM * max(_tallest_bar(cell) for cell in cells.values()))
    _legend(fig, [Patch(facecolor=TEXT_MUTED, hatch=END_HATCH, edgecolor=SURFACE,
                        label=f"all {n} wrong or all {n} right: almost never a mixed group, so little or no GRPO signal"),
                  Patch(facecolor=TEXT_MUTED, edgecolor=SURFACE, label="some right, some wrong")], len(splits))
    _suptitle(fig, f"How many of {n} sampled answers are right, per question")
    return finish(fig)


def _common_n(records: Sequence[ItemRecord]) -> str:
    """The sample count shared by every record, as text; "n" if they differ."""
    ns = {r.n for r in records}
    return str(ns.pop()) if len(ns) == 1 else "n"


def _accuracy_shares(cell: Sequence[ItemRecord]) -> tuple[float, np.ndarray, float]:
    """(share with none right, shares of the INTERIOR_BINS bins over (0, 1), share with all right)."""
    acc = np.array([r.correct / r.n for r in cell], dtype=float)
    if acc.size == 0:
        return 0.0, np.zeros(INTERIOR_BINS), 0.0
    interior, _ = np.histogram(acc[(acc > 0) & (acc < 1)], bins=np.linspace(0, 1, INTERIOR_BINS + 1))
    return float(np.mean(acc == 0)), interior / acc.size, float(np.mean(acc == 1))


def _tallest_bar(cell: Sequence[ItemRecord]) -> float:
    none, interior, every = _accuracy_shares(cell)
    return max(none, every, float(interior.max()), 0.05)


def _accuracy_bars(ax, cell: Sequence[ItemRecord], color: str) -> None:
    none, interior, every = _accuracy_shares(cell)
    width = 1 / INTERIOR_BINS
    ax.bar(np.arange(INTERIOR_BINS) * width + width / 2, interior, width=width, color=color,
           edgecolor=SURFACE, linewidth=BAR_GAP)
    ends = ax.bar(END_BAR_X, [none, every], width=END_BAR_WIDTH, color=color, hatch=END_HATCH,
                  edgecolor=SURFACE, linewidth=BAR_GAP)
    for bar, share in zip(ends, (none, every)):
        ax.annotate(f"{share:.0%}", (bar.get_x() + bar.get_width() / 2, bar.get_height()), xytext=(0, 2),
                    textcoords="offset points", ha="center", va="bottom", color=TEXT_PRIMARY,
                    fontsize=SIZES["tick"])


def _accuracy_axes(ax, n: str, ylabel: str | None) -> None:
    """End-bar and interior ticks on x, whole percents on y, `ylabel` on the first column only."""
    ax.set_xticks([END_BAR_X[0], 0.25, 0.5, 0.75, END_BAR_X[1]], [f"0 of {n}", "25%", "50%", "75%", f"{n} of {n}"])
    ax.set_xlim(END_BAR_X[0] - END_BAR_WIDTH, END_BAR_X[1] + END_BAR_WIDTH)
    ax.grid(False, axis="x")
    _percent_ticks(ax)
    if ylabel:
        ax.set_ylabel(ylabel, color=TEXT_SECONDARY, fontsize=SIZES["label"])


# --- 3. mixed groups -------------------------------------------------------------------

def mixed_groups_figure(summaries: Sequence[ConditionSummary]) -> Figure:
    """Share of groups of G samples holding both a right and a wrong answer against G (log2 axis),
    one panel per split and one line per condition; LABELLED_CONDITIONS get their values printed."""
    splits, conditions, by_key = _summary_grid(summaries)
    styles = condition_styles(conditions)
    fig, axes = _panel_row(len(splits))
    for i, (ax, split) in enumerate(zip(axes, splits)):
        groups = _mixed_panel(ax, split, conditions, by_key, styles)
        style_axes(ax, _panel_title(split, by_key, conditions), "G, answers sampled per question (log scale)")
        _log2_axis(ax, groups, map(str, groups))
        ax.set_xlim(min(groups) / 1.4, max(groups) * 1.4)
        _share_axis(ax, "questions whose G answers are\nneither all right nor all wrong" if i == 0 else None,
                    LABELLED_SHARE_TOP)
    _legend(fig, _condition_handles(conditions, styles), len(splits))
    _suptitle(fig, "Groups GRPO can learn from: G samples with both a right and a wrong answer")
    return finish(fig)


def _mixed_panel(ax, split: str, conditions: list[str], by_key: dict, styles: dict) -> list[int]:
    """Draw the panel's lines and value labels; return the group sizes drawn."""
    groups: list[int] = []
    for c in conditions:
        if (split, c) not in by_key:
            continue
        shares = by_key[split, c].mixed_share
        groups = _ordered([*groups, *shares])
        _series(ax, list(shares), list(shares.values()), styles[c], condition_label(c))
        if c in LABELLED_CONDITIONS:
            for g, v in shares.items():
                ax.annotate(f"{v:.0%}", (g, v), xytext=(0, 7), textcoords="offset points", ha="center",
                            va="bottom", color=TEXT_PRIMARY, fontsize=SIZES["tick"])
    return sorted(groups)
