"""The analysis figures, built on matplotlib.figure.Figure directly (no pyplot, no global rcParams).
Each function returns the Figure; analysis/files.py saves it. The only module that imports matplotlib.

A panel is `(title, data)`. rank_curves, group_ranks and group_cosines draw one panel per comparison,
PANEL_COLUMNS per row on a shared y axis; layer_summary draws the main comparison in detail, then the whole-vocabulary
median of each extra comparison and of the control.

Style: one blue ramp, light to dark, for layer depth (ordered); a fixed colour and marker per word
group, the same in every figure; gray for the noise-floor control; dark neutral inks for the extra
comparisons; text only in the text colours."""

from dataclasses import dataclass
from math import ceil

import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.text import Text
from matplotlib.ticker import FuncFormatter

from analysis.lens_cosine import LensComparison, rank_order
from analysis.tokens import COMMON_WORD, OTHER_BRIDGE, TRAIN_BRIDGE

SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
TEXT_MUTED = "#898781"
GRID = "#e1e0d9"
AXIS_LINE = "#c3c2b7"
BAND_WASH = "#ecebe5"
FONT_FAMILY = ["Segoe UI", "DejaVu Sans"]
LAYER_RAMP = ["#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6",
              "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]
LAYER_CMAP = LinearSegmentedColormap.from_list("layer_depth", LAYER_RAMP)

VOCAB = "whole_vocabulary"
CONTROL = "control"
# TODO(debt): panels double as layer_summary's extra lines; a third needs a third validated style or a separate config list
EXTRAS = ("extra_1", "extra_2")     # series keys of the extra comparisons' median lines in layer_summary_figure
COLORS = {VOCAB: "#2a78d6", TRAIN_BRIDGE: "#eb6834", COMMON_WORD: "#1baf7a", OTHER_BRIDGE: "#eda100",
          CONTROL: "#898781", EXTRAS[0]: "#52514e", EXTRAS[1]: "#0b0b0b"}
MARKERS = {VOCAB: "o", TRAIN_BRIDGE: "D", COMMON_WORD: "s", OTHER_BRIDGE: "^", CONTROL: "v",
           EXTRAS[0]: "P", EXTRAS[1]: "X"}
LABELS = {VOCAB: "whole vocabulary", TRAIN_BRIDGE: "train bridge", COMMON_WORD: "common word",
          OTHER_BRIDGE: "other bridge"}
REFERENCE = "reference"     # gid of the gray reference line: 50th percentile (group_ranks), vocabulary median (group_cosines)
MIDDLE_PERCENTILE = 50.0
MIDDLE_LABEL = "middle of the vocabulary"

LAYER_LINE_WIDTH = 0.9      # points (about 1.2 px)
SERIES_LINE_WIDTH = 1.5     # points (about 2 px)
REFERENCE_LINE_WIDTH = 0.8  # points (about 1 px)
REFERENCE_STYLE = dict(color=TEXT_MUTED, linewidth=REFERENCE_LINE_WIDTH, linestyle="-")
MARKER_SIZE = 6.0           # points across (about 8 px)
MARKER_RING = 1.5           # points (about 2 px), in the surface colour
SPREAD = (0.05, 0.95)       # whole-vocabulary quantiles of the wash in layer_summary_figure
MEDIAN = 0.5
WASH_ALPHA = 0.1
SIZES = {"title": 12, "label": 10, "tick": 9, "legend": 9}
LEGEND_ONE_ROW = 4           # most legend entries kept on one row below a figure
LEGEND_COLUMNS = 3           # columns of a legend longer than LEGEND_ONE_ROW
LEGEND_NARROW = 2            # most legend columns below a figure one panel wide
PANEL_COLUMNS = 2            # panels per row in rank_curves_figure, group_ranks_figure and group_cosines_figure
PANEL_WIDTH = 6.5            # inches per panel
PANEL_HEIGHT = 5.6           # inches per row of panels
SUMMARY_SIZE = (13, 5.6)     # inches, layer_summary_figure
COLORBAR_ASPECT = 30         # colour bar length / width for one row of panels
PAPER_INK = "#000000"        # paper_figure: axes, ticks, labels and every text
PAPER_SIZES = {"title": 17, "label": 15, "tick": 13, "legend": 13, "note": 13}   # points, paper_figure
PAPER_LEGEND_STYLE = dict(ncols=1, labelspacing=0.4, frameon=True, facecolor=SURFACE, edgecolor="none",
                          framealpha=1.0)   # paper_figure's panel legend: opaque so grid lines do not run through it
PAPER_FIGURE_LEGEND_COLUMNS = 2   # paper_figure's legend below the figure (legend_panel None)


def rank_curves_figure(panels: list[tuple[str, LensComparison]]) -> Figure:
    """Cosine against word rank (0 = least similar), one line per layer coloured by depth, one panel
    per (title, comparison) on a shared y axis, one colour bar for all (raises ValueError if the
    comparisons cover different layers)."""
    fig, grid = _panel_figure(len(panels))
    layers = _common_layers([cmp for _, cmp in panels])
    for ax, (title, cmp) in zip(grid.flat, panels):
        _layer_curves(ax, cmp)
        _style_axes(ax, title, "word rank (0 = least similar)")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
    _first_column_ylabel(grid, "cosine similarity")
    _layer_colorbar(fig, grid, layers)
    fig.suptitle("How far each word's J-lens vector turned, per layer", color=TEXT_PRIMARY,
                 fontsize=SIZES["title"])
    return _finish(fig)


def _panel_grid(n_panels: int) -> tuple[int, int]:
    """(rows, cols): PANEL_COLUMNS panels per row, fewer columns only when there are fewer panels."""
    cols = min(n_panels, PANEL_COLUMNS)
    return ceil(n_panels / cols), cols


def _panel_figure(n_panels: int) -> tuple[Figure, np.ndarray]:
    """A figure of PANEL_WIDTH x PANEL_HEIGHT panels sharing y, as a 2-D axes grid; slots past
    n_panels are hidden."""
    rows, cols = _panel_grid(n_panels)
    fig = Figure(figsize=(PANEL_WIDTH * cols, PANEL_HEIGHT * rows), layout="constrained", facecolor=SURFACE)
    grid = fig.subplots(rows, cols, sharey=True, squeeze=False)
    for ax in grid.flat[n_panels:]:
        ax.set_visible(False)
    return fig, grid


def _first_column_ylabel(grid: np.ndarray, label: str) -> None:
    for ax in grid[:, 0]:
        ax.set_ylabel(label, color=TEXT_SECONDARY, fontsize=SIZES["label"])


def _common_layers(comparisons: list[LensComparison]) -> list[int]:
    """The layer list every comparison shares (one colour bar serves every panel); else ValueError."""
    layer_lists = sorted({tuple(cmp.layers) for cmp in comparisons})
    if len(layer_lists) != 1:
        raise ValueError(f"every panel must cover the same layers (one colour bar serves all), got {layer_lists}")
    return list(layer_lists[0])


def _layer_curves(ax, cmp: LensComparison) -> None:
    """One thin line per layer: that layer's cosines sorted ascending, against rank."""
    x = np.arange(len(cmp.token_ids))
    for row, layer in enumerate(cmp.layers):
        ax.plot(x, cmp.cosine[row, rank_order(cmp.cosine[row])].numpy(), color=_layer_color(row, cmp.layers),
                linewidth=LAYER_LINE_WIDTH, label=f"layer {layer}")
    ax.set_xlim(0, len(x) - 1)


def layer_summary_figure(main: tuple[str, dict[int, dict[float, float]]],
                         group_stats: dict[str, dict[int, dict]],
                         extras: list[tuple[str, dict[int, dict[float, float]]]],
                         control: tuple[str, dict[int, dict[float, float]]],
                         band: list[int], band_label: str) -> Figure:
    """Median cosine against layer for the main (title, quantiles): whole vocabulary with its SPREAD
    wash and one line per tracked group; then each extra comparison's whole-vocabulary median (at most
    len(EXTRAS)) and the control's in gray; the band layers shaded and labelled "<band_label> (first-last)"."""
    main_title, main_quantiles = main
    fig = Figure(figsize=SUMMARY_SIZE, layout="constrained", facecolor=SURFACE)
    ax = fig.subplots()
    layers = sorted(main_quantiles)
    handles = _vocab_series(ax, layers, main_quantiles)
    handles += _group_lines(ax, layers, group_stats, "median_cosine")
    handles += _reference_lines(ax, layers, extras, control)
    _layer_panel(ax, layers, band, band_label, f"Median cosine similarity per layer: {main_title}")
    ax.set_ylabel("cosine similarity", color=TEXT_SECONDARY, fontsize=SIZES["label"])
    _figure_legend(fig, handles)
    return _finish(fig)


def _reference_lines(ax, layers: list[int], extras: list[tuple[str, dict]], control: tuple[str, dict]) -> list[Line2D]:
    """The whole-vocabulary median line of each extra (title, quantiles), styled EXTRAS in order, then
    the control's in gray; returns their legend handles. Raises ValueError for more extras than EXTRAS."""
    if len(extras) > len(EXTRAS):
        raise ValueError(f"layer_summary_figure has styles for {len(EXTRAS)} extra comparisons, got "
                         f"{len(extras)}: {[title for title, _ in extras]}")
    keyed = [(key, *extra) for key, extra in zip(EXTRAS, extras)] + [(CONTROL, *control)]
    return [_series(ax, layers, _quantile_values(quantiles, layers, MEDIAN), key, f"{title} (whole vocabulary)")
            for key, title, quantiles in keyed]


def group_ranks_figure(panels: list[tuple[str, dict[str, dict[int, dict]]]],
                       band: list[int], band_label: str) -> Figure:
    """Mean percentile rank of each tracked group against layer (0 = least similar words, 100 = most
    similar), one panel per (title, group stats) on a shared 0-100 y axis, a gray reference line at the
    middle of the vocabulary, the band shaded and labelled on every panel, one legend below."""
    fig, grid = _group_panels_figure(panels, band, band_label, _rank_panel, "mean percentile rank (0 = least similar)",
                                     "Where each word group falls in the similarity ranking, per layer")
    grid[0, 0].set_ylim(0, 100)
    return _finish(fig)


def _rank_panel(ax, stats: dict[str, dict[int, dict]]) -> tuple[list[int], list]:
    """group_ranks' panel content: each group's mean percentile and the 50th-percentile line; (layers, handles)."""
    layers = _stats_layers(stats)
    return layers, _group_lines(ax, layers, stats, "mean_percentile") + [_middle_line(ax)]


def group_cosines_figure(panels: list[tuple[str, tuple[dict[str, dict[int, dict]], dict[int, dict[float, float]]]]],
                         band: list[int], band_label: str) -> Figure:
    """Absolute median cosine of each tracked group against layer, one panel per (title, (group stats,
    whole-vocabulary quantiles)) on one y axis shared by every panel (limits from the data), with a thin
    gray line at the whole-vocabulary median and its SPREAD wash; the band shaded and labelled on every
    panel, one legend below. Needs the 0.05, 0.5 and 0.95 quantiles (else ValueError)."""
    fig, grid = _group_panels_figure(panels, band, band_label, _cosine_panel, "median cosine similarity",
                                     "Median cosine of each word group's J-lens vector, per layer")
    _cosine_y_axis(grid[0, 0])
    return _finish(fig)


def _cosine_panel(ax, data: tuple[dict[str, dict[int, dict]], dict[int, dict[float, float]]]) -> tuple[list[int], list]:
    """group_cosines' panel content: each group's median cosine over the whole vocabulary's median line
    and SPREAD wash; (layers, handles)."""
    stats, quantiles = data
    layers = _stats_layers(stats)
    handles = _group_lines(ax, layers, stats, "median_cosine")
    return layers, handles + [_vocab_median_line(ax, layers, quantiles), _spread_wash(ax, layers, quantiles)]


def _cosine_y_axis(ax) -> None:
    """group_cosines' y scaling, the one place to change it: linear, limits fitted to every shared panel's data."""
    ax.set_yscale("linear")
    ax.autoscale(axis="y")


def _group_panels_figure(panels: list[tuple[str, object]], band: list[int], band_label: str, draw,
                         ylabel: str, title: str) -> tuple[Figure, np.ndarray]:
    """The per-layer word-group panel grid shared by group_ranks and group_cosines: `draw(ax, data) ->
    (layers, legend handles)` fills each (title, data) panel; then the band, axes styling, y label, title
    and one legend below (the last panel's handles). Returns (Figure, axes grid); y scaling is the caller's."""
    fig, grid = _panel_figure(len(panels))
    for ax, (panel_title, data) in zip(grid.flat, panels):
        layers, handles = draw(ax, data)
        _layer_panel(ax, layers, band, band_label, panel_title)
    _first_column_ylabel(grid, ylabel)
    fig.suptitle(title, color=TEXT_PRIMARY, fontsize=SIZES["title"])
    _figure_legend(fig, handles, LEGEND_ONE_ROW if grid.shape[1] > 1 else LEGEND_NARROW)
    return fig, grid


def _stats_layers(stats: dict[str, dict[int, dict]]) -> list[int]:
    """The sorted layers of a group-stats dict (every group covers the same layers)."""
    return sorted(next(iter(stats.values())))


def _group_lines(ax, layers: list[int], group_stats: dict[str, dict[int, dict]], field: str) -> list[Line2D]:
    """One series per tracked group of its per-layer `field`; returns the legend handles."""
    return [_series(ax, layers, [stats[l][field] for l in layers], group,
                    f"{LABELS[group]} ({stats[layers[0]]['n_tokens']} tokens)")
            for group, stats in group_stats.items()]


def _middle_line(ax) -> Line2D:
    """A thin solid gray line at the 50th percentile; returns its legend handle (labelled in the legend,
    since a label on the plot collides with the group lines, which hover around 50)."""
    ax.axhline(MIDDLE_PERCENTILE, zorder=1, gid=REFERENCE, **REFERENCE_STYLE)
    return Line2D([], [], label=f"{MIDDLE_LABEL} (50th percentile)", **REFERENCE_STYLE)


def _vocab_median_line(ax, layers: list[int], quantiles: dict[int, dict[float, float]]) -> Line2D:
    """A thin solid gray line at the whole vocabulary's median per layer (gid REFERENCE); returns its legend handle."""
    ax.plot(layers, _quantile_values(quantiles, layers, MEDIAN), zorder=2, gid=REFERENCE, **REFERENCE_STYLE)
    return Line2D([], [], label=f"{LABELS[VOCAB]} (median)", **REFERENCE_STYLE)


def _layer_panel(ax, layers: list[int], band: list[int], band_label: str, title: str) -> None:
    """Shared layout of a per-layer panel: band shaded and labelled, styled axes, one tick every two layers."""
    _shade_band(ax, band, band_label)
    _style_axes(ax, title, "layer")
    ax.set_xlim(layers[0] - 0.5, layers[-1] + 0.5)
    ax.set_xticks(layers[::2])


def _vocab_series(ax, layers: list[int], quantiles: dict[int, dict[float, float]]) -> list:
    """The whole-vocabulary median line and its SPREAD wash; returns their two legend handles."""
    wash = _spread_wash(ax, layers, quantiles)
    line = _series(ax, layers, _quantile_values(quantiles, layers, MEDIAN), VOCAB, LABELS[VOCAB])
    return [line, wash]


def _spread_wash(ax, layers: list[int], quantiles: dict[int, dict[float, float]]) -> Patch:
    """A light wash in the vocabulary colour between the SPREAD quantiles; returns its legend handle."""
    low, high = (_quantile_values(quantiles, layers, q) for q in SPREAD)
    ax.fill_between(layers, low, high, color=COLORS[VOCAB], alpha=WASH_ALPHA, linewidth=0)
    return Patch(color=COLORS[VOCAB], alpha=WASH_ALPHA,
                 label=f"{LABELS[VOCAB]}, {SPREAD[0] * 100:.0f}th-{SPREAD[1] * 100:.0f}th percentile")


def _quantile_values(quantiles: dict[int, dict[float, float]], layers: list[int], q: float) -> list[float]:
    missing = [l for l in layers if q not in quantiles[l]]
    if missing:
        raise ValueError(f"the {q} quantile is missing (layers {missing}); add it to `quantiles` in analysis.yaml")
    return [quantiles[l][q] for l in layers]


def _series(ax, layers: list[int], values: list[float], key: str, label: str) -> Line2D:
    """A 2 px line with ringed markers in `key`'s colour and marker (gid = key); returns its legend handle."""
    ax.plot(layers, values, color=COLORS[key], linewidth=SERIES_LINE_WIDTH, marker=MARKERS[key],
            markersize=MARKER_SIZE, markeredgecolor=SURFACE, markeredgewidth=MARKER_RING, zorder=3, gid=key)
    return _handle(key, label)


def _shade_band(ax, band: list[int], label: str) -> None:
    """A light neutral wash over the band's layers, labelled in words at the bottom."""
    ax.axvspan(band[0] - 0.5, band[-1] + 0.5, color=BAND_WASH, zorder=0, linewidth=0)
    ax.text((band[0] + band[-1]) / 2, 0.015, f"{label} ({band[0]}-{band[-1]})",
            transform=ax.get_xaxis_transform(), ha="center", va="bottom", color=TEXT_SECONDARY,
            fontsize=SIZES["legend"])


def _handle(key: str, label: str) -> Line2D:
    return Line2D([], [], color=COLORS[key], linewidth=SERIES_LINE_WIDTH, marker=MARKERS[key],
                  markersize=MARKER_SIZE, markeredgecolor=SURFACE, markeredgewidth=MARKER_RING, label=label)


def _figure_legend(fig: Figure, handles: list, max_columns: int = LEGEND_ONE_ROW) -> None:
    """The legend below the plot, so it never covers data: one row for up to max_columns entries,
    else min(LEGEND_COLUMNS, max_columns) columns."""
    ncols = len(handles) if len(handles) <= max_columns else min(LEGEND_COLUMNS, max_columns)
    fig.legend(handles=handles, loc="outside lower center", ncols=ncols, frameon=False, fontsize=SIZES["legend"],
               labelcolor=TEXT_PRIMARY)


def _layer_color(row: int, layers: list[int]):
    return LAYER_CMAP(row / max(1, len(layers) - 1))


def _layer_colorbar(fig: Figure, grid: np.ndarray, layers: list[int]) -> None:
    """One colour bar beside the whole 2-D axes grid; its aspect grows with the rows so it keeps its width."""
    mappable = ScalarMappable(norm=Normalize(layers[0], layers[-1]), cmap=LAYER_CMAP)
    bar = fig.colorbar(mappable, ax=grid, pad=0.01, aspect=COLORBAR_ASPECT * grid.shape[0])
    bar.set_label("layer", color=TEXT_SECONDARY, fontsize=SIZES["label"])
    bar.outline.set_edgecolor(AXIS_LINE)
    bar.ax.tick_params(colors=TEXT_MUTED, labelsize=SIZES["tick"])


def _style_axes(ax, title: str, xlabel: str) -> None:
    """Surface background, solid hairline grid, no top/right spines, muted ticks, text in text colours."""
    ax.set_facecolor(SURFACE)
    ax.set_title(title, color=TEXT_PRIMARY, fontsize=SIZES["label"] + 1)
    ax.set_xlabel(xlabel, color=TEXT_SECONDARY, fontsize=SIZES["label"])
    ax.grid(True, color=GRID, linewidth=0.5, linestyle="-")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS_LINE)
    ax.tick_params(colors=AXIS_LINE, labelcolor=TEXT_MUTED, labelsize=SIZES["tick"])


@dataclass(frozen=True)
class PaperLayout:
    """How paper_figure restyles a figure: its one title, where the legend goes, how big the text is."""
    title: str
    legend_loc: str                                     # matplotlib legend loc in the legend panel (or figure)
    legend_anchor: tuple[float, float] | None = None    # (x, y) axes fractions legend_loc pins to (panel legend)
    legend_panel: int | None = 0                        # visible panel holding the legend; None = figure legend
    text_scale: float = 1.0                             # every PAPER_SIZES entry times this


def paper_figure(fig: Figure, layout: PaperLayout) -> Figure:
    """Restyle a finished panel figure for print: `layout.title` as its one title (a lone panel loses its
    own), black axes, ticks and text at PAPER_SIZES x text_scale, and the legend moved inside the legend
    panel, or with legend_panel None kept as a figure legend at legend_loc (e.g. "outside lower center")."""
    sizes = {key: size * layout.text_scale for key, size in PAPER_SIZES.items()}
    panels = [ax for ax in fig.axes if ax.get_visible()]
    fig.suptitle(layout.title, color=PAPER_INK, fontsize=sizes["title"])
    if len(panels) == 1:
        panels[0].set_title("")
    for ax in panels:
        _paper_axes(ax, sizes)
    _place_legend(fig, panels, layout, sizes["legend"])
    return _finish(fig)


def _paper_axes(ax, sizes: dict[str, float]) -> None:
    """Black spines, ticks, labels and panel title at `sizes`; in-plot notes (the band label) black at the note size."""
    for side in ("left", "bottom"):
        ax.spines[side].set_color(PAPER_INK)
    ax.tick_params(colors=PAPER_INK, labelcolor=PAPER_INK, labelsize=sizes["tick"])
    for label in (ax.xaxis.label, ax.yaxis.label):
        label.set(color=PAPER_INK, fontsize=sizes["label"])
    ax.title.set(color=PAPER_INK, fontsize=sizes["label"])
    for text in ax.texts:
        text.set(color=PAPER_INK, fontsize=sizes["note"])


def _place_legend(fig: Figure, panels: list, layout: PaperLayout, fontsize: float) -> None:
    """Replace the figure legend with the same entries at the layout's place: inside panel legend_panel at
    loc / anchor (PAPER_LEGEND_STYLE), or with legend_panel None a figure legend at loc, PAPER_FIGURE_LEGEND_COLUMNS
    columns."""
    old = fig.legends[0]
    handles, labels = old.legend_handles, [text.get_text() for text in old.get_texts()]
    old.remove()
    if layout.legend_panel is None:
        fig.legend(handles, labels, loc=layout.legend_loc, ncols=PAPER_FIGURE_LEGEND_COLUMNS, frameon=False,
                   fontsize=fontsize, labelcolor=PAPER_INK)
        return
    panels[layout.legend_panel].legend(handles, labels, loc=layout.legend_loc, bbox_to_anchor=layout.legend_anchor,
                                       fontsize=fontsize, labelcolor=PAPER_INK, **PAPER_LEGEND_STYLE)


def _finish(fig: Figure) -> Figure:
    """Set the font on every text, including tick labels created later at draw time."""
    for ax in fig.axes:
        ax.tick_params(labelfontfamily=FONT_FAMILY)
    for text in fig.findobj(Text):
        text.set_fontfamily(FONT_FAMILY)
    return fig
