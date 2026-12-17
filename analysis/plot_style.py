"""The house style shared by every plotting module: surface and text colours, font, text sizes, series
line and marker sizes, and the helpers that apply them to a matplotlib.figure.Figure (no pyplot, no
global rcParams). Figure-specific constants stay in the module that draws the figure."""

from matplotlib.figure import Figure
from matplotlib.text import Text

SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
TEXT_MUTED = "#898781"
GRID = "#e1e0d9"
AXIS_LINE = "#c3c2b7"
FONT_FAMILY = ["Segoe UI", "DejaVu Sans"]
SIZES = {"title": 12, "label": 10, "tick": 9, "legend": 9}

SERIES_LINE_WIDTH = 1.5     # points (about 2 px)
REFERENCE_LINE_WIDTH = 0.8  # points (about 1 px)
MARKER_SIZE = 6.0           # points across (about 8 px)
MARKER_RING = 1.5           # points (about 2 px), in the surface colour

LEGEND_ONE_ROW = 4           # most legend entries kept on one row below a figure
LEGEND_COLUMNS = 3           # columns of a legend longer than LEGEND_ONE_ROW


def style_axes(ax, title: str, xlabel: str) -> None:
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


def figure_legend(fig: Figure, handles: list, max_columns: int = LEGEND_ONE_ROW) -> None:
    """The legend below the plot, so it never covers data: one row for up to max_columns entries,
    else min(LEGEND_COLUMNS, max_columns) columns."""
    ncols = len(handles) if len(handles) <= max_columns else min(LEGEND_COLUMNS, max_columns)
    fig.legend(handles=handles, loc="outside lower center", ncols=ncols, frameon=False, fontsize=SIZES["legend"],
               labelcolor=TEXT_PRIMARY)


def finish(fig: Figure) -> Figure:
    """Set the font on every text, including tick labels created later at draw time."""
    for ax in fig.axes:
        ax.tick_params(labelfontfamily=FONT_FAMILY)
    for text in fig.findobj(Text):
        text.set_fontfamily(FONT_FAMILY)
    return fig
