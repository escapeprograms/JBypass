"""Coloured outline boxes over figures, and the colour of a phrase that refers to one of them.

figures.yaml names, per asset file, its boxes: `<box id>: {color, rect: [left, top, right, bottom]}` with the
rect in fractions of the image (0 = left / top edge, 1 = right / bottom edge), so the boxes scale with the
image and need no script. A phrase in the text that points at a box is a `<jb-mark>` placeholder (page.py),
which takes the box's colour from here, so the text cannot disagree with the figure."""

import html
from dataclasses import dataclass
from pathlib import Path

import yaml

from blog.tables import COLORS

BOX_KEYS = {"color", "rect"}


@dataclass(frozen=True)
class FigureBox:
    color: str                                # one of tables.COLORS
    rect: tuple[float, float, float, float]   # left, top, right, bottom as fractions of the image


Figures = dict[str, dict[str, FigureBox]]     # asset file -> box id -> box


def load_figures(path: str | Path) -> Figures:
    """Read figures.yaml. ValueError naming the bad entry for an unknown colour, a key other than
    `color` / `rect`, or a rect that is not four numbers with 0 <= left < right <= 1, 0 <= top < bottom <= 1."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return {src: {box_id: _box(spec, f"{src}: {box_id}") for box_id, spec in boxes.items()}
            for src, boxes in data.items()}


def _box(spec: dict, where: str) -> FigureBox:
    if set(spec) != BOX_KEYS:
        raise ValueError(f"{where}: keys must be {sorted(BOX_KEYS)}, got {sorted(spec)}")
    if spec["color"] not in COLORS:
        raise ValueError(f"{where}: unknown colour {spec['color']!r}; known: {list(COLORS)}")
    rect = spec["rect"]
    if (len(rect) != 4 or not all(isinstance(v, (int, float)) for v in rect)
            or not (0 <= rect[0] < rect[2] <= 1 and 0 <= rect[1] < rect[3] <= 1)):
        raise ValueError(f"{where}: rect must be [left, top, right, bottom] fractions in [0, 1], got {rect}")
    return FigureBox(color=spec["color"], rect=tuple(float(v) for v in rect))


def figure_box(figures: Figures, src: str, box_id: str) -> FigureBox:
    """The box `box_id` of figure `src`. ValueError for an unknown figure or box."""
    if src not in figures:
        raise ValueError(f"no boxes for figure {src!r}; known: {sorted(figures)}")
    if box_id not in figures[src]:
        raise ValueError(f"figure {src!r} has no box {box_id!r}; known: {sorted(figures[src])}")
    return figures[src][box_id]


def boxes_html(boxes: dict[str, FigureBox]) -> str:
    """One absolutely positioned `.jb-box` div per box, placed in percent of its `.jb-figure-frame`."""
    return "".join(_box_html(box_id, box) for box_id, box in boxes.items())


def _box_html(box_id: str, box: FigureBox) -> str:
    left, top, right, bottom = (100 * v for v in box.rect)
    style = f"left:{left:g}%;top:{top:g}%;width:{right - left:g}%;height:{bottom - top:g}%"
    return f'<div class="jb-box jb-box-{box.color}" data-box="{html.escape(box_id)}" style="{style}"></div>'
