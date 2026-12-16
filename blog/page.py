"""Assemble the self-contained page: expand the placeholder tags in the content, then fill the shell
(blog/static/page.html) with the content, the inlined CSS and scripts (blog/static/ and the translation
box from viz/static/), KaTeX with its fonts, the pinned-table states and the viewer data. Reads files
only; no network, no model (imports nothing from viz's Python modules)."""

import html
import json
import re
from dataclasses import dataclass
from functools import partial
from importlib.resources import files
from pathlib import Path
from string import Template
from typing import Callable

from blog.assets import (KATEX_AUTO_RENDER, KATEX_CSS, KATEX_FILES, KATEX_JS, KATEX_LICENSE, data_uri,
                         html_comment, inline_css_urls, katex_font_files, script_json, script_text)
from blog.config import BlogConfig
from blog.figures import Figures, boxes_html, figure_box, load_figures
from blog.tables import (Tables, load_tables, pinned_cite, pinned_table_html, states_json, static_cite,
                         static_table_html)

FETCH_COMMAND = "python -m blog.run_fetch_katex"
EXPORT_COMMAND = "python -m blog.run_export_viewer"
# (package, file under its static/), inlined in this order; gloss_box.js / gloss.css are the viewer's
# translation box, shared with the Gradio viewer (viz/static/), so there is one copy of it.
PAGE_STYLES = (("blog", "blog.css"), ("viz", "gloss.css"), ("blog", "viewer.css"))
PAGE_SCRIPTS = (("blog", "math.js"), ("blog", "boxes.js"), ("blog", "pinned_table.js"), ("viz", "gloss_box.js"),
                ("blog", "viewer.js"))   # after KaTeX; math.js (window.renderMath) before its callers
VIEWER_DATA_ID = "jb-viewer-data"   # id of the JSON <script> that blog/static/viewer.js reads
VIEWER_LABEL = ("Top J-lens token at each position (column) and layer (row), read through the base lens, "
                "for precomputed runs.")
DICTIONARY_CREDIT = "Translations: CC-CEDICT · CC BY-SA 4.0."
# Third-party notice at the top of the built page, followed by KaTeX's license text, so the one file can be
# sent on its own (blog/NOTICE says the same for the repository).
PAGE_NOTICE = ("This page embeds KaTeX (https://katex.org), copyright Khan Academy and other contributors, "
               "under the MIT License below,\nand excerpts of CC-CEDICT "
               "(https://www.mdbg.net/chinese/dictionary?page=cc-cedict), licensed under CC BY-SA 4.0 "
               "(https://creativecommons.org/licenses/by-sa/4.0/).")

Renderer = Callable[[dict[str, str]], str]   # placeholder attributes -> HTML

_TAG = re.compile(r'<(jb-[a-z-]+)((?:\s+[a-z-]+="[^"]*")*)\s*>(?:</\1>)?')
_ATTR = re.compile(r'([a-z-]+)="([^"]*)"')
_XML_DECLARATION = re.compile(r"^\s*<\?xml[^>]*\?>\s*")


@dataclass(frozen=True)
class PageContext:
    tables: Tables
    assets_dir: Path
    figures: Figures    # boxes over figures, from figures.yaml
    viewer_data: Path   # viewer JSON written by blog.run_export_viewer


# ---------- placeholder renderers ----------

def render_pinned_table(ctx: PageContext, attrs: dict[str, str]) -> str:
    """`<jb-pinned-table>`: the pinned results table (no attributes)."""
    _require_attrs(attrs, set(), "jb-pinned-table")
    return pinned_table_html(ctx.tables)


def render_table(ctx: PageContext, attrs: dict[str, str]) -> str:
    """`<jb-table name="...">`: a static table from tables.yaml. ValueError for an unknown name."""
    _require_attrs(attrs, {"name"}, "jb-table")
    name = attrs["name"]
    if name not in ctx.tables.static:
        raise ValueError(f"<jb-table name={name!r}>: no such static table; known: {sorted(ctx.tables.static)}")
    return static_table_html(ctx.tables.static[name])


def render_figure(ctx: PageContext, attrs: dict[str, str]) -> str:
    """`<jb-figure src="file" alt="...">`: a PNG as a data-URI <img>, an SVG as inline markup. A figure with
    boxes in figures.yaml is wrapped in a `.jb-figure-frame` holding its outline boxes."""
    _require_attrs(attrs, {"src", "alt"}, "jb-figure")
    path = ctx.assets_dir / attrs["src"]
    if not path.is_file():
        raise FileNotFoundError(f"<jb-figure src={attrs['src']!r}>: no file {path}")
    inline = FIGURE_INLINERS.get(path.suffix.lower())
    if inline is None:
        raise ValueError(f"<jb-figure>: cannot inline {path.name}; known: {sorted(FIGURE_INLINERS)}")
    body = inline(path, attrs["alt"])
    boxes = ctx.figures.get(attrs["src"])
    if boxes:
        body = f'<div class="jb-figure-frame">{body}{boxes_html(boxes)}</div>'
    return f'<figure class="jb-figure">{body}</figure>'


def _png_figure(path: Path, alt: str) -> str:
    return f'<img src="{data_uri(path)}" alt="{html.escape(alt)}">'


def _svg_figure(path: Path, alt: str) -> str:
    svg = _XML_DECLARATION.sub("", path.read_text(encoding="utf-8"))
    if not svg.startswith("<svg"):
        raise ValueError(f"{path.name} must start with <svg (after an optional XML declaration)")
    return f'<svg role="img" aria-label="{html.escape(alt)}"{svg[len("<svg"):]}'


FIGURE_INLINERS = {".png": _png_figure, ".svg": _svg_figure}


def render_viewer(ctx: PageContext, attrs: dict[str, str]) -> str:
    """`<jb-viewer>`: the lite viewer's container, its label and its data as a JSON <script> (`<` escaped).
    FileNotFoundError naming the export command if the data file is missing."""
    _require_attrs(attrs, set(), "jb-viewer")
    if not ctx.viewer_data.is_file():
        raise FileNotFoundError(f"<jb-viewer>: no viewer data {ctx.viewer_data}; run: {EXPORT_COMMAND}")
    data = json.loads(ctx.viewer_data.read_text(encoding="utf-8"))
    credit = f" {DICTIONARY_CREDIT}" if data["glosses"] else ""
    return (f'<figure class="jb-viewer" id="viewer"><figcaption class="jb-viewer-label">{html.escape(VIEWER_LABEL)}'
            f'{html.escape(credit)}</figcaption><div class="jb-viewer-app"></div>'
            f'<script type="application/json" id="{VIEWER_DATA_ID}">{script_json(data)}</script></figure>')


def render_cite(ctx: PageContext, attrs: dict[str, str]) -> str:
    """`<jb-cite state= row= col= [series=]>` (a pinned-table value) or `<jb-cite table= row= col=>` (a static
    table's body cell, 0-based indices): the value from tables.yaml in a `.jb-cite` span with the colour
    of the box around it. Pinned-table citations carry `data-state` (coloured only while that state is
    shown); static ones are always coloured. ValueError for unknown keys or a value no box covers."""
    if "table" in attrs:
        return _static_cite_html(ctx, attrs)
    return _pinned_cite_html(ctx, attrs)


def _pinned_cite_html(ctx: PageContext, attrs: dict[str, str]) -> str:
    _require_attrs(attrs, {"state", "row", "col"} | ({"series"} & set(attrs)), "jb-cite")
    value, color = pinned_cite(ctx.tables, attrs["state"], attrs["row"], attrs["col"], attrs.get("series"))
    return (f'<span class="jb-cite" data-state="{html.escape(attrs["state"])}" data-color="{color}">'
            f'{html.escape(value)}</span>')


def _static_cite_html(ctx: PageContext, attrs: dict[str, str]) -> str:
    _require_attrs(attrs, {"table", "row", "col"}, "jb-cite")
    name = attrs["table"]
    if name not in ctx.tables.static:
        raise ValueError(f"<jb-cite table={name!r}>: no such static table; known: {sorted(ctx.tables.static)}")
    value, color = static_cite(ctx.tables.static[name], int(attrs["row"]), int(attrs["col"]))
    return f'<span class="jb-cite" data-color="{color}">{html.escape(value)}</span>'


def render_mark(ctx: PageContext, attrs: dict[str, str]) -> str:
    """A phrase in the colour of the box it points at: `<jb-mark figure="file" box="id" text="...">` (a figure
    box from figures.yaml, always coloured) or `<jb-mark state= row= col= [series=] text="...">` (a pinned-table
    box, as `<jb-cite>` finds it; carries `data-state`, coloured only while that state is shown). `text` is
    escaped; its math is rendered later. ValueError for an unknown figure, box, state, cell or no covering box."""
    if "state" in attrs:
        return _pinned_mark_html(ctx, attrs)
    return _figure_mark_html(ctx, attrs)


def _figure_mark_html(ctx: PageContext, attrs: dict[str, str]) -> str:
    _require_attrs(attrs, {"figure", "box", "text"}, "jb-mark")
    color = figure_box(ctx.figures, attrs["figure"], attrs["box"]).color
    return f'<span class="jb-mark" data-color="{color}">{html.escape(attrs["text"])}</span>'


def _pinned_mark_html(ctx: PageContext, attrs: dict[str, str]) -> str:
    _require_attrs(attrs, {"state", "row", "col", "text"} | ({"series"} & set(attrs)), "jb-mark")
    _, color = pinned_cite(ctx.tables, attrs["state"], attrs["row"], attrs["col"], attrs.get("series"))
    return (f'<span class="jb-mark" data-state="{html.escape(attrs["state"])}" data-color="{color}">'
            f'{html.escape(attrs["text"])}</span>')


def _require_attrs(attrs: dict[str, str], expected: set[str], tag: str) -> None:
    if set(attrs) != expected:
        raise ValueError(f"<{tag}> takes attributes {sorted(expected)}, got {sorted(attrs)}")


RENDERERS = {   # tag -> renderer taking (PageContext, attributes); a new widget is one entry here
    "jb-pinned-table": render_pinned_table,
    "jb-table": render_table,
    "jb-figure": render_figure,
    "jb-viewer": render_viewer,
    "jb-cite": render_cite,
    "jb-mark": render_mark,
}


def page_renderers(ctx: PageContext) -> dict[str, Renderer]:
    """RENDERERS bound to `ctx`, ready for `expand`."""
    return {tag: partial(render, ctx) for tag, render in RENDERERS.items()}


# ---------- assembly ----------

def expand(content: str, renderers: dict[str, Renderer]) -> str:
    """`content` with every `<jb-...>` tag (optionally closed right after) replaced by its renderer's
    HTML. ValueError for a tag with no renderer, or a `<jb-` left that is not a well-formed tag."""
    def replace(match: re.Match) -> str:
        tag = match.group(1)
        if tag not in renderers:
            raise ValueError(f"unknown placeholder <{tag}>; known: {sorted(renderers)}")
        attrs = {k: html.unescape(v) for k, v in _ATTR.findall(match.group(2))}
        return renderers[tag](attrs)

    out = _TAG.sub(replace, content)
    if "<jb-" in out:
        start = out.index("<jb-")
        raise ValueError(f"malformed placeholder near {out[start:start + 60]!r}")
    return out


def build_page(cfg: BlogConfig) -> str:
    """The whole page as one HTML string, with no reference to any other file."""
    tables = load_tables(cfg.tables_file)
    ctx = PageContext(tables=tables, assets_dir=cfg.assets_dir, figures=load_figures(cfg.figures_file),
                      viewer_data=cfg.viewer.data_file)
    content = expand(cfg.content_file.read_text(encoding="utf-8"), page_renderers(ctx))
    katex_css, katex_js, auto_render = katex_assets(cfg.katex_dir)
    return Template(_static("blog", "page.html")).substitute(
        notice=page_notice(cfg.katex_dir),
        title=html.escape(cfg.title),
        katex_css=katex_css,
        blog_css="\n".join(_static(package, name) for package, name in PAGE_STYLES),
        content=content,
        states=states_json(tables),
        katex_js=script_text(katex_js),
        auto_render_js=script_text(auto_render),
        page_js="".join(f"<script>{script_text(_static(package, name))}</script>"
                        for package, name in PAGE_SCRIPTS),
    )


def katex_assets(katex_dir: Path) -> tuple[str, str, str]:
    """(CSS with fonts as data URIs, katex.min.js, auto-render.min.js) from the vendored folder.
    FileNotFoundError naming the fetch command if any file, font included, is missing."""
    missing = [name for name in KATEX_FILES + (KATEX_LICENSE,) if not (katex_dir / name).is_file()]
    css = "" if missing else (katex_dir / KATEX_CSS).read_text(encoding="utf-8")
    missing += [name for name in katex_font_files(css) if not (katex_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"KaTeX files missing in {katex_dir}: {missing[:5]}; run: {FETCH_COMMAND}")
    js, auto_render = ((katex_dir / name).read_text(encoding="utf-8") for name in (KATEX_JS, KATEX_AUTO_RENDER))
    return inline_css_urls(css, katex_dir), js, auto_render


def page_notice(katex_dir: Path) -> str:
    """PAGE_NOTICE and the vendored KaTeX LICENSE as one HTML comment (raises if the license is missing)."""
    license_text = (katex_dir / KATEX_LICENSE).read_text(encoding="utf-8").strip()
    return html_comment(f"{PAGE_NOTICE}\n\n{license_text}")


def _static(package: str, name: str) -> str:
    """A file under `package`/static/ (blog or viz; viz/__init__.py imports nothing, so no torch)."""
    return (files(package) / "static" / name).read_text(encoding="utf-8")
