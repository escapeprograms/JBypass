"""blog build half (no model, no network): config, table loading and rendering, asset inlining, placeholder
expansion and the full page build on the real content."""

import base64
import copy
import html
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from blog.assets import data_uri, html_comment, inline_css_urls, katex_font_files, script_json, script_text
from blog.config import DEFAULT_BLOG_CONFIG, load_blog_config
from blog.figures import FigureBox, boxes_html, figure_box, load_figures
from blog.page import (EXPORT_COMMAND, RENDERERS, VIEWER_DATA_ID, PageContext, build_page, expand, katex_assets,
                       page_renderers)
from blog.tables import (COLORS, MISSING, SERIES_COLORS, load_tables, pinned_cite, pinned_table_html, plain_text,
                         states_json, static_cite, static_table_html)

CFG = load_blog_config(DEFAULT_BLOG_CONFIG)
REAL_TABLES = yaml.safe_load(CFG.tables_file.read_text(encoding="utf-8"))
PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==")


def _write_tables(tmp_path: Path, data: dict) -> Path:
    path = tmp_path / "tables.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


def _tables_with(tmp_path: Path, edit) -> Path:
    data = copy.deepcopy(REAL_TABLES)
    edit(data)
    return _write_tables(tmp_path, data)


def _state(data: dict, state_id: str) -> dict:
    return next(s for s in data["states"] if s["id"] == state_id)


# ---------- config ----------

def test_load_blog_config_real_file():
    assert CFG.title.startswith("J-Bypassing")
    assert CFG.content_file.is_file() and CFG.tables_file.is_file() and CFG.assets_dir.is_dir()
    assert CFG.katex_version.startswith("0.16.")
    assert [m.key for m in CFG.viewer.models] == ["M", "mctrl", "exp1", "exp2"]
    assert CFG.viewer.models[0].adapter is None and CFG.viewer.models[3].adapter.name == "mclamp"
    assert [c.key for c in CFG.viewer.conditions] == ["none", "bridge", "wrong_bridge", "bridge_clamp"]
    assert CFG.viewer.examples[0].name == "country-Japan-capital-mount-fuji"
    assert CFG.viewer.top_n == 10


def test_load_blog_config_unknown_key_raises(tmp_path):
    data = yaml.safe_load(DEFAULT_BLOG_CONFIG.read_text(encoding="utf-8"))
    data["viewer"]["models"][0]["colour"] = "red"
    path = tmp_path / "blog.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ValueError, match="colour"):
        load_blog_config(path)


# ---------- tables: loading ----------

def test_load_tables_real_file():
    tables = load_tables(CFG.tables_file)
    assert len(tables.columns) == 10
    assert [c.group for c in tables.columns[-3:]] == ["Top-k"] * 3
    assert [m.key for m in tables.models] == ["M", "mctrl", "exp1", "exp2"]
    assert list(tables.series) == ["unseen", "paraphrase", "ood", "refit"]
    assert tables.series["unseen"].rows["M"][0] == "1.00"
    assert "exp1" not in tables.series["refit"].rows
    assert [s.id for s in tables.states] == ["baseline", "exp1", "exp2", "generalization", "refit", "ctrl_gap",
                                                 "plain"]
    assert tables.state("refit").legend == ("base lens", "refit lens")
    assert tables.state("baseline").rows == ("M", "mctrl")
    assert tables.state("exp1").rows == ("M", "mctrl", "exp1")
    assert {k: s.color for k, s in tables.series.items()} == {
        "unseen": "ink", "paraphrase": "teal", "ood": "olive", "refit": "teal"}
    assert set(tables.static) == {"conditions", "shared_direction", "selective"}


@pytest.mark.parametrize("edit, bad", [
    (lambda d: _state(d, "exp1")["rows"].append("exp9"), "exp9"),
    (lambda d: _state(d, "exp1")["boxes"][0]["cols"].append("bridgee"), "bridgee"),
    (lambda d: _state(d, "generalization")["series"].append("ood2"), "ood2"),
    (lambda d: _state(d, "exp1")["boxes"][0].update(color="teal"), "teal"),
    (lambda d: _state(d, "exp1")["boxes"][0].update(rows=["exp2"]), "exp2"),
    (lambda d: _state(d, "exp1")["boxes"][0].update(series=["refit"]), "refit"),
    (lambda d: d["series"]["refit"]["rows"].update(exp7=["0.1"] * 10), "exp7"),
    (lambda d: d["static"]["shared_direction"]["boxes"][0].update(color="pink"), "pink"),
    (lambda d: d["series"]["ood"].update(color="red"), "red"),        # a box colour is not a series colour
    (lambda d: d["series"]["ood"].pop("color"), "color"),
])
def test_load_tables_unknown_name_raises(tmp_path, edit, bad):
    with pytest.raises(ValueError, match=bad):
        load_tables(_tables_with(tmp_path, edit))


def test_load_tables_rejects_unquoted_numbers(tmp_path):
    def edit(d):
        d["series"]["unseen"]["rows"]["M"][0] = 1.0
    with pytest.raises(ValueError, match="quoted strings"):
        load_tables(_tables_with(tmp_path, edit))


def test_load_tables_rejects_static_box_out_of_range(tmp_path):
    def edit(d):
        d["static"]["selective"]["boxes"][0]["rows"] = [0, 0]   # the italic section row
    with pytest.raises(ValueError, match="section label row"):
        load_tables(_tables_with(tmp_path, edit))


# ---------- tables: HTML ----------

def test_pinned_table_has_a_span_per_series_per_cell():
    tables = load_tables(CFG.tables_file)
    out = pinned_table_html(tables)
    n_cells = len(tables.models) * len(tables.columns)
    for key, series in tables.series.items():
        assert out.count(f'class="jb-val jb-series-{series.color}" data-series="{key}"') == n_cells
    assert out.count("<td data-col=") == n_cells
    assert re.search(r'data-row="exp1".*?data-series="refit"( hidden)?>' + MISSING, out)
    assert 'colspan="3">Top-k</th>' in out


def test_pinned_table_renders_no_script_state():
    tables = load_tables(CFG.tables_file)
    out = pinned_table_html(tables)
    assert html.escape(tables.state("plain").caption, quote=False) in out
    assert '<tr data-row="M" hidden>' not in out                         # all four rows shown
    assert 'data-series="unseen">1.00</span>' in out                      # unseen shown
    assert 'data-series="paraphrase" hidden>1.00</span>' in out           # others hidden
    assert '<span class="jb-legend" hidden></span>' in out              # one series: no key
    assert 'data-series-count="1"' in out
    assert 'class="jb-val jb-series-teal" data-series="paraphrase" hidden>' in out


def test_pinned_table_fixed_layout_and_key_on_caption_line():
    tables = load_tables(CFG.tables_file)
    out = pinned_table_html(tables)
    assert 'style="--jb-value-cols: 10"' in out
    assert out.count('<col class="jb-col-value">') == 10 and out.count('<col class="jb-col-model">') == 1
    head = re.search(r'<div class="jb-pinned-head">(.*?)</div>', out).group(1)
    assert head.index("jb-pinned-caption") < head.index("jb-legend") < head.index("jb-pinned-toggle")
    caption = html.escape(plain_text(tables.state("plain").caption))
    assert f'title="{caption}"' in out and "\\" not in caption       # the tooltip holds no LaTeX


def test_plain_text_flattens_inline_math():
    assert plain_text(r"\(M_{\text{clamp}}\) next to \(M\) and \(M_{\text{ctrl}}\).") == (
        "Mclamp next to M and Mctrl.")
    assert plain_text(r"with \(N\) extra tokens") == "with N extra tokens"
    assert plain_text("no math") == "no math"
    with pytest.raises(ValueError, match="cannot flatten"):
        plain_text(r"capped at \(\mu + 0.5\sigma\)")


def test_model_labels_are_typeset_and_shared_with_the_viewer():
    """Pinned-table rows, the viewer config and the exported viewer data name each model the same way."""
    tables = load_tables(CFG.tables_file)
    rows = {m.key: m.label for m in tables.models}
    assert rows == {"M": r"\(M\) (baseline)", "mctrl": r"\(M_{\text{ctrl}}\) (no ablation)",
                    "exp1": r"\(M_{\text{ablate}}\) (exp1)", "exp2": r"\(M_{\text{clamp}}\) (exp2)"}
    assert {m.key: m.label for m in CFG.viewer.models} == rows
    data = json.loads(CFG.viewer.data_file.read_text(encoding="utf-8"))
    assert {m["key"]: m["label"] for m in data["models"]} == rows


def test_states_json_fills_box_series_and_escapes():
    tables = load_tables(CFG.tables_file)
    text = states_json(tables)
    assert "<" not in text
    states = {s["id"]: s for s in json.loads(text)["states"]}
    assert states["refit"]["boxes"][0]["series"] == ["unseen", "refit"]
    assert states["generalization"]["legend"] == [
        {"label": "unseen", "color": "ink"}, {"label": "paraphrase", "color": "teal"},
        {"label": "new domain", "color": "olive"}]
    assert states["refit"]["legend"] == [{"label": "base lens", "color": "ink"},
                                         {"label": "refit lens", "color": "teal"}]
    assert states["baseline"]["legend"] == []
    assert all(s["caption_plain"] == plain_text(s["caption"]) for s in states.values())
    assert states["exp1"]["caption_plain"].startswith("Mablate (trained")
    assert states["baseline"]["rows"] == ["M", "mctrl"] and states["exp1"]["rows"] == ["M", "mctrl", "exp1"]
    assert {i["color"] for s in states.values() for i in s["legend"]} <= set(SERIES_COLORS)
    assert {b["color"] for s in states.values() for b in s["boxes"]} <= set(COLORS)


def test_static_table_html():
    tables = load_tables(CFG.tables_file)
    out = static_table_html(tables.static["selective"])
    assert out.startswith('<figure class="jb-static" id="table-selective">')
    assert 'colspan="6">Extra tokens removed (\\(N\\))</th>' in out
    assert '<tr class="jb-section-row"><td colspan="7">Prompt</td></tr>' in out
    boxes = json.loads(html.unescape(re.search(r'data-boxes="([^"]*)"', out).group(1)))
    assert boxes == [{"color": "red", "rows": [3, 3], "cols": [1, 6]}]
    assert static_table_html(tables.static["conditions"]).count("<tr>") == 7   # header + 6 rows


# ---------- assets ----------

def test_inline_css_urls(tmp_path):
    (tmp_path / "fonts").mkdir()
    (tmp_path / "fonts" / "A.woff2").write_bytes(b"woff2-bytes")
    css = ('@font-face{font-family:A;src:url(fonts/A.woff2) format("woff2"),url(fonts/A.woff) format("woff"),'
           'url(fonts/A.ttf) format("truetype")}.x{color:red}')
    out = inline_css_urls(css, tmp_path)
    assert "url(fonts/" not in out and ".ttf" not in out and ".woff)" not in out
    assert f"url(data:font/woff2;base64,{base64.b64encode(b'woff2-bytes').decode()})" in out
    assert katex_font_files(css) == ["fonts/A.woff2"]


def test_inline_css_urls_raises_on_other_urls(tmp_path):
    with pytest.raises(ValueError, match="still references"):
        inline_css_urls(".x{background:url(img/bg.png)}", tmp_path)


def test_script_guards():
    assert "</script" not in script_text('var s = "</script>"; var t = "</SCRIPT >";').lower()
    assert script_text('var s = "</script>";') == 'var s = "<\\/script>";'
    assert "<" not in script_json({"a": "</script><b>"})
    assert json.loads(script_json({"a": "</script>"})) == {"a": "</script>"}


def test_html_comment_guards():
    assert html_comment("a\nb") == "<!--\na\nb\n-->"
    for bad in ("a -- b", "a-"):
        with pytest.raises(ValueError, match="comment"):
            html_comment(bad)


def test_data_uri(tmp_path):
    path = tmp_path / "x.png"
    path.write_bytes(PNG_BYTES)
    assert data_uri(path).startswith("data:image/png;base64,")
    with pytest.raises(ValueError, match="no MIME type"):
        data_uri(tmp_path / "x.gif")


# ---------- placeholder expansion ----------

VIEWER_DATA = {"meta": {"band": [11, 26]}, "glosses": {"7": {"text": "好", "segments": []}},
               "runs": [{"prompt": "a </script><b> & c"}]}


def _ctx(tmp_path: Path, viewer_data: dict | None = VIEWER_DATA) -> PageContext:
    (tmp_path / "dot.png").write_bytes(PNG_BYTES)
    (tmp_path / "pic.svg").write_text('<?xml version="1.0"?>\n<svg xmlns="http://www.w3.org/2000/svg"></svg>',
                                      encoding="utf-8")
    data_file = tmp_path / "data" / "viewer.json"
    if viewer_data is not None:
        data_file.parent.mkdir(exist_ok=True)
        data_file.write_text(json.dumps(viewer_data, ensure_ascii=False), encoding="utf-8")
    figures = {"dot.png": {"top": FigureBox(color="blue", rect=(0.0, 0.0, 1.0, 0.5))}}
    return PageContext(tables=load_tables(CFG.tables_file), assets_dir=tmp_path, figures=figures,
                       viewer_data=data_file)


def test_expand_each_tag(tmp_path):
    renderers = page_renderers(_ctx(tmp_path))
    assert set(renderers) == set(RENDERERS) == {"jb-pinned-table", "jb-table", "jb-figure", "jb-viewer", "jb-cite",
                                                    "jb-mark"}
    assert expand("<jb-pinned-table></jb-pinned-table>", renderers).startswith('<figure class="jb-pinned"')
    assert 'id="table-shared_direction"' in expand('<jb-table name="shared_direction"></jb-table>', renderers)
    png = expand('<p>a</p><jb-figure src="dot.png" alt="A &amp; B"></jb-figure>', renderers)
    assert '<img src="data:image/png;base64,' in png and 'alt="A &amp; B"' in png
    svg = expand('<jb-figure src="pic.svg" alt="pic">', renderers)
    assert '<svg role="img" aria-label="pic" xmlns=' in svg and "<?xml" not in svg
    assert "jb-figure-frame" in png and "jb-figure-frame" not in svg      # only figures with boxes get a frame


# ---------- figure boxes and marks ----------

def test_figure_boxes_in_percent_of_the_frame(tmp_path):
    out = expand('<jb-figure src="dot.png" alt="x">', page_renderers(_ctx(tmp_path)))
    assert out.startswith('<figure class="jb-figure"><div class="jb-figure-frame"><img ')
    assert ('<div class="jb-box jb-box-blue" data-box="top" style="left:0%;top:0%;width:100%;height:50%"></div>'
            '</div></figure>') in out
    assert boxes_html({"a": FigureBox("red", (0.002, 0.1, 0.999, 0.3))}).count("width:99.7%;height:20%") == 1


def test_mark_takes_its_box_colour(tmp_path):
    out = expand('<jb-mark figure="dot.png" box="top" text="a &lt; \\(M\\)"></jb-mark>', page_renderers(_ctx(tmp_path)))
    assert out == '<span class="jb-mark" data-color="blue">a &lt; \\(M\\)</span>'


def test_mark_on_a_pinned_box_carries_its_state(tmp_path):
    out = expand('<jb-mark state="ctrl_gap" row="M" col="bridge" text="x">', page_renderers(_ctx(tmp_path)))
    assert out == '<span class="jb-mark" data-state="ctrl_gap" data-color="red">x</span>'


@pytest.mark.parametrize("tag, match", [
    ('<jb-mark state="ctrl_gap" row="M" col="none" text="x">', "no box covers"),
    ('<jb-mark state="ctrl_gap" row="M" col="bridge" series="refit" text="x">', "no box covers"),
    ('<jb-mark state="ctrl_gap" row="M" col="bridge">', "jb-mark"),
    ('<jb-mark figure="nope.png" box="top" text="x">', "nope.png"),
    ('<jb-mark figure="dot.png" box="bottom" text="x">', "bottom"),
    ('<jb-mark figure="dot.png" box="top">', "jb-mark"),
])
def test_mark_raises(tmp_path, tag, match):
    with pytest.raises(ValueError, match=match):
        expand(tag, page_renderers(_ctx(tmp_path)))


def test_load_figures_real_file():
    figures = load_figures(CFG.figures_file)
    assert {box.color for boxes in figures.values() for box in boxes.values()} <= set(COLORS)
    assert all((CFG.assets_dir / src).is_file() for src in figures)
    assert figure_box(figures, "group_cosines.png", "finetune").color == "blue"


@pytest.mark.parametrize("spec, match", [
    ({"color": "pink", "rect": [0, 0, 1, 1]}, "unknown colour"),
    ({"color": "red", "rect": [0, 0, 1]}, "rect"),
    ({"color": "red", "rect": [0.5, 0, 0.4, 1]}, "rect"),
    ({"color": "red", "rect": [0, 0, 1, 1.2]}, "rect"),
    ({"color": "red", "rect": [0, 0, 1, 1], "label": "x"}, "keys"),
])
def test_load_figures_rejects_bad_boxes(tmp_path, spec, match):
    path = tmp_path / "figures.yaml"
    path.write_text(yaml.safe_dump({"a.png": {"b": spec}}), encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        load_figures(path)


def test_post_marks_match_their_boxes():
    """Every <jb-mark> in the real post resolves: two to figure boxes, one to a pinned-table box."""
    page = build_page(CFG)
    marks = re.findall(r'<span class="jb-mark"( data-state="[a-z_]+")? data-color="([a-z]+)">', page)
    assert marks == [("", "blue"), (' data-state="ctrl_gap"', "red"), ("", "purple")]
    assert page.count('class="jb-figure-frame"') == 2


def test_viewer_renders_container_and_escaped_data(tmp_path):
    out = expand("<jb-viewer></jb-viewer>", page_renderers(_ctx(tmp_path)))
    assert out.startswith('<figure class="jb-viewer" id="viewer">') and '<div class="jb-viewer-app"></div>' in out
    assert "CC-CEDICT · CC BY-SA 4.0" in out                    # glosses present: credit shown
    data = re.search(rf'<script type="application/json" id="{VIEWER_DATA_ID}">(.*?)</script>', out, re.S).group(1)
    assert "<" not in data and json.loads(data) == VIEWER_DATA
    no_gloss = expand("<jb-viewer>", page_renderers(_ctx(tmp_path, {**VIEWER_DATA, "glosses": {}})))
    assert "CC-CEDICT" not in no_gloss


def test_viewer_missing_data_names_export_command(tmp_path):
    with pytest.raises(FileNotFoundError, match=re.escape(EXPORT_COMMAND)):
        expand("<jb-viewer></jb-viewer>", page_renderers(_ctx(tmp_path, viewer_data=None)))
    with pytest.raises(ValueError, match="jb-viewer"):
        expand('<jb-viewer name="x"></jb-viewer>', page_renderers(_ctx(tmp_path)))


def test_cite_pinned_value_and_colour_from_the_data(tmp_path):
    renderers = page_renderers(_ctx(tmp_path))
    out = expand('<jb-cite state="exp2" row="exp2" col="wrong_bridge"></jb-cite>', renderers)
    assert out == '<span class="jb-cite" data-state="exp2" data-color="red">0.90</span>'
    ood = expand('<jb-cite state="generalization" row="mctrl" col="bridge" series="ood">', renderers)
    assert ood == '<span class="jb-cite" data-state="generalization" data-color="orange">0.20</span>'
    tables = load_tables(CFG.tables_file)
    assert pinned_cite(tables, "refit", "exp2", "topk_heavy") == ("0.34", "blue")            # default: first series
    assert pinned_cite(tables, "refit", "exp2", "topk_heavy", "refit") == ("0.08", "blue")


def test_cite_static_value_and_colour_from_the_data(tmp_path):
    out = expand('<jb-cite table="shared_direction" row="2" col="3"></jb-cite>', page_renderers(_ctx(tmp_path)))
    assert out == '<span class="jb-cite" data-color="red">0.45</span>'
    assert static_cite(load_tables(CFG.tables_file).static["selective"], 3, 6) == ("0.24", "red")


@pytest.mark.parametrize("tag, match", [
    ('<jb-cite state="exp2" row="exp2" col="none">', "no box covers"),                   # unboxed cell
    ('<jb-cite state="generalization" row="exp2" col="bridge">', "no box covers"),       # unboxed series
    ('<jb-cite table="shared_direction" row="0" col="1">', "no box covers"),
    ('<jb-cite state="exp9" row="exp2" col="bridge">', "exp9"),
    ('<jb-cite state="exp2" row="exp7" col="bridge">', "exp7"),
    ('<jb-cite state="exp2" row="exp2" col="bridgee">', "bridgee"),
    ('<jb-cite state="exp2" row="exp2" col="bridge" series="ood2">', "ood2"),
    ('<jb-cite state="refit" row="exp1" col="bridge" series="refit">', "no value in series refit"),
    ('<jb-cite table="nope" row="0" col="0">', "nope"),
    ('<jb-cite table="selective" row="0" col="1">', "not a value cell"),                 # section label row
    ('<jb-cite table="selective" row="9" col="1">', "not a value cell"),
    ('<jb-cite table="selective" row="3" col="6" series="ood">', "jb-cite"),
])
def test_cite_raises(tmp_path, tag, match):
    with pytest.raises(ValueError, match=match):
        expand(tag, page_renderers(_ctx(tmp_path)))


def test_post_cites_match_their_boxes():
    """Every citation in the real post resolves (value and box from tables.yaml); pinned ones carry their state."""
    page = build_page(CFG)
    cites = re.findall(r'<span class="jb-cite"( data-state="[a-z0-9]+")? data-color="([a-z]+)">([0-9.]+)</span>', page)
    assert len(cites) == 18
    assert sum(1 for state, _, _ in cites if state) == 14
    assert {color for _, color, _ in cites} <= set(COLORS)


def test_expand_unknown_tag_raises(tmp_path):
    with pytest.raises(ValueError, match="jb-chart"):
        expand("<jb-chart></jb-chart>", page_renderers(_ctx(tmp_path)))


def test_expand_unknown_name_or_file_raises(tmp_path):
    renderers = page_renderers(_ctx(tmp_path))
    with pytest.raises(ValueError, match="nope"):
        expand('<jb-table name="nope"></jb-table>', renderers)
    with pytest.raises(FileNotFoundError, match="missing.png"):
        expand('<jb-figure src="missing.png" alt="x"></jb-figure>', renderers)
    with pytest.raises(ValueError, match="malformed"):
        expand("<jb-table name=bare>", renderers)


def test_expand_with_plain_renderers():
    out = expand('x <jb-a k="1"></jb-a> y <jb-a k="2">', {"jb-a": lambda attrs: f"[{attrs['k']}]"})
    assert out == "x [1] y [2]"


def test_katex_assets_missing_names_fetch_command(tmp_path):
    with pytest.raises(FileNotFoundError, match="blog.run_fetch_katex"):
        katex_assets(tmp_path)


# ---------- full build ----------

def test_build_page_is_self_contained():
    page = build_page(CFG)
    assert page.startswith("<!DOCTYPE html>\n<!--\nThis page embeds KaTeX")
    head = page[:page.index("-->")]                                 # the third-party notice travels with the page
    assert "Copyright (c) 2013-2020 Khan Academy" in head and "CC BY-SA 4.0" in head
    assert "<jb-" not in page
    assert "<script src" not in page.lower()
    assert '<link rel="stylesheet"' not in page.lower()
    urls = re.findall(r"url\(\s*['\"]?([^)'\"]{0,12})", page)
    assert urls and all(u.startswith("data:") for u in urls)
    markup = re.sub(r"<script>.*?</script>", "", page, flags=re.S)   # KaTeX's code builds <img> strings
    imgs = re.findall(r'<img[^>]*\ssrc="([^"]{0,12})', markup)
    assert imgs and all(u.startswith("data:") for u in imgs)
    # katex, auto-render, math helper, boxes, pinned table, gloss box, viewer, math render
    assert len(re.findall(r"<script>", page)) == 8
    assert page.count("window.renderMath = function") == 1         # one shared math helper
    assert page.count("window.JBGloss = { create }") == 1         # one copy of the translation box
    viewer = re.search(rf'<script type="application/json" id="{VIEWER_DATA_ID}">(.*?)</script>', page, re.S)
    assert json.loads(viewer.group(1)) == json.loads(CFG.viewer.data_file.read_text(encoding="utf-8"))
    states = re.search(r'<script type="application/json" id="jb-table-states">(.*?)</script>', page, re.S)
    assert len(json.loads(states.group(1))["states"]) == 7
    for state in ("baseline", "exp1", "exp2", "generalization", "refit", "ctrl_gap", "plain"):
        assert f'data-table-state="{state}"' in page


def test_build_half_imports_no_model_code():
    """The build (reading viz/static/ through importlib.resources) pulls in no torch, jlens or viz modules."""
    code = ("import sys; from blog.config import load_blog_config; from blog.page import build_page; "
            "build_page(load_blog_config()); "
            "bad = [m for m in ('torch', 'jlens', 'viz.run', 'viz.gloss', 'evaluation', 'model') if m in sys.modules]; "
            "assert not bad, bad")
    subprocess.run([sys.executable, "-c", code], check=True, cwd=Path(__file__).resolve().parent.parent)
