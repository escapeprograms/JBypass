"""Files to text that can be inlined into one HTML page: data URIs, KaTeX CSS with its fonts embedded,
JSON and script text that cannot close their <script> tag. No network."""

import base64
import json
import re
from pathlib import Path

# The KaTeX files the build inlines (fonts come from the CSS); paths relative to the vendored folder.
KATEX_JS = "katex.min.js"
KATEX_CSS = "katex.min.css"
KATEX_AUTO_RENDER = "contrib/auto-render.min.js"
KATEX_FILES = (KATEX_JS, KATEX_CSS, KATEX_AUTO_RENDER)
KATEX_LICENSE = "LICENSE"   # MIT; copied into the built page as a comment (it must travel with every copy)

MIME_TYPES = {
    ".png": "image/png",
    ".svg": "image/svg+xml",
    ".woff2": "font/woff2",
}

_SRC_DECLARATION = re.compile(r"src:([^;}]+)")
_URL = re.compile(r"url\(\s*['\"]?([^)'\"]+)['\"]?\s*\)")
_SCRIPT_CLOSE = re.compile(r"</(script)", re.IGNORECASE)


def data_uri(path: Path) -> str:
    """`data:<mime>;base64,...` of the file. ValueError for a suffix not in MIME_TYPES."""
    mime = MIME_TYPES.get(path.suffix.lower())
    if mime is None:
        raise ValueError(f"no MIME type for {path.name}; known suffixes: {sorted(MIME_TYPES)}")
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"


def katex_font_files(css: str) -> list[str]:
    """The woff2 files the KaTeX CSS references, as relative paths (e.g. fonts/KaTeX_Main-Regular.woff2)."""
    names = [url for url in _URL.findall(css) if url.endswith(".woff2")]
    return list(dict.fromkeys(names))


def inline_css_urls(css: str, base_dir: Path) -> str:
    """`css` with each `src:` list cut to its woff2 entry, embedded as a data URI (files read from
    `base_dir`). ValueError if a `src:` has no woff2 entry or any url() outside a data URI remains."""
    out = _SRC_DECLARATION.sub(lambda m: "src:" + _woff2_source(m.group(1), base_dir), css)
    leftover = [url for url in _URL.findall(out) if not url.startswith("data:")]
    if leftover:
        raise ValueError(f"CSS still references files after inlining: {leftover[:3]}")
    return out


def _woff2_source(sources: str, base_dir: Path) -> str:
    woff2 = [entry for entry in sources.split(",") if ".woff2" in entry]
    if len(woff2) != 1:
        raise ValueError(f"expected one woff2 entry in src list, got {sources!r}")
    return _URL.sub(lambda m: f"url({data_uri(base_dir / m.group(1))})", woff2[0])


def script_json(obj) -> str:
    """Compact JSON for a <script type="application/json"> block; `<` escaped so no value can close it."""
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")


def html_comment(text: str) -> str:
    """`text` as an HTML comment on its own lines. ValueError if it holds `--` or ends with `-`, which would
    end or break the comment."""
    if "--" in text or text.endswith("-"):
        raise ValueError("comment text cannot contain '--' or end with '-'")
    return f"<!--\n{text}\n-->"


def script_text(js: str) -> str:
    """`js` with every `</script` written as `<\\/script`, so it cannot close the <script> it sits in."""
    return _SCRIPT_CLOSE.sub(r"<\\/\1", js)
