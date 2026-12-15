"""Blog page settings, read from configs/blog.yaml. Unknown or missing keys raise."""

from dataclasses import dataclass, fields
from pathlib import Path

import yaml

DEFAULT_BLOG_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "blog.yaml"


@dataclass(frozen=True)
class ViewerModel:
    key: str                # row key used in tables.yaml (M, mctrl, exp1, exp2)
    label: str
    adapter: Path | None    # saved adapter folder; None = base model


@dataclass(frozen=True)
class ViewerExample:
    dataset: str            # EvalConfig.datasets key
    name: str               # item name
    field: str              # prompt field (prompt, hop1_prompt, ...)


@dataclass(frozen=True)
class ViewerCondition:
    key: str                # eval condition name
    label: str


@dataclass(frozen=True)
class ViewerConfig:
    data_file: Path         # JSON written by the export, read by the build
    top_n: int              # top tokens kept per (position, layer) cell
    models: tuple[ViewerModel, ...]
    examples: tuple[ViewerExample, ...]
    conditions: tuple[ViewerCondition, ...]


@dataclass(frozen=True)
class BlogConfig:
    title: str
    content_file: Path      # the prose, an HTML fragment with placeholder tags
    tables_file: Path       # numbers, pinned-table states, static tables
    assets_dir: Path        # figures for <jb-figure>
    figures_file: Path      # outline boxes over figures, for <jb-figure> and <jb-mark>
    katex_dir: Path         # vendored KaTeX release
    katex_version: str      # release that blog.run_fetch_katex downloads
    out_file: Path          # the built page
    viewer: ViewerConfig


def load_blog_config(path: str | Path = DEFAULT_BLOG_CONFIG) -> BlogConfig:
    """Read blog.yaml. Every path is relative to the file's folder; `adapter: null` gives None.
    ValueError for a missing or unknown key at any level."""
    path = Path(path)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    _check_keys(data, BlogConfig, "blog config")
    folder = path.parent
    return BlogConfig(
        title=data["title"],
        content_file=_resolve(folder, data["content_file"]),
        tables_file=_resolve(folder, data["tables_file"]),
        assets_dir=_resolve(folder, data["assets_dir"]),
        figures_file=_resolve(folder, data["figures_file"]),
        katex_dir=_resolve(folder, data["katex_dir"]),
        katex_version=str(data["katex_version"]),
        out_file=_resolve(folder, data["out_file"]),
        viewer=_viewer(data["viewer"], folder),
    )


def _viewer(data: dict, folder: Path) -> ViewerConfig:
    _check_keys(data, ViewerConfig, "viewer")
    return ViewerConfig(
        data_file=_resolve(folder, data["data_file"]),
        top_n=data["top_n"],
        models=tuple(_viewer_model(entry, folder) for entry in data["models"]),
        examples=tuple(_entry(entry, ViewerExample, "viewer example") for entry in data["examples"]),
        conditions=tuple(_entry(entry, ViewerCondition, "viewer condition") for entry in data["conditions"]),
    )


def _viewer_model(data: dict, folder: Path) -> ViewerModel:
    _check_keys(data, ViewerModel, "viewer model")
    adapter = None if data["adapter"] is None else _resolve(folder, data["adapter"])
    return ViewerModel(key=data["key"], label=data["label"], adapter=adapter)


def _entry(data: dict, cls: type, where: str):
    _check_keys(data, cls, where)
    return cls(**data)


def _check_keys(data: dict, cls: type, where: str) -> None:
    expected = {f.name for f in fields(cls)}
    missing, unknown = sorted(expected - set(data)), sorted(set(data) - expected)
    if missing or unknown:
        raise ValueError(f"{where}: missing keys {missing}, unknown keys {unknown}")


def _resolve(folder: Path, value: str) -> Path:
    return (folder / value).resolve()
