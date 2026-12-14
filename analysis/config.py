"""Analysis settings, read from configs/analysis.yaml."""

from dataclasses import dataclass
from pathlib import Path

import yaml

DEFAULT_ANALYSIS_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "analysis.yaml"


@dataclass(frozen=True)
class LensSpec:
    name: str
    file: Path | None               # lens .pt; None = the profile's prefit lens (Hub)
    adapter: Path | None            # adapter folder the lens was fitted on; None = base model

    @property
    def is_prefit(self) -> bool:
        return self.file is None


PAPER_FIGURE_KINDS = ("group_ranks", "group_cosines")   # figures paper_figures can restyle for print
PAPER_SPEC_KEYS = {"panels", "title", "legend_loc"}      # required keys of a paper_figures entry
PAPER_OPTIONAL_KEYS = {"legend_anchor", "legend_panel", "text_scale", "panel_titles", "band_label", "file"}


@dataclass(frozen=True)
class PaperFigureSpec:
    kind: str                       # which figure: one of PAPER_FIGURE_KINDS
    name: str
    panels: tuple[str, ...]         # comparisons drawn, in order (each one of the panels)
    title: str                      # the figure's one title (matplotlib mathtext allowed, e.g. $M_{\mathrm{ctrl}}$)
    legend_loc: str                 # matplotlib legend loc: inside the legend panel ("upper left"), or with
                                    # legend_panel None a figure loc ("outside lower center")
    legend_anchor: tuple[float, float] | None   # optional (x, y) in axes fractions that legend_loc pins to
    legend_panel: int | None        # index into panels of the panel holding the legend (default 0); None = figure legend
    text_scale: float               # every paper text size times this (default 1; >1 for wide multi-panel figures)
    panel_titles: dict[str, str]    # comparison -> panel title replacing its `titles` entry (default none)
    band_label: str | None          # replaces the config's band_label in this figure (default None = keep it)
    file: str                       # output file name in out_dir (default <kind>_<name>.png)


@dataclass(frozen=True)
class AnalysisConfig:
    lenses: dict[str, LensSpec]                 # lens name -> where it is
    comparisons: dict[str, tuple[str, str]]     # comparison name -> (lens a, lens b)
    main: str                                   # panel drawn in full detail in layer_summary.png
    control: str                                # panel drawn as the gray noise-floor line in layer_summary.png
    panels: tuple[str, ...]                     # comparisons drawn as figure panels, in order (hold main and control)
    titles: dict[str, str]                      # comparison name -> plot title (every panel needs one)
    paper_figures: tuple[PaperFigureSpec, ...]  # print-styled <kind>_<name>.png figures
    band_label: str                             # words for the shaded band layers in layer_summary.png
    out_dir: Path                               # every output goes under here
    bridge_dataset: str                         # dataset whose bridges are tracked (EvalConfig.datasets key)
    split_file: Path                            # {split: [item names]} the adapter trained on
    train_split: str                            # the split the adapter trained on
    common_words_file: Path                     # one everyday word per line
    chunk_tokens: int                           # tokens per matmul chunk
    n_extremes: int                             # lowest / highest tokens per layer in extremes.txt
    quantiles: tuple[float, ...]                # whole-vocabulary quantiles per layer in summary.json


def load_analysis_config(path: str | Path = DEFAULT_ANALYSIS_CONFIG) -> AnalysisConfig:
    """Read analysis.yaml. Every path in it is relative to the file's folder. Raises ValueError
    if a lens is neither `prefit: true` nor has a `file`, a comparison names an unknown lens, a panel
    is not a comparison, has no title or is listed twice, `main` / `control` is not a panel, or a
    paper_figures entry (optional; default none) is of an unknown kind, has missing or unknown keys, has no
    panels or names a comparison that is not a panel."""
    path = Path(path)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg = AnalysisConfig(
        lenses={name: _lens_spec(path, name, spec) for name, spec in data["lenses"].items()},
        comparisons={name: tuple(pair) for name, pair in data["comparisons"].items()},
        main=data["main"], control=data["control"], panels=tuple(data["panels"]), titles=dict(data["titles"]),
        paper_figures=_paper_specs(data.get("paper_figures", {})),
        band_label=data["band_label"],
        out_dir=_relative_to(path, data["out_dir"]),
        bridge_dataset=data["bridge_dataset"],
        split_file=_relative_to(path, data["split_file"]),
        train_split=data["train_split"],
        common_words_file=_relative_to(path, data["common_words_file"]),
        chunk_tokens=data["chunk_tokens"], n_extremes=data["n_extremes"],
        quantiles=tuple(data["quantiles"]),
    )
    _check_names(cfg)
    return cfg


def _lens_spec(config_path: Path, name: str, spec: dict) -> LensSpec:
    """`{prefit: true}` or `{file: ..., adapter: ...}` (adapter optional) as a LensSpec."""
    if spec.get("prefit") is True and "file" not in spec and "adapter" not in spec:
        return LensSpec(name, None, None)
    if "file" not in spec or "prefit" in spec:
        raise ValueError(f"lens {name!r} must be either `prefit: true` or have a `file` (and optional "
                         f"`adapter`), got {spec!r}")
    adapter = spec.get("adapter")
    return LensSpec(name, _relative_to(config_path, spec["file"]),
                    None if adapter is None else _relative_to(config_path, adapter))


def _check_names(cfg: AnalysisConfig) -> None:
    for name, pair in cfg.comparisons.items():
        unknown = [lens for lens in pair if lens not in cfg.lenses]
        if len(pair) != 2 or unknown:
            raise ValueError(f"comparison {name!r} must name two of the lenses {sorted(cfg.lenses)}, got {list(pair)}")
    _check_panels(cfg)


def _check_panels(cfg: AnalysisConfig) -> None:
    """Every panel a titled comparison, none repeated, `main` and `control` among them."""
    for name in cfg.panels:
        if name not in cfg.comparisons or name not in cfg.titles:
            raise ValueError(f"panel {name!r} must be a comparison ({sorted(cfg.comparisons)}) "
                             f"with an entry in titles ({sorted(cfg.titles)})")
    repeated = sorted({name for name in cfg.panels if cfg.panels.count(name) > 1})
    if repeated:
        raise ValueError(f"panels {repeated} are listed more than once in panels {list(cfg.panels)}")
    for key in ("main", "control"):
        name = getattr(cfg, key)
        if name not in cfg.panels:
            raise ValueError(f"{key} {name!r} must be one of the panels {list(cfg.panels)}")
    _check_paper_figures(cfg)


def _paper_specs(data: dict[str, dict[str, dict]]) -> tuple[PaperFigureSpec, ...]:
    """`{kind: {name: spec}}` as PaperFigureSpecs; ValueError for an unknown kind."""
    unknown = sorted(set(data) - set(PAPER_FIGURE_KINDS))
    if unknown:
        raise ValueError(f"paper_figures kinds must be among {list(PAPER_FIGURE_KINDS)}, got {unknown}")
    return tuple(_paper_spec(kind, name, spec) for kind, entries in data.items() for name, spec in entries.items())


def _paper_spec(kind: str, name: str, spec: dict) -> PaperFigureSpec:
    """One `{panels, title, legend_loc}` entry plus any PAPER_OPTIONAL_KEYS; ValueError if a required key
    is missing or an unknown one is given."""
    keys = set(spec)
    if not PAPER_SPEC_KEYS <= keys or keys - PAPER_SPEC_KEYS - PAPER_OPTIONAL_KEYS:
        raise ValueError(f"paper_figures {kind}.{name} needs {sorted(PAPER_SPEC_KEYS)} (optionally "
                         f"{sorted(PAPER_OPTIONAL_KEYS)}), got {sorted(keys)}")
    anchor = spec.get("legend_anchor")
    return PaperFigureSpec(kind, name, tuple(spec["panels"]), spec["title"], spec["legend_loc"],
                           None if anchor is None else tuple(anchor), spec.get("legend_panel", 0),
                           float(spec.get("text_scale", 1.0)), dict(spec.get("panel_titles", {})),
                           spec.get("band_label"), spec.get("file", f"{kind}_{name}.png"))


def _check_paper_figures(cfg: AnalysisConfig) -> None:
    """Every paper_figures entry non-empty and made of panels (run_replot loads only the panels), its
    legend_panel None or an index into them, its panel_titles only for its own panels, and no two writing
    the same file."""
    names = [spec.file for spec in cfg.paper_figures]
    if len(set(names)) != len(names):
        raise ValueError(f"paper_figures write the same file twice: {sorted(names)}")
    for spec in cfg.paper_figures:
        where = f"paper_figures {spec.kind}.{spec.name}"
        if not spec.panels or any(panel not in cfg.panels for panel in spec.panels):
            raise ValueError(f"{where} must list one or more of the panels {list(cfg.panels)}, got {list(spec.panels)}")
        if spec.legend_panel is not None and not 0 <= spec.legend_panel < len(spec.panels):
            raise ValueError(f"{where}: legend_panel {spec.legend_panel} is not an index into its {len(spec.panels)} panels")
        if set(spec.panel_titles) - set(spec.panels):
            raise ValueError(f"{where}: panel_titles {sorted(spec.panel_titles)} must name its panels {list(spec.panels)}")


def _relative_to(config_path: Path, value: str) -> Path:
    return (config_path.parent / value).resolve()
