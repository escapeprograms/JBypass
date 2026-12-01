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


@dataclass(frozen=True)
class AnalysisConfig:
    lenses: dict[str, LensSpec]                 # lens name -> where it is
    comparisons: dict[str, tuple[str, str]]     # comparison name -> (lens a, lens b)
    main: str                                   # panel drawn in full detail in layer_summary.png
    control: str                                # panel drawn as the gray noise-floor line in layer_summary.png
    panels: tuple[str, ...]                     # comparisons drawn as figure panels, in order (hold main and control)
    titles: dict[str, str]                      # comparison name -> plot title (every panel needs one)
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
    is not a comparison, has no title or is listed twice, or `main` / `control` is not a panel."""
    path = Path(path)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg = AnalysisConfig(
        lenses={name: _lens_spec(path, name, spec) for name, spec in data["lenses"].items()},
        comparisons={name: tuple(pair) for name, pair in data["comparisons"].items()},
        main=data["main"], control=data["control"], panels=tuple(data["panels"]), titles=dict(data["titles"]),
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


def _relative_to(config_path: Path, value: str) -> Path:
    return (config_path.parent / value).resolve()
