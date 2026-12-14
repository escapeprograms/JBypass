"""Selective entity analysis settings, read from configs/selectivity.yaml."""

from dataclasses import dataclass
from pathlib import Path

import torch
import yaml

from analysis.selectivity.collect import REDUCERS
from analysis.selectivity.kinds import ABLATED_WORDS
from analysis.selectivity.scores import null_thresholds

DEFAULT_SELECTIVITY_CONFIG = Path(__file__).resolve().parent.parent.parent / "configs" / "selectivity.yaml"

REQUIRED_KEYS = frozenset({
    "models", "conditions", "positions", "stats_file", "dataset", "split_file", "train_split",
    "min_other_prompts", "n_permutations", "null_top_m", "null_tokens_per_bridge", "n_top", "max_list",
    "chunk_tokens", "batch_size", "seed", "eval_set", "out_dir", "comparisons",
})


@dataclass(frozen=True)
class RunKey:
    """One analysed run: a model, a condition and a position reducer."""
    model: str
    condition: str
    position: str

    @property
    def label(self) -> str:
        """`model/condition/position`, the spelling used in the config's comparisons."""
        return f"{self.model}/{self.condition}/{self.position}"

    def folder(self, out_dir: Path) -> Path:
        """<out_dir>/<model>/<condition>/<position>: where this run's files go."""
        return out_dir / self.model / self.condition / self.position


@dataclass(frozen=True)
class SelectivityConfig:
    models: dict[str, Path | None]          # model name -> adapter folder (None = base model)
    conditions: tuple[str, ...]             # ablation conditions (keys of kinds.ABLATED_WORDS)
    positions: tuple[str, ...]              # position reducers (keys of collect.REDUCERS)
    stats_file: Path                        # reference readout statistics (one ruler for every model)
    dataset: str                            # EvalConfig.datasets key
    split_file: Path                        # {split: [item names]}
    train_split: str                        # the split the adapters trained on
    min_other_prompts: int                  # fewest other-bridge prompts a cell needs to be used
    n_permutations: int                     # subject shuffles in the chance check
    null_top_m: int                         # top scores kept per shuffled bridge
    null_tokens_per_bridge: float           # tokens a shuffled bridge has above its threshold on average
    n_top: int                              # best tokens per bridge written to tokens.csv
    max_list: int                           # token ids per item in selective_sets.json
    chunk_tokens: int                       # vocabulary columns per scoring chunk
    batch_size: int                         # prompts per forward pass
    seed: int                               # intervention seed and the one permutation seed of every run
    eval_set: RunKey                        # the run that also writes selective_sets.json
    out_dir: Path                           # every output goes under here
    comparisons: dict[str, tuple[RunKey, RunKey]]   # name -> (run a, run b)

    def run_keys(self, model: str) -> list[RunKey]:
        """Every run the config produces for one model, in condition then position order."""
        return [RunKey(model, c, p) for c in self.conditions for p in self.positions]


def load_selectivity_config(path: str | Path = DEFAULT_SELECTIVITY_CONFIG) -> SelectivityConfig:
    """Read selectivity.yaml; paths are relative to its folder. Raises ValueError for missing or
    unknown top-level keys, a model that is not `{adapter: path or null}`, an unknown condition or
    position, a null_top_m below the threshold's k, or an eval_set / comparison naming a run the
    config does not produce."""
    path = Path(path)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    _check_keys(data)
    cfg = SelectivityConfig(
        models={name: _adapter(path, name, spec) for name, spec in data["models"].items()},
        conditions=tuple(data["conditions"]), positions=tuple(data["positions"]),
        stats_file=_relative_to(path, data["stats_file"]), dataset=data["dataset"],
        split_file=_relative_to(path, data["split_file"]), train_split=data["train_split"],
        min_other_prompts=data["min_other_prompts"], n_permutations=data["n_permutations"],
        null_top_m=data["null_top_m"], null_tokens_per_bridge=float(data["null_tokens_per_bridge"]),
        n_top=data["n_top"], max_list=data["max_list"], chunk_tokens=data["chunk_tokens"],
        batch_size=data["batch_size"], seed=data["seed"], eval_set=RunKey(**data["eval_set"]),
        out_dir=_relative_to(path, data["out_dir"]),
        comparisons={name: _pair(name, pair) for name, pair in data["comparisons"].items()},
    )
    _check_names(cfg)
    return cfg


def _check_keys(data: dict) -> None:
    missing, unknown = sorted(REQUIRED_KEYS - set(data)), sorted(set(data) - REQUIRED_KEYS)
    if missing or unknown:
        raise ValueError(f"selectivity config: missing keys {missing}, unknown keys {unknown}")


def _adapter(config_path: Path, name: str, spec) -> Path | None:
    """`{adapter: path}` or `{adapter: null}` as the adapter folder or None."""
    if not isinstance(spec, dict) or set(spec) != {"adapter"}:
        raise ValueError(f"model {name!r} must be {{adapter: <folder or null>}}, got {spec!r}")
    return None if spec["adapter"] is None else _relative_to(config_path, spec["adapter"])


def _pair(name: str, pair) -> tuple[RunKey, RunKey]:
    """A comparison's two `model/condition/position` strings as RunKeys."""
    if not isinstance(pair, list) or len(pair) != 2 or any(len(str(run).split("/")) != 3 for run in pair):
        raise ValueError(f"comparison {name!r} must be two runs written model/condition/position, got {pair!r}")
    return tuple(RunKey(*run.split("/")) for run in pair)


def _check_names(cfg: SelectivityConfig) -> None:
    """Known conditions and positions; null_top_m large enough; eval_set and comparisons produced."""
    for kind, names, known in (("condition", cfg.conditions, ABLATED_WORDS), ("position", cfg.positions, REDUCERS)):
        unknown = [name for name in names if name not in known]
        if unknown:
            raise ValueError(f"unknown {kind}(s) {unknown}; known: {sorted(known)}")
    # null_thresholds raises if null_top_m is below the k it needs; check now, not after the forward passes.
    null_thresholds(torch.zeros(cfg.n_permutations, 1, cfg.null_top_m), cfg.null_tokens_per_bridge)
    _check_produced("eval_set", cfg.eval_set, cfg)
    for name, pair in cfg.comparisons.items():
        for run in pair:
            _check_produced(f"comparison {name!r}", run, cfg)


def _check_produced(where: str, run: RunKey, cfg: SelectivityConfig) -> None:
    if run.model not in cfg.models or run.condition not in cfg.conditions or run.position not in cfg.positions:
        raise ValueError(f"{where} names run {run.label}, which the config does not produce (models "
                         f"{sorted(cfg.models)}, conditions {list(cfg.conditions)}, positions {list(cfg.positions)})")


def _relative_to(config_path: Path, value: str) -> Path:
    return (config_path.parent / value).resolve()
