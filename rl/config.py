"""GRPO and pass@k settings, read from configs/grpo.yaml. Model, LoRA, band and clamp_z still
come from configs/run.yaml; the token budget is EvalConfig.max_answer_tokens."""

from dataclasses import dataclass, fields
from pathlib import Path

import yaml

DEFAULT_GRPO_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "grpo.yaml"

# Ablation conditions RL trains and pass@k samples under (names in evaluation/conditions.py):
# none = RL-none (control), bridge_clamp = RL-clamp, bridge = RL-zero.
# Every one of them is independent of the token sequence (the builders ignore `enc`), so one
# intervention list per item is valid for every decode step of the sampling pass and for the
# loss pass (rl.rollouts.condition_interventions builds it once). A sequence-dependent
# condition (topk_*) would need the interventions rebuilt per step and per row.
RL_CONDITIONS = ("none", "bridge_clamp", "bridge")


@dataclass(frozen=True)
class GrpoSettings:
    learning_rate: float          # AdamW learning rate
    items_per_step: int           # B: items per optimiser step
    group_size: int               # G: rollouts per item
    steps: int                    # optimiser steps; items are cycled in a fresh seeded shuffle each pass
    save_every: int               # checkpoint every this many steps
    seed: int                     # item order and rollout sampling


@dataclass(frozen=True)
class PassAtKSettings:
    split_file: Path              # {split: [item names]}
    splits: tuple[str, ...]       # splits of split_file to sample
    conditions: tuple[str, ...]   # conditions to sample under (subset of RL_CONDITIONS)
    n_samples: int                # n: completions sampled per item and condition
    k_values: tuple[int, ...]     # k of each pass@k (all <= n_samples)
    group_sizes: tuple[int, ...]  # G of each mixed-group share (all <= n_samples)
    seed: int                     # sampling seed (per item)
    out_dir: Path                 # <out_dir>/<tag>/ per evaluated model


@dataclass(frozen=True)
class RlConfig:
    temperature: float            # sampling temperature, shared by training and pass@k
    grpo: GrpoSettings
    pass_at_k: PassAtKSettings


def load_rl_config(path: str | Path = DEFAULT_GRPO_CONFIG) -> RlConfig:
    """Read grpo.yaml; paths are relative to its folder. Raises ValueError for missing or unknown
    keys at any level, a condition not in RL_CONDITIONS, or a k or group size above n_samples."""
    path = Path(path)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    _check_keys("grpo config", data, {"temperature", "grpo", "pass_at_k"})
    cfg = RlConfig(temperature=float(data["temperature"]), grpo=_grpo_settings(data["grpo"]),
                   pass_at_k=_pass_at_k_settings(path, data["pass_at_k"]))
    _check_pass_at_k(cfg.pass_at_k)
    return cfg


def _grpo_settings(data: dict) -> GrpoSettings:
    _check_keys("grpo", data, _field_names(GrpoSettings))
    return GrpoSettings(**{**data, "learning_rate": float(data["learning_rate"])})


def _pass_at_k_settings(config_path: Path, data: dict) -> PassAtKSettings:
    _check_keys("pass_at_k", data, _field_names(PassAtKSettings))
    return PassAtKSettings(
        split_file=_relative_to(config_path, data["split_file"]), splits=tuple(data["splits"]),
        conditions=tuple(data["conditions"]), n_samples=data["n_samples"],
        k_values=tuple(data["k_values"]), group_sizes=tuple(data["group_sizes"]), seed=data["seed"],
        out_dir=_relative_to(config_path, data["out_dir"]),
    )


def _check_pass_at_k(s: PassAtKSettings) -> None:
    """Known conditions; every k and group size at most n_samples (the estimators need it)."""
    unknown = [c for c in s.conditions if c not in RL_CONDITIONS]
    if unknown:
        raise ValueError(f"pass_at_k: unknown condition(s) {unknown}; known: {list(RL_CONDITIONS)}")
    for name, values in (("k_values", s.k_values), ("group_sizes", s.group_sizes)):
        too_large = [v for v in values if v > s.n_samples]
        if too_large:
            raise ValueError(f"pass_at_k: {name} {too_large} exceed n_samples {s.n_samples}")


def _check_keys(where: str, data, expected: set[str]) -> None:
    if not isinstance(data, dict):
        raise ValueError(f"{where}: expected a mapping, got {data!r}")
    missing, unknown = sorted(expected - set(data)), sorted(set(data) - expected)
    if missing or unknown:
        raise ValueError(f"{where}: missing keys {missing}, unknown keys {unknown}")


def _field_names(cls) -> set[str]:
    return {f.name for f in fields(cls)}


def _relative_to(config_path: Path, value: str) -> Path:
    return (config_path.parent / value).resolve()
