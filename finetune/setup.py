"""Command-line flags, loading and provenance shared by the trainers (finetune.run_train and
any later trainer that fine-tunes under an ablation condition). No training logic here."""

import argparse
from collections.abc import Sequence
from dataclasses import dataclass

from evaluation.cli_common import STATS_PATH_HELP, load_items
from evaluation.config import EvalConfig
from evaluation.data_loading import TwoHopItem
from evaluation.runner import readable_items
from finetune.config import FinetuneConfig
from jspace import JSpace, default_stats_path, jspace_config, load_jspace
from model.cli import add_profile_args, resolve_profile
from model.config import ModelProfile, RunConfig
from model.loading import LanguageModel, load_model
from model.lora import attach_lora


def add_training_args(parser: argparse.ArgumentParser, conditions: Sequence[str]) -> None:
    """--config, --model, --device (model.cli), then --condition (one of `conditions`), --split_file,
    --out, --lens_path and --stats_path."""
    add_profile_args(parser)
    parser.add_argument("--condition", required=True, choices=conditions)
    parser.add_argument("--split_file", required=True, help="from evaluation.make_splits")
    parser.add_argument("--out", required=True, help="adapter directory")
    parser.add_argument("--lens_path", default=None, help="local lens .pt; default = the profile's prefit lens")
    parser.add_argument("--stats_path", default=None, help=STATS_PATH_HELP)


@dataclass(frozen=True)
class TrainingSetup:
    run: RunConfig
    profile: ModelProfile
    lm: LanguageModel           # with a fresh LoRA adapter attached
    js: JSpace                  # on lm, loaded before the adapter was attached
    items: list[TwoHopItem]     # readable items of the training split


def load_training_setup(args: argparse.Namespace, cfg: FinetuneConfig, eval_cfg: EvalConfig) -> TrainingSetup:
    """From add_training_args' flags, in this order: profile, model, J-space (jspace_config(run), --lens_path,
    --stats_path), a fresh LoRA (run.lora), then the readable items of split `cfg.split` of --split_file."""
    run, profile = resolve_profile(args)
    lm = load_model(profile)
    js = load_jspace(lm, jspace_config(run), lens_path=args.lens_path, stats_path=args.stats_path)
    attach_lora(lm, run.lora)
    items = readable_items(js, load_items(cfg.dataset, eval_cfg, args.split_file, cfg.split))
    return TrainingSetup(run, profile, lm, js, items)


def used_stats_path(js: JSpace, stats_path: str | None) -> str | None:
    """The readout statistics file js was loaded with, None if it has none."""
    if js.readout_stats is None:
        return None
    return str(stats_path or default_stats_path(js.lm, js.cfg))


def training_provenance(args: argparse.Namespace, js: JSpace, cfg: FinetuneConfig, eval_cfg: EvalConfig,
                        seed: int) -> dict:
    """What a trained adapter was trained under, for its info file: condition, the trainer's own `seed`,
    the ablation seed, split file and split, the stats file actually loaded (or None), clamp_z and band."""
    return {"condition": args.condition, "seed": seed, "ablation_seed": eval_cfg.seed,
            "split_file": args.split_file, "split": cfg.split,
            "stats_path": used_stats_path(js, args.stats_path), "clamp_z": js.cfg.clamp_z,
            "band": js.band}
