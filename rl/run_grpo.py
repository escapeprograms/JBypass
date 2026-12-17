"""GRPO fine-tune of a fresh LoRA under one ablation condition, then save the adapter that
every eval script loads with --adapter.

python -m rl.run_grpo --condition bridge_clamp --split_file results/splits_expanded.json --out runs/grpo-clamp
python -m rl.run_grpo --condition bridge       --split_file results/splits_expanded.json --out runs/grpo-zero
python -m rl.run_grpo --condition none         --split_file results/splits_expanded.json --out runs/grpo-none

GRPO settings and the temperature come from configs/grpo.yaml (--grpo_config); model, LoRA,
band and clamp_z from configs/run.yaml (--config); the token budget is
EvalConfig.max_answer_tokens. bridge_clamp needs readout statistics, as in finetune.run_train.

Writes a checkpoint to <out>/step_NNNN/ every save_every steps and the final adapter to <out>,
each with a train_info.json (provenance, GRPO settings, temperature, token budget and the
per-step stats so far), so an interrupted run keeps its log.
"""

import argparse
import time
from dataclasses import asdict
from pathlib import Path

import torch

from evaluation.cli_common import write_json
from evaluation.config import EvalConfig
from finetune.config import FinetuneConfig
from finetune.setup import add_training_args, load_training_setup, training_provenance
from model.loading import LanguageModel
from model.lora import save_adapter
from rl.config import DEFAULT_GRPO_CONFIG, RL_CONDITIONS, load_rl_config
from rl.grpo import StepStats, train_grpo
from rl.rollouts import condition_interventions


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_training_args(p, RL_CONDITIONS)
    p.add_argument("--grpo_config", default=str(DEFAULT_GRPO_CONFIG), help="GRPO and pass@k settings")
    return p.parse_args()


class RunLog:
    """The per-step log of one run: prints each step, checkpoints every `save_every` steps to
    <out>/step_NNNN/ and saves the final adapter to <out>, each with `info` plus the stats so far
    in `info_file`. Its `on_step` is train_grpo's callback."""

    def __init__(self, out: Path, info: dict, save_every: int, info_file: str):
        self.out, self.info, self.save_every, self.info_file = out, info, save_every, info_file
        self.stats: list[StepStats] = []
        self._clock = time.perf_counter()

    def on_step(self, s: StepStats, lm: LanguageModel) -> None:
        print(f"  step {s.step}: reward {s.mean_reward:.3f}, mixed {s.mixed_share:.2f}, "
              f"grad norm {s.grad_norm:.4f}, {time.perf_counter() - self._clock:.1f}s", flush=True)
        self.stats.append(s)
        if (s.step + 1) % self.save_every == 0:
            self.save(lm, self.out / f"step_{s.step + 1:04d}")
        self._clock = time.perf_counter()   # checkpoint time is not counted in the next step

    def save(self, lm: LanguageModel, folder: Path) -> None:
        """The adapter in `folder` and, beside it, the info plus the per-step stats so far."""
        save_adapter(lm, folder)
        write_json({**self.info, "step_stats": [asdict(s) for s in self.stats]}, folder / self.info_file)


def main():
    args = parse_args()
    rl_cfg, cfg, eval_cfg = load_rl_config(args.grpo_config), FinetuneConfig(), EvalConfig()
    grpo = rl_cfg.grpo
    setup = load_training_setup(args, cfg, eval_cfg)
    print(f"GRPO on {setup.profile.name} under {args.condition!r}: {len(setup.items)} {cfg.split} items, "
          f"{grpo.steps} steps of {grpo.items_per_step} items x {grpo.group_size} rollouts")
    info = {**training_provenance(args, setup.js, cfg, eval_cfg, grpo.seed), "grpo": asdict(grpo),
            "temperature": rl_cfg.temperature, "max_new_tokens": eval_cfg.max_answer_tokens}
    log = RunLog(Path(args.out), info, grpo.save_every, cfg.info_file)
    train_grpo(setup.lm, setup.items, grpo, rl_cfg.temperature, eval_cfg.max_answer_tokens,
               condition_interventions(setup.js, args.condition, eval_cfg.seed), log.on_step)
    log.save(setup.lm, log.out)
    if torch.cuda.is_available():
        print(f"peak VRAM: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
