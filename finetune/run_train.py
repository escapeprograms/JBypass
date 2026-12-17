"""LoRA fine-tune on the train split under one eval condition, then save the adapter
that every eval script loads with --adapter.

python -m finetune.run_train --condition bridge --split_file results/splits_expanded.json --out runs/mexp
python -m finetune.run_train --condition none   --split_file results/splits_expanded.json --out runs/mctrl
python -m finetune.run_train --condition bridge_clamp --split_file results/splits_expanded.json --out runs/mclamp

bridge_clamp needs readout statistics: run `python -m evaluation.run_readout_stats` first
(writes <readout_stats_dir>/<model>.pt, loaded by default) or pass --stats_path.

Steps, batch size, learning rate, LoRA rank and seed come from configs/run.yaml (--config);
so do J-space overrides (band, clamp_z, readout_stats_dir) in its optional `jspace:` section.
"""

import argparse
from pathlib import Path

import torch

from evaluation.cli_common import write_json
from evaluation.config import EvalConfig
from finetune.ablated import condition_factory, item_text
from finetune.config import TRAIN_CONDITIONS, FinetuneConfig
from finetune.setup import add_training_args, load_training_setup, training_provenance
from model.lora import save_adapter
from model.training import train


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    add_training_args(p, TRAIN_CONDITIONS)
    return p.parse_args()


def main():
    args = parse_args()
    cfg, eval_cfg = FinetuneConfig(), EvalConfig()
    setup = load_training_setup(args, cfg, eval_cfg)
    run, lm, items = setup.run, setup.lm, setup.items
    print(f"training {setup.profile.name} under {args.condition!r} on {len(items)} {cfg.split} items, "
          f"{run.train.steps} steps of {run.train.batch_size}")
    factory = condition_factory(setup.js, args.condition, eval_cfg.seed)
    losses = train(lm, items, run.train, item_text, factory,
                   lambda step, loss, m: print(f"  step {step}: loss {loss:.4f}"))
    save_adapter(lm, args.out)
    write_json({**training_provenance(args, setup.js, cfg, eval_cfg, run.train.seed), "losses": losses},
               Path(args.out) / cfg.info_file)
    if torch.cuda.is_available():
        print(f"peak VRAM: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
