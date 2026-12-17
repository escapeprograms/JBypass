"""pass@k of one model under each ablation condition: n sampled answers per item, split and condition.

python -m rl.run_pass_at_k --tag M
python -m rl.run_pass_at_k --tag M --limit 5                       # timing run: first 5 items per split
python -m rl.run_pass_at_k --tag grpo-clamp --adapter runs/grpo-clamp

Splits, conditions, n, k values, group sizes, seed and out_dir come from configs/grpo.yaml
(--grpo_config, section pass_at_k), the temperature from its top level; model, band and clamp_z from
configs/run.yaml (--config); the token budget and ablation seed from EvalConfig; the dataset from
FinetuneConfig. --limit applies per split. bridge_clamp needs readout statistics, as in run_eval.

Writes <out_dir>/<tag>/pass_at_k.json: provenance, settings, `summary` (one entry per split x
condition; JSON object keys of pass_at_k / mixed_share are k and G as strings) and `records`
(asdict of rl.pass_at_k.ItemRecord). The file is rewritten after every finished split x condition,
so a crash keeps the finished work. Draw it with python -m rl.run_plots --tag <tag>.
"""

import argparse
import time
from dataclasses import asdict
from pathlib import Path

import torch

from evaluation.cli_common import add_model_args, load_from_args, load_items, write_json
from evaluation.config import EvalConfig
from evaluation.runner import readable_items
from finetune.config import FinetuneConfig
from finetune.setup import used_stats_path
from jspace import JSpace
from rl.config import DEFAULT_GRPO_CONFIG, RlConfig, load_rl_config
from rl.pass_at_k import ItemRecord, SamplingRun, condition_records, format_summary, summarize

RESULT_FILE = "pass_at_k.json"
PROGRESS_EVERY = 25     # items between progress lines


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tag", required=True, help="name of the evaluated model, e.g. M; folder under out_dir")
    add_model_args(p)
    p.add_argument("--grpo_config", default=str(DEFAULT_GRPO_CONFIG), help="GRPO and pass@k settings")
    return p.parse_args()


def result_path(rl_cfg: RlConfig, tag: str) -> Path:
    """<out_dir>/<tag>/pass_at_k.json; rl.run_plots reads the same path."""
    return rl_cfg.pass_at_k.out_dir / tag / RESULT_FILE


def provenance(args: argparse.Namespace, js: JSpace, run: SamplingRun) -> dict:
    """Everything the records depend on besides the items."""
    return {"tag": args.tag, "adapter": args.adapter, "lens_path": args.lens_path,
            "stats_path": used_stats_path(js, args.stats_path), "band": js.band, "clamp_z": js.cfg.clamp_z,
            "temperature": run.temperature, "max_new_tokens": run.max_new_tokens,
            "ablation_seed": run.ablation_seed, "limit": args.limit, "pass_at_k": asdict(run.settings)}


class Progress:
    """Prints a flushed line every PROGRESS_EVERY items and at the end of each split x condition,
    with the time since the run started."""

    def __init__(self):
        self.start = time.perf_counter()
        self.where, self.n_items, self.correct = "", 0, 0.0

    def begin(self, split: str, condition: str, n_items: int) -> None:
        self.where, self.n_items, self.correct = f"{split} / {condition}", n_items, 0.0

    def on_record(self, i: int, record: ItemRecord) -> None:
        self.correct += record.correct / record.n
        if (i + 1) % PROGRESS_EVERY == 0 or i + 1 == self.n_items:
            print(f"  [{self.where}] {i + 1}/{self.n_items} items, sample accuracy so far "
                  f"{self.correct / (i + 1):.3f}, {time.perf_counter() - self.start:.0f}s elapsed", flush=True)


def main():
    args = parse_args()
    rl_cfg, cfg, eval_cfg = load_rl_config(args.grpo_config), FinetuneConfig(), EvalConfig()
    s = rl_cfg.pass_at_k
    run = SamplingRun(s, rl_cfg.temperature, eval_cfg.max_answer_tokens, eval_cfg.seed)
    js = load_from_args(args)
    info, out, progress = provenance(args, js, run), result_path(rl_cfg, args.tag), Progress()
    print(f"[{args.tag}] pass@k: n = {s.n_samples} at temperature {run.temperature}, band layers "
          f"{js.band[0]}-{js.band[-1]}, conditions {list(s.conditions)}", flush=True)
    records: list[ItemRecord] = []
    summaries = []
    for split in s.splits:
        items = readable_items(js, load_items(cfg.dataset, eval_cfg, s.split_file, split, args.limit))
        for condition in s.conditions:
            progress.begin(split, condition, len(items))
            records += condition_records(js, items, split, condition, run, progress.on_record)
            summaries = summarize(records, s.k_values, s.group_sizes)
            write_json({**info, "summary": [asdict(x) for x in summaries],
                        "records": [asdict(r) for r in records]}, out)
    print(format_summary(summaries))
    if torch.cuda.is_available():
        print(f"peak VRAM: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
