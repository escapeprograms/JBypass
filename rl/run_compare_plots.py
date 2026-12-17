"""Compare several models' pass@k on one split, from their saved records; no model is loaded.

python -m rl.run_compare_plots                                      # M and the three RL arms on test_unseen
python -m rl.run_compare_plots --tags M,grpo-clamp --split train

Reads <out_dir>/<tag>/pass_at_k.json for each tag (written by rl.run_pass_at_k; out_dir from
--grpo_config's pass_at_k section), writes <out_dir>/pass_at_k_by_model_<split>.png (one panel per
condition, one line per model) and prints one markdown table per condition (rows = models; greedy,
pass@k per k, share of questions with 0 of n right). Each tag needs a label and style in rl/plots.py
(MODEL_LABELS); every model must hold the split and the same conditions.
"""

import argparse
from collections.abc import Sequence
from pathlib import Path

from analysis.files import save_figure
from rl.config import DEFAULT_GRPO_CONFIG, RlConfig, load_rl_config
from rl.pass_at_k import ConditionSummary, models_on_split, pass_at_k_table
from rl.plots import condition_label, model_label, pass_at_k_by_model_figure
from rl.run_pass_at_k import result_path
from rl.run_plots import load_result

DEFAULT_TAGS = "M,grpo-none,grpo-clamp,grpo-zero"
DEFAULT_SPLIT = "test_unseen"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tags", default=DEFAULT_TAGS, help="comma-separated --tag values of rl.run_pass_at_k")
    p.add_argument("--split", default=DEFAULT_SPLIT, help="the split to compare on")
    p.add_argument("--grpo_config", default=str(DEFAULT_GRPO_CONFIG), help="for pass_at_k.out_dir")
    return p.parse_args()


def load_models(rl_cfg: RlConfig, tags: Sequence[str]) -> dict[str, list[ConditionSummary]]:
    """tag -> the summaries of its pass_at_k.json, in the order of `tags`."""
    return {tag: load_result(result_path(rl_cfg, tag))[1] for tag in tags}


def figure_path(rl_cfg: RlConfig, split: str) -> Path:
    return rl_cfg.pass_at_k.out_dir / f"pass_at_k_by_model_{split}.png"


def tables_text(by_model: dict[str, list[ConditionSummary]], split: str) -> str:
    """One markdown table per condition, each under its reader-facing condition name."""
    conditions, _ = models_on_split(by_model, split)
    labels = {tag: model_label(tag) for tag in by_model}
    return "\n\n".join(f"{condition_label(c)}\n\n{pass_at_k_table(by_model, split, c, labels)}" for c in conditions)


def main():
    args = parse_args()
    rl_cfg = load_rl_config(args.grpo_config)
    by_model = load_models(rl_cfg, args.tags.split(","))
    save_figure(pass_at_k_by_model_figure(by_model, args.split), figure_path(rl_cfg, args.split))
    print(tables_text(by_model, args.split))


if __name__ == "__main__":
    main()
