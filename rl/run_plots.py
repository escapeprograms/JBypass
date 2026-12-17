"""Draw the pass@k figures of one model from its saved records; no model is loaded.

python -m rl.run_plots --tag M

Reads <out_dir>/<tag>/pass_at_k.json (written by rl.run_pass_at_k; out_dir from --grpo_config's
pass_at_k section) and writes beside it:
  pass_at_k.png       pass@k against k per split, one line per condition, greedy accuracy marked
  item_accuracy.png   histogram of per-question sample accuracy, conditions x splits
  mixed_groups.png    share of groups of G samples with mixed rewards against G, per split
The summary is recomputed from the records with the file's own k values and group sizes.
"""

import argparse
from pathlib import Path

from analysis.files import read_json, save_figure
from rl.config import DEFAULT_GRPO_CONFIG, load_rl_config
from rl.pass_at_k import ConditionSummary, ItemRecord, summarize
from rl.plots import item_accuracy_figure, mixed_groups_figure, pass_at_k_figure
from rl.run_pass_at_k import result_path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tag", required=True, help="the --tag given to rl.run_pass_at_k")
    p.add_argument("--grpo_config", default=str(DEFAULT_GRPO_CONFIG), help="for pass_at_k.out_dir")
    return p.parse_args()


def load_result(path: Path) -> tuple[list[ItemRecord], list[ConditionSummary]]:
    """The records of a pass_at_k.json and their summary for the file's k values and group sizes."""
    data = read_json(path)
    records = [ItemRecord(**r) for r in data["records"]]
    settings = data["pass_at_k"]
    return records, summarize(records, settings["k_values"], settings["group_sizes"])


def write_figures(records: list[ItemRecord], summaries: list[ConditionSummary], folder: Path) -> None:
    save_figure(pass_at_k_figure(summaries), folder / "pass_at_k.png")
    save_figure(item_accuracy_figure(records), folder / "item_accuracy.png")
    save_figure(mixed_groups_figure(summaries), folder / "mixed_groups.png")


def main():
    args = parse_args()
    path = result_path(load_rl_config(args.grpo_config), args.tag)
    records, summaries = load_result(path)
    write_figures(records, summaries, path.parent)


if __name__ == "__main__":
    main()
