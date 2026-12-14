"""CLI: compare pairs of saved selectivity runs (no model, no tokenizer). For each configured
comparison [a, b], the tokens selective in b and not in a (gained) and in a and not in b (lost), per
bridge scored in both. `python -m analysis.run_selectivity_compare`; pairs in configs/selectivity.yaml.

Writes <out_dir>/compare/<name>.csv per comparison and <out_dir>/compare/summary.json."""

import argparse
from pathlib import Path

from analysis import files
from analysis.selectivity import files as score_files
from analysis.selectivity.config import DEFAULT_SELECTIVITY_CONFIG, RunKey, SelectivityConfig, load_selectivity_config
from analysis.selectivity.report import COMPARE_HEADER, SavedRun, compare_runs, saved_run
from evaluation.cli_common import write_json


def load_run(cfg: SelectivityConfig, key: RunKey) -> SavedRun:
    """A run's scores.pt and tokens.csv from <out_dir>/<model>/<condition>/<position>/."""
    folder = key.folder(cfg.out_dir)
    return saved_run(score_files.load_scores(folder / "scores.pt"), files.read_csv(folder / "tokens.csv"))


def write_comparisons(cfg: SelectivityConfig) -> dict:
    """<name>.csv for every comparison and the summary {name: {a, b, ...compare_runs summary}},
    also written to compare/summary.json and returned."""
    out = cfg.out_dir / "compare"
    summary = {}
    for name, (a, b) in cfg.comparisons.items():
        rows, entry = compare_runs(load_run(cfg, a), load_run(cfg, b))
        files.write_csv(out / f"{name}.csv", COMPARE_HEADER, rows)
        summary[name] = {"a": a.label, "b": b.label, **entry}
    write_json(summary, out / "summary.json")
    return summary


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--selectivity_config", type=Path, default=DEFAULT_SELECTIVITY_CONFIG,
                        help="selectivity settings (its out_dir and comparisons)")
    return parser.parse_args(argv)


def main(argv=None) -> None:
    write_comparisons(load_selectivity_config(parse_args(argv).selectivity_config))


if __name__ == "__main__":
    main()
