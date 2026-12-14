"""CLI: redraw every lens-cosine figure (rank_curves, layer_summary, group_ranks and the paper_figures) from the
saved results, summary.json and each panel's comparison.pt, without loading the model or any lens.
`python -m analysis.run_replot`; settings (panels, titles, band label, out_dir) in configs/analysis.yaml."""

import argparse

from analysis import files
from analysis.config import AnalysisConfig, load_analysis_config
from analysis.report import stats_and_quantiles
from analysis.run_lens_cosine import add_analysis_config_arg, write_figures


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_analysis_config_arg(parser)
    return parser.parse_args(argv)


def saved_figure_inputs(cfg: AnalysisConfig, summary: dict) -> tuple[dict, dict, dict]:
    """(results, stats, quantiles) of every cfg.panels comparison, keyed by name: results from
    <out_dir>/<name>/comparison.pt, stats and quantiles from the summary's entry (KeyError if missing)."""
    results = {name: files.load_comparison(cfg.out_dir / name / "comparison.pt") for name in cfg.panels}
    parsed = {name: stats_and_quantiles(summary["comparisons"][name]) for name in cfg.panels}
    return results, {name: p[0] for name, p in parsed.items()}, {name: p[1] for name, p in parsed.items()}


def main(argv=None) -> None:
    cfg = load_analysis_config(parse_args(argv).analysis_config)
    summary = files.read_json(cfg.out_dir / "summary.json")
    write_figures(cfg, *saved_figure_inputs(cfg, summary), summary["band"])


if __name__ == "__main__":
    main()
