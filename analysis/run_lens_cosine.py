"""CLI: compare J-lenses per layer (cosine and length ratio of every token's J-lens vector) and write
the tables, summary and figures. `python -m analysis.run_lens_cosine`; settings in configs/analysis.yaml."""

import argparse
import dataclasses
import json
import time
from pathlib import Path

from analysis import files
from analysis.config import DEFAULT_ANALYSIS_CONFIG, AnalysisConfig, LensSpec, load_analysis_config
from analysis.lens_cosine import LensComparison, compare_lenses, layer_quantiles, shared_layers
from analysis.plots import group_ranks_figure, layer_summary_figure, rank_curves_figure
from analysis.report import (
    LAYER_HEADER, TRACKED_HEADER, all_group_stats, comparison_summary, extremes_text, group_summary, layer_rows,
    tracked_rows,
)
from analysis.tokens import (
    GROUP_ORDER, TrackedToken, dropped_common_words, token_texts, tokenless_words, tracked_tokens, vocab_ids,
    word_groups,
)
from evaluation.cli_common import load_items, write_json
from evaluation.config import EvalConfig
from jspace import band_for, jspace_config, load_lens, require_lens_of
from model.cli import add_profile_args, resolve_profile
from model.config import ModelProfile
from model.loading import freeze, load_model


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_profile_args(parser)
    parser.add_argument("--analysis_config", type=Path, default=DEFAULT_ANALYSIS_CONFIG,
                        help="analysis settings (lenses, comparisons, word groups, output folder)")
    return parser.parse_args(argv)


def check_lens_files(cfg: AnalysisConfig, profile: str) -> dict[str, dict | None]:
    """{lens name: provenance dict} via require_lens_of for every file lens (raises if a lens was not
    fitted on its named model); None for the prefit lens. Runs before the model loads."""
    return {name: None if spec.is_prefit else dataclasses.asdict(require_lens_of(spec.file, profile, spec.adapter))
            for name, spec in cfg.lenses.items()}


def lens_entry(spec: LensSpec, lens, provenance: dict | None, profile: ModelProfile) -> dict:
    """summary.json's record of one lens: where it came from, its provenance and its prompt count."""
    if spec.is_prefit:
        hub = dataclasses.asdict(profile.prefit_lens)
        return {"source": "prefit", "hub": hub, "n_prompts": lens.n_prompts, "provenance": None}
    return {"source": "file", "path": str(spec.file), "adapter": None if spec.adapter is None else str(spec.adapter),
            "n_prompts": lens.n_prompts, "provenance": provenance}


def load_groups(cfg: AnalysisConfig) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """(word groups in GROUP_ORDER, dropped common words with their dataset roles)."""
    items = load_items(cfg.bridge_dataset, EvalConfig())
    train_names = set(json.loads(cfg.split_file.read_text(encoding="utf-8"))[cfg.train_split])
    common = files.read_word_list(cfg.common_words_file)
    groups = word_groups(items, train_names, common)
    return {group: groups[group] for group in GROUP_ORDER}, dropped_common_words(common, items)


def run_comparisons(cfg: AnalysisConfig, lenses: dict, W_U, token_ids: list[int]) -> dict[str, LensComparison]:
    """compare_lenses for every configured comparison, over the layers both lenses have."""
    results = {}
    for name, (a, b) in cfg.comparisons.items():
        start = time.perf_counter()
        layers = shared_layers(lenses[a], lenses[b])
        results[name] = compare_lenses(lenses[a], lenses[b], W_U, token_ids, layers, cfg.chunk_tokens)
        print(f"{name}: {b} vs {a}, {len(layers)} layers x {len(token_ids)} tokens in "
              f"{time.perf_counter() - start:.1f} s")
    return results


def write_comparison(out: Path, cmp: LensComparison, texts: list[str], tracked: dict[int, TrackedToken],
                     title: str, n_extremes: int) -> None:
    """<out>/layer_NN.csv per layer, extremes.txt, comparison.pt and tracked.csv."""
    for row, layer in enumerate(cmp.layers):
        files.write_csv(out / f"layer_{layer:02d}.csv", LAYER_HEADER, layer_rows(cmp, row, texts, tracked))
    files.write_text(out / "extremes.txt", extremes_text(cmp, texts, n_extremes, title))
    files.save_comparison(cmp, out / "comparison.pt")
    files.write_csv(out / "tracked.csv", TRACKED_HEADER, tracked_rows(cmp, tracked, texts))


def build_summary(cfg, profile, band, lens_entries, results, stats, groups, tracked, tokenless, dropped) -> dict:
    """summary.json: lenses, band, per-comparison quantiles and group stats (`stats`: comparison ->
    all_group_stats), groups, dropped common words."""
    comparisons = {name: comparison_summary(cfg.comparisons[name], cmp, cfg.quantiles, stats[name])
                   for name, cmp in results.items()}
    return {"profile": profile.name, "band": band, "main": cfg.main, "control": cfg.control,
            "panels": list(cfg.panels), "n_tokens": len(results[cfg.main].token_ids), "lenses": lens_entries,
            "comparisons": comparisons, "groups": group_summary(groups, tracked, tokenless),
            "dropped_common_words": dropped}


def titled_panels(cfg: AnalysisConfig, values: dict) -> list[tuple]:
    """[(title, value)] of every panel, in cfg.panels order; `values` is keyed by comparison name."""
    return [(cfg.titles[name], values[name]) for name in cfg.panels]


def summary_figure(cfg: AnalysisConfig, results: dict[str, LensComparison], stats: dict[str, dict], band):
    """layer_summary.png's Figure: main in detail, the other panels as extra median lines (in panel
    order), the control in gray. (No return annotation: only analysis.plots imports matplotlib.)"""
    panel = {name: (cfg.titles[name], layer_quantiles(results[name], cfg.quantiles)) for name in cfg.panels}
    extras = [panel[name] for name in cfg.panels if name not in (cfg.main, cfg.control)]
    return layer_summary_figure(panel[cfg.main], stats[cfg.main], extras, panel[cfg.control], band, cfg.band_label)


def write_figures(cfg: AnalysisConfig, results: dict[str, LensComparison], stats: dict[str, dict], band) -> None:
    """rank_curves.png and group_ranks.png (one panel per cfg.panels entry) and layer_summary.png."""
    files.save_figure(rank_curves_figure(titled_panels(cfg, results)), cfg.out_dir / "rank_curves.png")
    files.save_figure(summary_figure(cfg, results, stats, band), cfg.out_dir / "layer_summary.png")
    ranks_fig = group_ranks_figure(titled_panels(cfg, stats), band, cfg.band_label)
    files.save_figure(ranks_fig, cfg.out_dir / "group_ranks.png")


def main(argv=None) -> None:
    args = parse_args(argv)
    cfg = load_analysis_config(args.analysis_config)
    run, profile = resolve_profile(args)
    provenance = check_lens_files(cfg, profile.name)
    lm = load_model(profile)
    freeze(lm)
    lenses = {name: load_lens(lm, None if spec.is_prefit else str(spec.file)) for name, spec in cfg.lenses.items()}
    band = band_for(lm, jspace_config(run))
    groups, dropped = load_groups(cfg)
    token_ids = vocab_ids(lm.tokenizer)
    texts = token_texts(lm.tokenizer, token_ids)
    tracked = tracked_tokens(lm.tokenizer, groups)
    results = run_comparisons(cfg, lenses, lm.unembedding_matrix, token_ids)
    for name, cmp in results.items():
        a, b = cfg.comparisons[name]
        title = f"{name}: cosine of each token's J-lens vector under lens {a} and lens {b}"
        write_comparison(cfg.out_dir / name, cmp, texts, tracked, title, cfg.n_extremes)
    stats = {name: all_group_stats(cmp, tracked, groups) for name, cmp in results.items()}
    entries = {name: lens_entry(spec, lenses[name], provenance[name], profile) for name, spec in cfg.lenses.items()}
    write_json(build_summary(cfg, profile, band, entries, results, stats, groups, tracked,
                             tokenless_words(lm.tokenizer, groups), dropped), cfg.out_dir / "summary.json")
    write_figures(cfg, results, stats, band)


if __name__ == "__main__":
    main()
