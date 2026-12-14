"""CLI: the selective entity analysis. For each configured model, condition and position: which
J-lens tokens are more active on a bridge's prompts than on other bridges' prompts, with a
subject-shuffle chance check. `python -m analysis.run_selectivity`; settings in configs/selectivity.yaml.

Per run (<out_dir>/<model>/<condition>/<position>/): scores.pt, tokens.csv, summary.json, and for the
config's eval_set run selective_sets.json (evaluation.selective's per-item ranked lists)."""

import argparse
import gc
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

from analysis import files
from analysis.selectivity import files as score_files
from analysis.selectivity.collect import prompt_activations
from analysis.selectivity.config import DEFAULT_SELECTIVITY_CONFIG, RunKey, SelectivityConfig, load_selectivity_config
from analysis.selectivity.groups import ItemGroups, item_groups, movable_subjects
from analysis.selectivity.kinds import ablated_ids, mask_scores, token_kinds
from analysis.selectivity.report import (
    TOKENS_HEADER, kind_counts, own_token_rank, selective_aggregates, selective_ids, selective_lists, token_rows,
)
from analysis.selectivity.scores import (
    count_selective, null_thresholds, null_top_scores, selectivity_scores, usable_prompt_counts,
)
from evaluation.cli_common import load_frozen_jspace, load_items, write_json
from evaluation.config import EvalConfig
from evaluation.runner import readable_items
from evaluation.selective import SelectiveSets, write_selective_sets
from jspace import jspace_config, token_variants
from model.cli import add_profile_args, resolve_profile

LENS = "prefit"   # every model is read through its profile's prefit lens


@dataclass(frozen=True, eq=False)
class ModelInputs:
    """What every run of one model shares. used [n_bridges]: prompts in usable pairs (0 = not
    scored). kinds: scored bridge -> token kinds. train_bridges: bridges of the train split's items.
    bridge_tokens: the token variants of every bridge, left out of the chance check's shuffles."""
    model: str
    band: list[int]
    tokenizer: object
    items: list
    labelled: ItemGroups
    used: Tensor
    kinds: dict[str, dict[int, str]]
    train_bridges: set[str]
    bridge_tokens: list[int]

    @property
    def scored(self) -> list[int]:
        return torch.nonzero(self.used > 0).squeeze(1).tolist()


@dataclass(frozen=True, eq=False)
class RunScores:
    """scores [n_bridges, V] fp32 with the masked ids NaN; thresholds, counts [n_bridges];
    selective[b]: ids above b's threshold, best first; masked[b]: the ids masked for b;
    n_masked / n_nonfinite: masked and other non-finite entries of the scored bridges' rows."""
    scores: Tensor
    thresholds: Tensor
    counts: Tensor
    selective: list[list[int]]
    masked: list[list[int]]
    n_masked: int
    n_nonfinite: int


def train_bridges(cfg: SelectivityConfig, items) -> set[str]:
    """Bridges of the items in cfg.split_file's cfg.train_split."""
    names = set(files.read_json(cfg.split_file)[cfg.train_split])
    return {item.bridge for item in items if item.name in names}


def model_inputs(tokenizer, items, cfg: SelectivityConfig, model: str, band) -> ModelInputs:
    """Labels, usable prompt counts, token kinds of the scored bridges and the train bridges."""
    labelled = item_groups(items)
    used = usable_prompt_counts(labelled.groups, cfg.min_other_prompts)
    scored = torch.nonzero(used > 0).squeeze(1).tolist()
    kinds = {labelled.bridges[b]: token_kinds(tokenizer, labelled.bridges[b], items) for b in scored}
    bridge_tokens = sorted({i for name in labelled.bridges for i in token_variants(tokenizer, name)})
    return ModelInputs(model, list(band), tokenizer, list(items), labelled, used, kinds,
                       train_bridges(cfg, items), bridge_tokens)


def thresholds_of(x: Tensor, inputs: ModelInputs, cfg: SelectivityConfig) -> Tensor:
    """[n_bridges] chance thresholds from cfg.n_permutations subject shuffles, always seeded with
    cfg.seed so every run sees the same shuffles. Every bridge's own name tokens are left out of
    the shuffled scores (scores.null_top_scores): clean runs would otherwise get far higher
    thresholds than runs where the bridge is ablated, and the two could not be compared."""
    generator = torch.Generator().manual_seed(cfg.seed)
    null = null_top_scores(x, inputs.labelled.groups, cfg.n_permutations, cfg.null_top_m, cfg.min_other_prompts,
                           cfg.chunk_tokens, generator, inputs.bridge_tokens)
    return null_thresholds(null, cfg.null_tokens_per_bridge)


def score_run(x: Tensor, inputs: ModelInputs, cfg: SelectivityConfig, condition: str) -> RunScores:
    """Scores of x [n_items, V], the chance thresholds, the condition's masked ids set to NaN, and
    the selective tokens and counts."""
    start = time.perf_counter()
    raw = selectivity_scores(x, inputs.labelled.groups, cfg.min_other_prompts, cfg.chunk_tokens)
    print(f"  scores in {time.perf_counter() - start:.1f} s")
    start = time.perf_counter()
    thresholds = thresholds_of(x, inputs, cfg)
    print(f"  {cfg.n_permutations} shuffles in {time.perf_counter() - start:.1f} s")
    masked = [ablated_ids(inputs.tokenizer, condition, b) for b in inputs.labelled.bridges]
    scores = mask_scores(raw, masked)
    n_masked = sum(len(set(masked[b])) for b in inputs.scored)
    n_nonfinite = int((~scores[inputs.scored].isfinite()).sum()) - n_masked
    selective = [selective_ids(scores[b], float(thresholds[b])) for b in range(len(inputs.labelled.bridges))]
    return RunScores(scores, thresholds, count_selective(scores, thresholds), selective, masked, n_masked, n_nonfinite)


def scores_payload(key: RunKey, inputs: ModelInputs, run: RunScores) -> dict:
    """scores.pt: bridge names, fp16 scores, thresholds, selective counts and ids, which bridges were scored."""
    scored = torch.zeros(len(inputs.labelled.bridges), dtype=torch.bool)
    scored[inputs.scored] = True
    return {"model": key.model, "condition": key.condition, "position": key.position,
            "bridges": inputs.labelled.bridges, "scores": run.scores.half(), "thresholds": run.thresholds,
            "selective_counts": run.counts, "selective": run.selective, "scored": scored}


def bridge_entry(inputs: ModelInputs, run: RunScores, b: int, movable: Tensor) -> dict:
    """summary.json's record of one scored bridge; movable [n_subjects]: groups.movable_subjects."""
    groups, name = inputs.labelled.groups, inputs.labelled.bridges[b]
    own = sorted(set(groups.subject[groups.bridge == b].tolist()))
    rank = own_token_rank(run.scores[b], token_variants(inputs.tokenizer, name))
    return {"prompts_used": int(inputs.used[b]), "n_subjects": len(own),
            "subjects": [inputs.labelled.subjects[s][1] for s in own], "threshold": float(run.thresholds[b]),
            "n_selective": int(run.counts[b]), "own_token_rank": rank,
            "shuffle_can_move": bool(movable[own].any()), "n_movable_subjects": int(movable[own].sum()),
            "train_split": name in inputs.train_bridges}


def run_summary(key: RunKey, inputs: ModelInputs, run: RunScores, cfg: SelectivityConfig) -> dict:
    """summary.json of one run."""
    bridges = inputs.labelled.bridges
    reason = f"no cell has >= {cfg.min_other_prompts} prompts of other bridges"
    counts = {bridges[b]: int(run.counts[b]) for b in inputs.scored}
    movable = movable_subjects(inputs.labelled.groups)
    adapter = cfg.models[key.model]
    return {"model": key.model, "adapter": None if adapter is None else str(adapter), "condition": key.condition,
            "position": key.position, "lens": LENS, "band": inputs.band, "stats_file": str(cfg.stats_file),
            "dataset": cfg.dataset, "n_items": len(inputs.items), "config": _config_values(cfg),
            "bridges_scored": [bridges[b] for b in inputs.scored],
            "bridges_skipped": {name: reason for b, name in enumerate(bridges) if inputs.used[b] == 0},
            "per_bridge": {bridges[b]: bridge_entry(inputs, run, b, movable) for b in inputs.scored},
            "selective_count": selective_aggregates(counts, inputs.train_bridges),
            "selective_by_kind": kind_counts({bridges[b]: run.selective[b] for b in inputs.scored}, inputs.kinds),
            "n_masked_scores": run.n_masked, "n_nonfinite_scores": run.n_nonfinite,
            "n_bridge_tokens_left_out_of_shuffles": len(inputs.bridge_tokens)}


def _config_values(cfg: SelectivityConfig) -> dict:
    keys = ("split_file", "train_split", "min_other_prompts", "n_permutations", "null_top_m",
            "null_tokens_per_bridge", "n_top", "max_list", "chunk_tokens", "batch_size", "seed")
    values = {key: getattr(cfg, key) for key in keys}
    return {key: str(value) if isinstance(value, Path) else value for key, value in values.items()}


def write_run(folder: Path, key: RunKey, inputs: ModelInputs, run: RunScores, cfg: SelectivityConfig) -> None:
    """scores.pt, tokens.csv and summary.json of one run."""
    score_files.save_scores(scores_payload(key, inputs, run), folder / "scores.pt")
    rows = [row for b in inputs.scored
            for row in token_rows(inputs.labelled.bridges[b], run.scores[b], float(run.thresholds[b]), cfg.n_top,
                                  inputs.kinds[inputs.labelled.bridges[b]], inputs.tokenizer)]
    files.write_csv(folder / "tokens.csv", TOKENS_HEADER, rows)
    write_json(run_summary(key, inputs, run, cfg), folder / "summary.json")


def write_eval_sets(x: Tensor, folder: Path, key: RunKey, inputs: ModelInputs, run: RunScores,
                    cfg: SelectivityConfig) -> None:
    """selective_sets.json: per item, the max_list best ids of its bridge's other subjects."""
    ranked = selective_lists(x, inputs.labelled, inputs.scored, run.masked, cfg.min_other_prompts,
                             cfg.chunk_tokens, cfg.max_list)
    adapter = cfg.models[key.model]
    meta = {"model": key.model, "adapter": None if adapter is None else str(adapter), "condition": key.condition,
            "position": key.position, "dataset": cfg.dataset, "lens": LENS, "stats_file": str(cfg.stats_file),
            "min_other_prompts": cfg.min_other_prompts, "max_list": cfg.max_list, "hold_out": "subject",
            "n_items": len(inputs.items), "n_items_with_list": len(ranked)}
    write_selective_sets(SelectiveSets(ranked, meta), folder / "selective_sets.json")
    print(f"wrote {folder / 'selective_sets.json'} ({len(ranked)} of {len(inputs.items)} items have a list)")


def analyse_run(x: Tensor, key: RunKey, inputs: ModelInputs, cfg: SelectivityConfig) -> None:
    """Scores, chance check and outputs of one (model, condition, position) run."""
    print(f"{key.label}:")
    run = score_run(x, inputs, cfg, key.condition)
    folder = key.folder(cfg.out_dir)
    write_run(folder, key, inputs, run, cfg)
    if key == cfg.eval_set:
        start = time.perf_counter()
        write_eval_sets(x, folder, key, inputs, run, cfg)
        print(f"  eval lists in {time.perf_counter() - start:.1f} s")


def analyse_model(js, items, cfg: SelectivityConfig, model: str) -> None:
    """Every condition and position of one loaded model (js.readout_stats is the z ruler)."""
    if js.readout_stats is None:
        raise ValueError(f"model {model!r} has no readout statistics; check stats_file {cfg.stats_file}")
    inputs = model_inputs(js.lm.tokenizer, items, cfg, model, js.band)
    for condition in cfg.conditions:
        start = time.perf_counter()
        xs = prompt_activations(js, items, condition, cfg.positions, js.readout_stats, cfg.batch_size, cfg.seed)
        print(f"{model}/{condition}: {len(items)} prompts in {time.perf_counter() - start:.1f} s")
        for position in cfg.positions:
            analyse_run(xs.pop(position), RunKey(model, condition, position), inputs, cfg)


def run_model(cfg: SelectivityConfig, model: str, profile, jspace_cfg, limit: int | None) -> None:
    """Load one model (its adapter, the prefit lens, cfg.stats_file), then analyse_model."""
    start = time.perf_counter()
    adapter = cfg.models[model]
    js = load_frozen_jspace(profile, jspace_cfg, None if adapter is None else str(adapter), None, cfg.stats_file)
    items = readable_items(js, load_items(cfg.dataset, EvalConfig(), limit=limit))
    print(f"{model}: loaded in {time.perf_counter() - start:.1f} s, {len(items)} items")
    analyse_model(js, items, cfg, model)


def release_memory() -> None:
    """Free the previous model's memory before the next loads."""
    gc.collect()
    torch.cuda.empty_cache()


def selected_models(cfg: SelectivityConfig, only: str | None) -> list[str]:
    """The models named by --only (comma-separated), in config order; all when None."""
    if only is None:
        return list(cfg.models)
    names = [name.strip() for name in only.split(",")]
    unknown = [name for name in names if name not in cfg.models]
    if unknown:
        raise ValueError(f"--only names unknown models {unknown}; known: {list(cfg.models)}")
    return [name for name in cfg.models if name in names]


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_profile_args(parser)
    parser.add_argument("--selectivity_config", type=Path, default=DEFAULT_SELECTIVITY_CONFIG,
                        help="selectivity settings (models, conditions, positions, chance check, outputs)")
    parser.add_argument("--only", default=None, help="comma-separated model names to run (default: all)")
    parser.add_argument("--limit", type=int, default=None, help="first N dataset items only (quick runs)")
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    cfg = load_selectivity_config(args.selectivity_config)
    run, profile = resolve_profile(args)
    for model in selected_models(cfg, args.only):
        run_model(cfg, model, profile, jspace_config(run), args.limit)
        release_memory()


if __name__ == "__main__":
    main()
