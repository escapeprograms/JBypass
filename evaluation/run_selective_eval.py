"""Selective entity ablation eval, on the prompt fields: none, bridge, bridge_shared (bridge +
the shared direction, the sweep's N = 0), and for each size N sel_<N> (bridge + shared +
top N selective tokens) and rand_sel_<N> (bridge + shared + N random word tokens). The shared
direction (selective.shared_direction: mean J-lens vector of EvalConfig.selective_shared_tokens
random word tokens, seed EvalConfig.seed) is computed once per run.
Items without a ranked list in --sets are dropped and listed. No solved-items filter.

python -m evaluation.run_selective_eval --adapter runs/mclamp --split_file results/splits_expanded.json --split test_unseen --sets results/analysis/selectivity/selective_sets.json --tag mclamp_selective
python -m evaluation.run_selective_eval --sets path/to/selective_sets.json --sizes 5 --limit 10

The output JSON has run_eval's keys, so `python -m evaluation.show_table` reprints it.
"""

import argparse
from pathlib import Path

from evaluation.cli_common import add_model_args, add_output_args, load_from_args, load_items, write_json
from evaluation.conditions import ALL_CONDITIONS
from evaluation.config import EvalConfig
from evaluation.runner import accuracy_table, conditions_in_table, evaluate, format_table, readable_items
from evaluation.selective import (
    SelectiveSets, check_lists_long_enough, items_with_sets, read_selective_sets, selective_builders,
    selective_conditions, shared_direction,
)


def parse_args(argv=None, cfg: EvalConfig = EvalConfig()) -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="jbypass", choices=sorted(cfg.datasets))
    p.add_argument("--split_file", default=None)
    p.add_argument("--split", default=None)
    p.add_argument("--sets", required=True, help="selective_sets.json from the selectivity analysis")
    p.add_argument("--sizes", default=",".join(map(str, cfg.selective_sizes)),
                   help="comma-separated numbers of selective tokens ablated on top of the bridge")
    p.add_argument("--fields", default=",".join(cfg.selective_fields))
    p.add_argument("--tag", default="selective")
    add_model_args(p)
    add_output_args(p, cfg)
    return p.parse_args(argv)


def parse_sizes(text: str) -> list[int]:
    return [int(s) for s in text.split(",")]


def load_eval_items(js, args, cfg: EvalConfig, sets: SelectiveSets) -> tuple[list, list[str]]:
    """Readable items of the dataset/split that have a ranked list, and the names dropped for lacking one."""
    items = readable_items(js, load_items(args.dataset, cfg, args.split_file, args.split, args.limit))
    kept, dropped = items_with_sets(items, sets)
    print(f"[{args.tag}] {args.dataset}: {len(kept)} items with a selective list, {len(dropped)} dropped "
          f"without one, band layers {js.band[0]}-{js.band[-1]}")
    return kept, dropped


def print_tables(table: dict, paper_table: dict, conditions) -> None:
    shown = conditions_in_table(table, conditions)
    print("exact match (primary):\n" + format_table(table, shown))
    print("next token (paper's metric):\n" + format_table(paper_table, shown))


def build_result(args, band, records: list[dict], sizes, fields, sets: SelectiveSets,
                 dropped: list[str], shared_tokens: int, shared_seed: int) -> dict:
    """run_eval's keys (show_table reads tag, dataset, split, adapter, records) plus the sweep's
    sizes, fields, the sets file and its meta, the items dropped for lacking a list, and the
    shared direction's token count and seed."""
    return {"tag": args.tag, "dataset": args.dataset, "split": args.split, "adapter": args.adapter,
            "band": band, "table": accuracy_table(records),
            "next_token_table": accuracy_table(records, key="next_token_correct"), "records": records,
            "sizes": list(sizes), "fields": list(fields), "sets_path": str(args.sets),
            "sets_meta": sets.meta, "dropped_items": dropped,
            "shared_tokens": shared_tokens, "shared_seed": shared_seed}


def output_path(args) -> Path:
    return Path(args.out_dir) / f"eval_{args.tag}_{args.dataset}_{args.split or 'all'}.json"


def main(argv=None):
    cfg = EvalConfig()
    args = parse_args(argv, cfg)
    sizes, fields = parse_sizes(args.sizes), args.fields.split(",")
    sets = read_selective_sets(args.sets)
    js = load_from_args(args)
    items, dropped = load_eval_items(js, args, cfg, sets)
    check_lists_long_enough(sets, js.lm.tokenizer, items, max(sizes), fields)

    shared = shared_direction(js, cfg.selective_shared_tokens, cfg.seed)
    conditions = selective_conditions(sizes)
    builders = {**ALL_CONDITIONS, **selective_builders(sets, sizes, fields, shared)}
    records = evaluate(js, items, conditions, fields, seed=cfg.seed, n_tokens=cfg.max_answer_tokens,
                       builders=builders)
    result = build_result(args, js.band, records, sizes, fields, sets, dropped,
                          cfg.selective_shared_tokens, cfg.seed)
    print_tables(result["table"], result["next_token_table"], conditions)
    write_json(result, output_path(args))


if __name__ == "__main__":
    main()
