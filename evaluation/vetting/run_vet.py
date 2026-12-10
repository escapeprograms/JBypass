"""Vet one round's candidate relations on a model and write the records.

python -m evaluation.vetting.run_vet --round round4 [--only company_hq,team_city] [--tag M]
writes <out_dir>/vet_<tag>_<round>.json; summarise it with evaluation.vetting.show_vet.
"""

import argparse
import dataclasses
from pathlib import Path

from evaluation.cli_common import add_model_args, load_from_args, write_json
from evaluation.config import EvalConfig
from evaluation.vetting.tables import ROUNDS, load_round
from evaluation.vetting.vet import vet_relation


def parse_args(cfg: EvalConfig):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--round", required=True, choices=ROUNDS, help="table module in evaluation/vetting/tables")
    p.add_argument("--only", default=None, help="comma-separated relation keys (default: all in the round)")
    p.add_argument("--tag", default="M", help="model tag in the output file name")
    p.add_argument("--out_dir", type=Path, default=cfg.vet_out_dir, help=f"default {cfg.vet_out_dir}")
    add_model_args(p)  # --limit = first N rows of each relation
    return p.parse_args()


def chosen_relations(relations, only: str | None, limit: int | None):
    keys = set(only.split(",")) if only else {r.key for r in relations}
    unknown = keys - {r.key for r in relations}
    if unknown:
        raise ValueError(f"no such relations in this round: {sorted(unknown)}")
    return [dataclasses.replace(r, rows=r.rows[:limit]) for r in relations if r.key in keys]


def main():
    cfg = EvalConfig()
    args = parse_args(cfg)
    relations = chosen_relations(load_round(args.round).RELATIONS, args.only, args.limit)
    js = load_from_args(args)
    records = []
    for rel in relations:
        records += vet_relation(js, rel, cfg)
        print(f"done {rel.key} ({len(rel.rows)} rows)", flush=True)
    out = {"round": args.round, "tag": args.tag, "adapter": args.adapter, "band": js.band, "records": records}
    write_json(out, args.out_dir / f"vet_{args.tag}_{args.round}.json")


if __name__ == "__main__":
    main()
