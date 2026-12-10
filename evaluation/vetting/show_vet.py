"""Print the per-relation vetting table for a run_vet output (no model).

python -m evaluation.vetting.show_vet results/vetting/vet_M_round4.json [-v] [--keep_dropped]
Rows in the round's REVIEW_DROPS are left out unless --keep_dropped.
"""

import argparse
import json
from pathlib import Path

from evaluation.vetting.summary import format_outputs, format_summary, summarise
from evaluation.vetting.tables import load_round


def review_drops(round_name: str) -> frozenset:
    return getattr(load_round(round_name), "REVIEW_DROPS", frozenset())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", type=Path)
    p.add_argument("-v", "--verbose", action="store_true", help="also list every row's outputs")
    p.add_argument("--keep_dropped", action="store_true", help="include the round's REVIEW_DROPS rows")
    args = p.parse_args()
    run = json.loads(args.file.read_text(encoding="utf-8"))
    drop = frozenset() if args.keep_dropped else review_drops(run["round"])
    if drop:
        print(f"left out after review: {', '.join(sorted(drop))}")
    print(format_summary(summarise(run["records"], drop)))
    if args.verbose:
        print(format_outputs(run["records"], drop))


if __name__ == "__main__":
    main()
