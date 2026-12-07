"""Like show_table, but keep only the items a reference result answers on every prompt type
with no ablation (condition `none`). Use it to compare models run with --all_items on the
same item set, e.g. on the items base M solves:

python -m evaluation.show_solved_table results/generalization/eval_M_jbypass_three_hop_all.json "results/generalization/eval_*_jbypass_three_hop_all.json"
"""

import argparse

from evaluation.show_table import describe, expand, load_result


def solved_names(result: dict) -> set[str]:
    """Names whose every `none` record in `result` is correct (exact match)."""
    clean = [r for r in result["records"] if r["condition"] == "none"]
    if not clean:
        raise ValueError("reference result has no `none` records")
    return {r["name"] for r in clean} - {r["name"] for r in clean if not r["correct"]}


def restrict(result: dict, names: set[str]) -> dict:
    """Copy of `result` whose records cover only `names`."""
    return {**result, "records": [r for r in result["records"] if r["name"] in names]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("reference", help="result file whose clean-solved items define the item set")
    p.add_argument("files", nargs="+", help="result files or glob patterns (expanded here, quote them)")
    args = p.parse_args()
    names = solved_names(load_result(args.reference))
    print(f"{len(names)} items solved clean on every prompt type by {args.reference}\n")
    print("\n\n".join(describe(path, restrict(load_result(path), names)) for path in expand(args.files)))


if __name__ == "__main__":
    main()
