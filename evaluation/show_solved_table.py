"""Like show_table, but keep only the items a reference result answers on every prompt type
with no ablation (condition `none`). Use it to compare models run with --all_items on the
same item set, e.g. on the items base M solves:

python -m evaluation.show_solved_table results/generalization/eval_M_jbypass_three_hop_all.json "results/generalization/eval_*_jbypass_three_hop_all.json"

--by_category also prints one table per category (the item-name prefix, e.g. `city-...`, `team-...`).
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


def category_of(name: str) -> str:
    """An item's category: the prefix of its name (`{category}-{bridge}-...` in our datasets)."""
    return name.split("-", 1)[0]


def split_by_category(names: set[str]) -> dict[str, set[str]]:
    """names grouped by category_of, categories in sorted order."""
    groups: dict[str, set[str]] = {}
    for name in sorted(names):
        groups.setdefault(category_of(name), set()).add(name)
    return groups


def category_report(paths, names: set[str]) -> str:
    """Every file's tables, once per category of `names`."""
    blocks = []
    for category, group in split_by_category(names).items():
        blocks.append(f"===== category {category}: {len(group)} items")
        blocks += [describe(path, restrict(load_result(path), group)) for path in paths]
    return "\n\n".join(blocks)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("reference", help="result file whose clean-solved items define the item set")
    p.add_argument("files", nargs="+", help="result files or glob patterns (expanded here, quote them)")
    p.add_argument("--by_category", action="store_true", help="also print one table per item category")
    args = p.parse_args()
    names = solved_names(load_result(args.reference))
    paths = expand(args.files)
    print(f"{len(names)} items solved clean on every prompt type by {args.reference}\n")
    print("\n\n".join(describe(path, restrict(load_result(path), names)) for path in paths))
    if args.by_category:
        print("\n\n" + category_report(paths, names))


if __name__ == "__main__":
    main()
