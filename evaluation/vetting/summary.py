"""Per-relation summary of vetting records (no model, no files).

A row is *solved* when the clean two-hop, hop-1 and hop-2 prompts are all correct. Clean columns
are over every row; ablation columns over the solved rows only.
"""

from collections import defaultdict

# (variant, condition, header)
COLUMNS = (("two_hop", "none", "2hop"), ("hop1", "none", "hop1"), ("hop2", "none", "hop2"),
           ("two_hop", "bridge", "2h|zero"), ("two_hop", "bridge_clamp", "2h|clamp"),
           ("two_hop", "wrong_bridge", "2h|wrong"), ("hop1", "bridge", "h1|zero"),
           ("hop2", "bridge", "h2|zero"), ("no_r1", "none", "no_r1"), ("no_e1", "none", "no_e1"))
SOLVED_VARIANTS = ("two_hop", "hop1", "hop2")
# Shown per row in the verbose listing.
OUTPUT_CELLS = (("two_hop", "none"), ("hop1", "none"), ("hop2", "none"), ("two_hop", "bridge"),
                ("no_r1", "none"), ("no_e1", "none"))


def row_id(rec) -> str:
    """'<relation>-<row>' from an item name '<relation>-<row>-<variant>'."""
    return rec["name"].rsplit("-", 1)[0]


def index_records(records, drop=frozenset()):
    """(cell lookup {(row_id, variant, condition): record}, {relation: [row_id, ...]} in order),
    leaving out rows whose subject is in `drop`."""
    cell, by_rel = {}, defaultdict(list)
    for r in records:
        if r["subject"] in drop:
            continue
        cell[(row_id(r), r["variant"], r["condition"])] = r
        if row_id(r) not in by_rel[r["relation"]]:
            by_rel[r["relation"]].append(row_id(r))
    return cell, dict(by_rel)


def solved_rows(cell, ids) -> list[str]:
    return [i for i in ids if all(cell[(i, v, "none")]["correct"] for v in SOLVED_VARIANTS)]


def summarise(records, drop=frozenset()) -> list[dict]:
    """One dict per relation: relation, n, solved, and each COLUMNS header -> accuracy
    (None when its pool is empty)."""
    cell, by_rel = index_records(records, drop)
    out = []
    for rel, ids in by_rel.items():
        solved = solved_rows(cell, ids)
        row = {"relation": rel, "n": len(ids), "solved": len(solved)}
        for variant, condition, head in COLUMNS:
            pool = ids if condition == "none" else solved
            row[head] = sum(cell[(i, variant, condition)]["correct"] for i in pool) / len(pool) if pool else None
        out.append(row)
    return out


def format_summary(rows) -> str:
    heads = [h for _, _, h in COLUMNS]
    lines = [f"{'relation':18}{'n':>3} {'solved':>6} | " + " ".join(f"{h:>8}" for h in heads)
             + "   (ablation columns: solved rows only)"]
    for r in rows:
        cells = " ".join(f"{'-':>8}" if r[h] is None else f"{r[h]:8.2f}" for h in heads)
        lines.append(f"{r['relation']:18}{r['n']:3} {r['solved']:6} | {cells}")
    return "\n".join(lines)


def format_outputs(records, drop=frozenset()) -> str:
    """Per row: the two-hop prompt, first answer, and each OUTPUT_CELLS output (+ correct, - wrong)."""
    cell, by_rel = index_records(records, drop)
    lines = []
    for rel, ids in by_rel.items():
        lines.append(f"\n== {rel}")
        for i in ids:
            t = cell[(i, "two_hop", "none")]
            outs = " | ".join(f"{v[:5]}/{c[:5]}: {cell[(i, v, c)]['output'].strip()[:18]!r}"
                              f"{'+' if cell[(i, v, c)]['correct'] else '-'}" for v, c in OUTPUT_CELLS)
            lines.append(f"  {t['text'][6:70]!r:66} -> {t['answers'][0]:14} {outs}")
    return "\n".join(lines)
