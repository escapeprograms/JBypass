"""Run items x prompt types x ablation conditions and summarize accuracy."""

from collections import defaultdict
from collections.abc import Mapping

from evaluation.conditions import ALL_CONDITIONS, Builder, applicable_conditions, interventions_for_item
from evaluation.scoring import answer_token_ids, greedy_continuation, matches
from jspace import token_variants


def field_answers(item, field: str) -> tuple[str, ...]:
    """hop1's answer is the bridge itself (or one of its aliases); on a three-hop item hop2's answer is bridge2;
    every other prompt (prompt, hop2 of a two-hop item, hop3) is answered by item.answers."""
    return _bridge_answers(item).get(field, item.answers)


def _bridge_answers(item) -> dict[str, tuple[str, ...]]:
    """{prompt field: accepted answers} for the fields whose answer is a bridge: hop 1 accepts the
    bridge or one of its aliases."""
    # TODO(debt-003): hop k -> bridge k, written out for depth 3 only.
    by_field = {"hop1_prompt": (item.bridge, *item.bridge_aliases)}
    if item.bridge2 is not None:
        by_field["hop2_prompt"] = (item.bridge2,)
    return by_field


def readable_items(js, items):
    """Drop items whose bridge (or swap_to, bridge2, swap_to2) has no single-token spelling."""
    return tokenizer_readable_items(js.lm.tokenizer, items)


def tokenizer_readable_items(tokenizer, items):
    """readable_items with only a tokenizer (no model needed). Fields that are None pass."""
    def ok(word):
        return word is None or bool(token_variants(tokenizer, word))
    return [it for it in items if all(ok(w) for w in (it.bridge, it.swap_to, it.bridge2, it.swap_to2))]


def score_one(js, item, field: str, condition: str, seed: int, n_tokens: int,
              builders: Mapping[str, Builder] = ALL_CONDITIONS) -> dict:
    """correct: exact match of the greedy continuation (primary metric).
    next_token_correct: the paper's stricter first-token metric.
    builders: where `condition` is looked up (default: the registered conditions)."""
    prompt = getattr(item, field)
    answers = field_answers(item, field)
    interventions_for = interventions_for_item(js, item, condition, seed, builders)
    continuation, first = greedy_continuation(js.lm, prompt, interventions_for, n_tokens)
    return {"name": item.name, "field": field, "condition": condition,
            "correct": matches(continuation, answers),
            "next_token_correct": first in answer_token_ids(js.lm.tokenizer, answers),
            "output": continuation}


def evaluate(js, items, conditions, fields, seed: int = 0, n_tokens: int = 5,
             builders: Mapping[str, Builder] = ALL_CONDITIONS) -> list[dict]:
    """One record per (item, field, condition). Fields an item lacks are skipped, and so are
    conditions it lacks (bridge2 conditions on a two-hop item; conditions.applicable_conditions).
    builders: name -> builder for every condition run (default: the registered conditions; a
    caller with run-time conditions passes them merged in, e.g. run_selective_eval)."""
    records = []
    for item in items:
        for field in fields:
            if getattr(item, field) is None:
                continue
            for condition in applicable_conditions(item, conditions):
                records.append(score_one(js, item, field, condition, seed, n_tokens, builders))
    return records


def solved_items(js, items, fields, n_tokens: int = 5) -> list:
    """Items the clean model answers correctly on every available field."""
    records = evaluate(js, items, ["none"], fields, n_tokens=n_tokens)
    failed = {r["name"] for r in records if not r["correct"]}
    return [it for it in items if it.name not in failed]


def accuracy_table(records, key: str = "correct") -> dict:
    """{field: {condition: (accuracy, n)}}. key: 'correct' or 'next_token_correct'."""
    hits = defaultdict(lambda: defaultdict(list))
    for r in records:
        hits[r["field"]][r["condition"]].append(r[key])
    return {f: {c: (sum(v) / len(v), len(v)) for c, v in by_c.items()} for f, by_c in hits.items()}


def conditions_in_table(table: dict, conditions) -> list[str]:
    """The conditions (in the given order) that have at least one cell in the table."""
    present = {c for by_c in table.values() for c in by_c}
    return [c for c in conditions if c in present]


# TODO(debt): fixed 14-char columns; names longer than 13 (wrong_bridge_clamp, the bridge2 ones)
# push their header out of line with the cells. Size each column to its name.
def format_table(table: dict, conditions) -> str:
    lines = [f"{'prompt type':14s}" + "".join(f"{c:>14s}" for c in conditions)]
    for field, by_c in table.items():
        cells = [f"{by_c[c][0]:14.2f}" if c in by_c else f"{'-':>14s}" for c in conditions]
        lines.append(f"{field:14s}" + "".join(cells))
    return "\n".join(lines)
