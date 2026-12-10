"""Candidate two-hop relations for vetting, and the probe items built from them (no model code).

A Relation has one template per prompt variant and hand-checked rows:
  two_hop  the two-hop question            hop1  subject -> bridge     hop2  bridge -> answer
  no_r1    r2 applied straight to e1 (Hopping Too Late's "direct correlation" probe)
  no_e1    r2 with the subject removed (answer prior / popularity probe)
Template slots: {s} subject phrase, {S} capitalised, {e} / {E} the e1 noun for no_r1,
{b} the bridge, {p} how hop 2 names the bridge (the bridge itself unless the row gives a phrase).
"""

from collections import defaultdict
from dataclasses import dataclass
from typing import NamedTuple

from evaluation.data_loading import TwoHopItem

VARIANTS = ("two_hop", "hop1", "hop2", "no_r1", "no_e1")

NUM_WORD = {"1": "one", "2": "two", "3": "three", "4": "four", "5": "five", "6": "six", "7": "seven",
            "8": "eight", "9": "nine", "10": "ten", "11": "eleven", "12": "twelve"}


class Row(NamedTuple):
    """subject, e1 noun (no_r1 probe), bridge (single token), answers, hop-1 answers, hop-2 phrase."""
    subject: str
    e1: str
    bridge: str
    answers: tuple
    hop1_answers: tuple
    phrase: str | None = None


@dataclass(frozen=True)
class Relation:
    key: str
    prompt: str
    hop1: str
    hop2: str
    no_r1: str
    no_e1: str
    rows: tuple  # Row, or a plain tuple in Row's field order (coerced)

    def __post_init__(self):
        object.__setattr__(self, "rows", tuple(Row(*r) for r in self.rows))


def num(n: str) -> list[str]:
    """A month / count answer as digits and as a word: num("3") -> ["3", "three"]."""
    return [n, NUM_WORD[n]]


def cap(s: str) -> str:
    return s[0].upper() + s[1:]


def swaps(rows) -> list[str]:
    """For each row, the next row's bridge that differs from its own (cyclic): the wrong bridge."""
    bridges = [r.bridge for r in rows]
    out = []
    for i, b in enumerate(bridges):
        j = (i + 1) % len(bridges)
        while bridges[j] == b:
            j = (j + 1) % len(bridges)
        out.append(bridges[j])
    return out


def variant_prompts(rel: Relation, row: Row) -> dict[str, str]:
    """variant -> the row's prompt for it."""
    s, e = row.subject, row.e1
    fill = dict(s=s, S=cap(s), e=e, E=cap(e), b=row.bridge, p=row.phrase or row.bridge)
    templates = dict(two_hop=rel.prompt, hop1=rel.hop1, hop2=rel.hop2, no_r1=rel.no_r1, no_e1=rel.no_e1)
    return {v: templates[v].format(**fill) for v in VARIANTS}


def build_items(rel: Relation) -> dict[str, list[TwoHopItem]]:
    """variant -> one item per row, the variant's text as `prompt`. hop1 is scored on the row's
    hop-1 answers, every other variant on its answers. Item names: <relation>-<row:02d>-<variant>."""
    by_variant = defaultdict(list)
    for i, (row, swap) in enumerate(zip(rel.rows, swaps(rel.rows))):
        for variant, prompt in variant_prompts(rel, row).items():
            answers = row.hop1_answers if variant == "hop1" else row.answers
            by_variant[variant].append(TwoHopItem(
                name=f"{rel.key}-{i:02d}-{variant}", category=rel.key, prompt=prompt,
                bridge=row.bridge, answers=tuple(answers), swap_to=swap))
    return dict(by_variant)
