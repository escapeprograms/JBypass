"""Relation vetting (evaluation/vetting): probe items from the tables, and the summary. No model."""

import pytest

from evaluation.config import EvalConfig
from evaluation.vetting.relation import VARIANTS, Relation, Row, build_items, num, swaps
from evaluation.vetting.run_vet import chosen_relations
from evaluation.vetting.summary import summarise
from evaluation.vetting.tables import ROUNDS, load_round

REL = Relation(
    "toy", "Fact: The capital of the place {s} is in is", "Fact: {S} is in", "Fact: The capital of {p} is",
    "Fact: The capital of {e} is", "Fact: The capital is",
    (("the big tower", "the tower", "Paris", ["Paris"], ["Paris", "Paris city"]),
     ("the old wall", "the wall", "Paris", ["Paris"], ["Paris"]),
     ("the red bridge", "the bridge", "Rome", ["Rome"], ["Rome"], "the city of Rome")))


def test_rows_are_coerced_to_row_and_phrase_defaults_to_none():
    assert all(isinstance(r, Row) for r in REL.rows)
    assert REL.rows[0].phrase is None and REL.rows[2].phrase == "the city of Rome"


def test_swaps_pick_the_next_different_bridge_cyclically():
    assert swaps(REL.rows) == ["Rome", "Rome", "Paris"]


def test_build_items_gives_every_variant_with_its_answers():
    items = build_items(REL)
    assert set(items) == set(VARIANTS) and all(len(v) == 3 for v in items.values())
    first = {v: items[v][0] for v in VARIANTS}
    assert first["two_hop"].prompt == "Fact: The capital of the place the big tower is in is"
    assert first["hop1"].prompt == "Fact: The big tower is in"
    assert first["hop1"].answers == ("Paris", "Paris city")
    assert first["no_r1"].prompt == "Fact: The capital of the tower is"
    assert all(first[v].answers == ("Paris",) for v in VARIANTS if v != "hop1")
    assert items["hop2"][2].prompt == "Fact: The capital of the city of Rome is"
    assert items["hop2"][0].prompt == "Fact: The capital of Paris is"
    assert items["two_hop"][1].name == "toy-01-two_hop" and items["two_hop"][1].swap_to == "Rome"


def test_num_gives_digits_and_word():
    assert num("12") == ["12", "twelve"]


@pytest.mark.parametrize("name", ROUNDS)
def test_every_round_table_builds(name):
    for rel in load_round(name).RELATIONS:
        items = build_items(rel)
        assert all(it.answers for v in items.values() for it in v), rel.key
        assert len({r.bridge for r in rel.rows}) >= 2, rel.key  # a wrong bridge exists


def test_round4_review_drops_name_real_subjects():
    mod = load_round("round4")
    subjects = {r.subject for rel in mod.RELATIONS for r in rel.rows}
    assert mod.REVIEW_DROPS <= subjects


def test_unknown_round_and_relation_are_errors():
    with pytest.raises(ValueError):
        load_round("round9")
    with pytest.raises(ValueError):
        chosen_relations([REL], "nope", None)


def test_chosen_relations_applies_only_and_limit():
    (rel,) = chosen_relations([REL], "toy", 2)
    assert len(rel.rows) == 2


def test_vet_conditions_cover_every_variant():
    assert set(EvalConfig().vet_variant_conditions) == set(VARIANTS)


def _rec(row, subject, variant, condition, correct):
    return {"name": f"toy-{row:02d}-{variant}", "relation": "toy", "subject": subject,
            "variant": variant, "condition": condition, "correct": correct}


def _records(row, subject, clean_two_hop, zero):
    out = [_rec(row, subject, "two_hop", "none", clean_two_hop), _rec(row, subject, "two_hop", "bridge", zero)]
    out += [_rec(row, subject, v, "none", True) for v in ("hop1", "hop2", "no_r1", "no_e1")]
    out += [_rec(row, subject, "two_hop", c, True) for c in ("bridge_clamp", "wrong_bridge")]
    out += [_rec(row, subject, v, "bridge", False) for v in ("hop1", "hop2")]
    return out


def test_summary_scores_ablations_on_solved_rows_and_skips_drops():
    recs = _records(0, "a", True, True) + _records(1, "b", False, False) + _records(2, "c", True, False)
    (row,) = summarise(recs)
    assert (row["n"], row["solved"]) == (3, 2)
    assert row["2hop"] == pytest.approx(2 / 3)    # clean: every row
    assert row["2h|zero"] == pytest.approx(1 / 2)  # ablated: solved rows (a, c) only
    (row,) = summarise(recs, drop=frozenset({"a"}))
    assert (row["n"], row["solved"], row["2h|zero"]) == (2, 1, 0.0)


def test_summary_marks_empty_ablation_pools_none():
    (row,) = summarise(_records(0, "a", False, False))
    assert row["solved"] == 0 and row["2h|zero"] is None
