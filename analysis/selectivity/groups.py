"""Labels of the dataset items for the selectivity scores: bridge, cell, subject and stratum
indices (scores.Groups) with the names behind them. No model, no files."""

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from analysis.selectivity.scores import Groups, subject_bridges


@dataclass(frozen=True, eq=False)
class ItemGroups:
    """groups: the labels, row i = items[i].
    bridges [n_bridges]: bridge names (first-seen order). cells [n_cells]: (category, relation).
    subjects [n_subjects]: (bridge, subject text). rows: {item name: row}."""
    groups: Groups
    bridges: list[str]
    cells: list[tuple[str, str]]
    subjects: list[tuple[str, str]]
    rows: dict[str, int]


def _index(keys: list) -> tuple[Tensor, list]:
    """(each key's index in first-seen order as a LongTensor, the distinct keys in that order)."""
    order = list(dict.fromkeys(keys))
    position = {key: i for i, key in enumerate(order)}
    return torch.tensor([position[key] for key in keys], dtype=torch.long), order


def _check_items(items: Sequence) -> None:
    """ValueError naming the items without a relation or subject, or repeated item names."""
    lacking = [item.name for item in items if item.relation is None or item.subject is None]
    if lacking:
        raise ValueError(f"items without a relation or subject cannot be grouped: {lacking}")
    names = [item.name for item in items]
    if len(set(names)) != len(names):
        raise ValueError("item names must be unique")


def _strata(items: Sequence, subject: Tensor, n_subjects: int) -> Tensor:
    """[n_subjects] stratum index: subjects share a stratum when they have the same category and
    the same set of relations. Raises ValueError if a subject's items have two categories."""
    categories: list[set[str]] = [set() for _ in range(n_subjects)]
    relations: list[set[str]] = [set() for _ in range(n_subjects)]
    for item, s in zip(items, subject.tolist()):
        categories[s].add(item.category)
        relations[s].add(item.relation)
    if any(len(c) != 1 for c in categories):
        raise ValueError("a subject's items have more than one category")
    stratum, _ = _index([(next(iter(c)), frozenset(r)) for c, r in zip(categories, relations)])
    return stratum


def item_groups(items: Sequence) -> ItemGroups:
    """Labels of the items: bridge = item.bridge; cell = (category, relation); subject = (bridge,
    subject text); stratum = (category, the relations the subject appears with). Raises ValueError
    for items without relation or subject (naming them) or with repeated names."""
    _check_items(items)
    bridge, bridges = _index([item.bridge for item in items])
    cell, cells = _index([(item.category, item.relation) for item in items])
    subject, subjects = _index([(item.bridge, item.subject) for item in items])
    stratum = _strata(items, subject, len(subjects))
    rows = {item.name: i for i, item in enumerate(items)}
    return ItemGroups(Groups(bridge, cell, subject, stratum), bridges, cells, subjects, rows)


def movable_subjects(groups: Groups) -> Tensor:
    """[n_subjects] bool: the subject's stratum holds a subject of another bridge, so the chance
    check's shuffle can give it another bridge."""
    owner = subject_bridges(groups)
    same_stratum = groups.stratum[:, None] == groups.stratum[None, :]
    return (same_stratum & (owner[:, None] != owner[None, :])).any(dim=1)
