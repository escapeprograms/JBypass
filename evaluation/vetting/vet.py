"""Score one candidate relation's probe items on a model (clean and ablated)."""

from evaluation.config import EvalConfig
from evaluation.runner import evaluate
from evaluation.vetting.relation import Relation, build_items


def vet_relation(js, rel: Relation, cfg: EvalConfig) -> list[dict]:
    """One runner record per (row, variant, condition), plus relation, variant, subject, the
    prompt text and its answers. Conditions per variant: cfg.vet_variant_conditions."""
    records = []
    for variant, items in build_items(rel).items():
        by_name = {it.name: (it, row) for it, row in zip(items, rel.rows)}
        recs = evaluate(js, items, cfg.vet_variant_conditions[variant], ["prompt"],
                        seed=cfg.seed, n_tokens=cfg.max_answer_tokens)
        for r in recs:
            item, row = by_name[r["name"]]
            r.update(relation=rel.key, variant=variant, subject=row.subject, text=item.prompt,
                     answers=list(item.answers))
        records += recs
    return records
