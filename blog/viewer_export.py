"""The lite viewer's data (blog/data/viewer.json) from viewer runs: one record per run, then the payload
with the shared vocabulary, dictionary glosses and metadata. Pure: no model loading, no file access.

Payload shape (read by blog/static/viewer.js):

    {"meta": {"profile": str, "band": [first, last], "top_n": int, "vocab_size": int},
     "models": [{"key", "label"}], "conditions": [{"key", "label"}],
     "vocab": {"<token id>": "decoded text"},     # every id used in tokens / top / tracked
     "glosses": {"<token id>": {...}},            # viz.gloss.token_gloss shape, foreign tokens only
     "runs": [run_record(...), ...]}

Ranks are 0-based (0 = the top token), as in jlens.
"""

from collections.abc import Iterable, Sequence

from jlens.vis import SliceData

from viz.catalog import NEEDS_SWAP
from viz.cedict import Cedict
from viz.gloss import is_foreign, token_gloss
from viz.run import RunResult


def run_record(slice_data: SliceData, result: RunResult, model_key: str) -> dict:
    """One run: the question, the response and its verdict, and the readout grid. `top` is the top-n ids
    flattened in (position, layer, rank) order; each tracked token's `ranks` in (position, layer) order.
    `swap_to` is the wrong bridge only under a condition built from it (else None)."""
    item = result.item
    return {
        "example": item.name, "model": model_key, "condition": result.condition, "field": result.field,
        "prompt": result.prompt, "bridge": item.bridge, "bridge_zh": list(item.bridge_zh),
        "swap_to": item.swap_to if result.condition in NEEDS_SWAP else None,
        "answers": list(result.answers), "response": result.response_text, "correct": bool(result.correct),
        "n_prompt": len(result.prompt_ids),
        "layers": [int(layer) for layer in slice_data.layers],
        "tokens": [int(t) for t in slice_data.context_token_ids],
        "top": [int(t) for t in slice_data.top_ids.reshape(-1)],
        "tracked": _tracked(slice_data),
    }


def _tracked(slice_data: SliceData) -> list[dict]:
    ranks = slice_data.rank_tensor
    return [{"id": int(tid), "ranks": [int(r) for r in ranks[:, :, j].reshape(-1)]}
            for j, tid in enumerate(slice_data.tracked_token_ids)]


def used_ids(records: Iterable[dict]) -> set[int]:
    """Every token id the records show: positions, top ids and tracked ids."""
    ids: set[int] = set()
    for record in records:
        ids.update(record["tokens"], record["top"], (t["id"] for t in record["tracked"]))
    return ids


def viewer_glosses(vocab: dict[int, str], cedict: Cedict | None) -> dict[str, dict]:
    """Dictionary glosses of the foreign tokens in `vocab`, keyed by id as a string; {} when `cedict` is None."""
    if cedict is None:
        return {}
    return {str(tid): token_gloss(cedict, text) for tid, text in sorted(vocab.items()) if is_foreign(text)}


def viewer_meta(profile: str, band: Sequence[int], top_n: int, vocab_size: int) -> dict:
    """The payload's `meta`: the band as its [first, last] layers."""
    return {"profile": profile, "band": [int(band[0]), int(band[-1])], "top_n": int(top_n),
            "vocab_size": int(vocab_size)}


def viewer_payload(records: list[dict], vocab: dict[int, str], glosses: dict[str, dict], meta: dict,
                   models: list[dict], conditions: list[dict]) -> dict:
    """The whole viewer.json object. `vocab` is cut to the ids the records use; ValueError if one is missing."""
    # TODO(debt): plain id lists (~0.7 MB for 16 runs); with many questions, compact `top` (shared index, gzip)
    ids = used_ids(records)
    missing = sorted(ids - set(vocab))
    if missing:
        raise ValueError(f"vocab has no text for token ids {missing[:10]}")
    return {"meta": meta, "models": models, "conditions": conditions,
            "vocab": {str(t): vocab[t] for t in sorted(ids)},
            "glosses": {k: v for k, v in glosses.items() if int(k) in ids}, "runs": records}
