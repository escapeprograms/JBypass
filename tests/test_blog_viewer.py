"""blog export half, pure part (no model): run records and the viewer payload, on a hand-built SliceData."""

import jlens.vis
import numpy as np
import pytest

from blog.viewer_export import run_record, used_ids, viewer_glosses, viewer_meta, viewer_payload
from evaluation.data_loading import TwoHopItem
from viz.cedict import parse_cedict
from viz.run import RunResult

T, L, TOP_N = 5, 3, 4
VOCAB = {1: "的", 2: " Italy", 3: " Rome", 4: "意大利", 5: ",", 6: "Fact", 7: "\n", 8: " hello", 9: "こん"}
CEDICT = parse_cedict(["的 的 [de5] /of/", "意大利 意大利 [Yi4 da4 li4] /Italy/"])


def _item() -> TwoHopItem:
    return TwoHopItem(name="country-Italy-capital-ferrari", category="geo", prompt="Fact: Ferrari is in",
                      bridge="Italy", answers=("Rome",), swap_to="Ecuador", hop1_prompt=None, hop2_prompt=None,
                      bridge_zh=("意大利",))


def _result(condition: str = "bridge") -> RunResult:
    return RunResult(item=_item(), field="prompt", condition=condition, seed=0, prompt="Fact: Ferrari is in",
                     prompt_ids=(6, 5, 8, 1), response_ids=(3, 7), response_text=" Rome\n", answers=("Rome",),
                     correct=True, answer_index=0)


def _slice_data() -> jlens.vis.SliceData:
    """T=5 positions (4 prompt + 1 response), L=3 layers, top_n=4; top_ids[t, l, k] = a known pattern."""
    ids = np.array(list(VOCAB), dtype=np.int32)
    top_ids = np.stack([np.roll(ids, t + 2 * l)[:TOP_N] for t in range(T) for l in range(L)]).reshape(T, L, TOP_N)
    tracked = [2, 3, 4]
    ranks = np.arange(T * L * len(tracked), dtype=np.int32).reshape(T, L, len(tracked))
    context = [6, 5, 8, 1, 3]
    return jlens.vis.SliceData(
        seq_len=T, layers=[0, 1, 2], context_token_ids=context, context_token_strs=[VOCAB[t] for t in context],
        top_ids=top_ids, top_ranks=np.broadcast_to(np.arange(TOP_N, dtype=np.int32), (T, L, TOP_N)).copy(),
        tracked_token_ids=tracked, rank_tensor=ranks, vocab_fragment=dict(VOCAB), vocab_size=100,
        pinned_token_ids=tracked, ctx_offset=0)


def test_run_record_shapes_and_fields():
    record = run_record(_slice_data(), _result(), "exp2")
    assert len(record["top"]) == T * L * TOP_N
    assert record["tokens"] == [6, 5, 8, 1, 3] and record["n_prompt"] == 4 and record["layers"] == [0, 1, 2]
    assert [t["id"] for t in record["tracked"]] == [2, 3, 4]
    assert all(len(t["ranks"]) == T * L for t in record["tracked"])
    assert (record["example"], record["model"], record["condition"], record["field"]) == (
        "country-Italy-capital-ferrari", "exp2", "bridge", "prompt")
    assert record["bridge"] == "Italy" and record["bridge_zh"] == ["意大利"] and record["answers"] == ["Rome"]
    assert record["response"] == " Rome\n" and record["correct"] is True


def test_run_record_flattening_order():
    data = _slice_data()
    record = run_record(data, _result(), "M")
    t, l, k = 3, 2, 1
    assert record["top"][(t * L + l) * TOP_N + k] == data.top_ids[t, l, k]
    assert record["tracked"][1]["ranks"][t * L + l] == data.rank_tensor[t, l, 1]
    assert all(isinstance(v, int) for v in record["top"][:5])   # plain ints, JSON-ready


def test_run_record_swap_to_only_under_a_swap_condition():
    assert run_record(_slice_data(), _result("wrong_bridge"), "M")["swap_to"] == "Ecuador"
    assert run_record(_slice_data(), _result("bridge"), "M")["swap_to"] is None


def test_viewer_payload_vocab_covers_used_ids_and_glosses_only_foreign():
    records = [run_record(_slice_data(), _result(c), "M") for c in ("none", "bridge")]
    vocab = {**VOCAB, 99: "unused"}
    glosses = viewer_glosses(vocab, CEDICT)
    assert set(glosses) == {"1", "4", "9"}                   # 的, 意大利, こん: the foreign tokens only
    assert glosses["4"]["segments"][0]["entries"][0]["senses"] == ["Italy"]
    payload = viewer_payload(records, vocab, glosses, viewer_meta("qwen3-1.7b", [11, 12, 26], TOP_N, 100),
                             [{"key": "M", "label": "M"}], [{"key": "none", "label": "None"}])
    ids = used_ids(records)
    assert {int(k) for k in payload["vocab"]} == ids and "99" not in payload["vocab"]
    assert set(payload["glosses"]) <= {str(i) for i in ids}
    assert payload["meta"] == {"profile": "qwen3-1.7b", "band": [11, 26], "top_n": TOP_N, "vocab_size": 100}
    assert payload["runs"] == records


def test_viewer_payload_raises_on_missing_vocab():
    records = [run_record(_slice_data(), _result(), "M")]
    with pytest.raises(ValueError, match="vocab has no text"):
        viewer_payload(records, {1: "的"}, {}, viewer_meta("p", [0, 1], TOP_N, 100), [], [])


def test_viewer_glosses_off_without_dictionary():
    assert viewer_glosses(VOCAB, None) == {}
