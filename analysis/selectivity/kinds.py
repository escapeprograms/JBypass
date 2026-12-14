"""What a token is to a bridge (its kind), and which tokens a condition ablates (their scores are
masked). No file access.

Kinds, in precedence order (a token keeps the first kind that claims it):
  bridge        the bridge's own single-token variants (jspace.token_variants)
  bridge_zh     single-token spellings (with and without a leading space) of the bridge's Chinese names
  bridge_answer any token of any spelling of any answer of the bridge's items (evaluation.selective.answer_ids)
  subject       tokens of the bridge's subject texts (with and without a leading space), and the
                case / space variants of each such token's text
  template      any other token of the bridge's prompts
  other_bridge  the variants of every other bridge in the dataset
Every other token is OTHER (not stored).
"""

from collections.abc import Callable, Iterable, Sequence

from torch import Tensor

from evaluation.selective import answer_ids
from jspace import token_variants
from jspace.vectors import single_token_ids

KIND_ORDER = ("bridge", "bridge_zh", "bridge_answer", "subject", "template", "other_bridge")
OTHER = "other"

# Which words a condition ablates for a bridge: condition -> bridge -> words. A condition missing
# here cannot be analysed (config.load_selectivity_config rejects it).
ABLATED_WORDS: dict[str, Callable[[str], tuple[str, ...]]] = {
    "none": lambda bridge: (),
    "bridge": lambda bridge: (bridge,),
}


def ablated_ids(tokenizer, condition: str, bridge: str) -> list[int]:
    """Token variants of every word `condition` ablates for `bridge` (their readout on the bridge's
    own prompts is zero by construction, so those scores are masked)."""
    return [i for word in ABLATED_WORDS[condition](bridge) for i in token_variants(tokenizer, word)]


def mask_scores(scores: Tensor, masked: Sequence[Sequence[int]]) -> Tensor:
    """A copy of scores [n_bridges, V] with masked[b]'s ids set to NaN in row b."""
    out = scores.clone()
    for b, ids in enumerate(masked):
        out[b, list(ids)] = float("nan")
    return out


def _text_tokens(tokenizer, texts: Iterable[str]) -> set[int]:
    """Every token of each text, tokenized as given (no special tokens)."""
    return {i for text in texts for i in tokenizer(text, add_special_tokens=False).input_ids}


def _subject_ids(tokenizer, subjects: Iterable[str]) -> set[int]:
    """Tokens of each subject with and without a leading space, plus the token_variants of each
    token's stripped text."""
    ids = _text_tokens(tokenizer, (s for subject in subjects for s in (subject, " " + subject)))
    words = {tokenizer.decode([i]).strip() for i in ids}
    return ids | {v for word in words if word for v in token_variants(tokenizer, word)}


def _kind_ids(tokenizer, bridge: str, items: Sequence) -> list[tuple[str, Iterable[int]]]:
    """(kind, ids) in KIND_ORDER for one bridge, from every dataset item."""
    own = [item for item in items if item.bridge == bridge]
    zh = [s for item in own for name in item.bridge_zh for s in (name, " " + name)]
    others = dict.fromkeys(item.bridge for item in items if item.bridge != bridge)
    return [
        ("bridge", token_variants(tokenizer, bridge)),
        ("bridge_zh", single_token_ids(tokenizer, zh)),
        ("bridge_answer", sorted(answer_ids(tokenizer, (a for item in own for a in item.answers)))),
        ("subject", sorted(_subject_ids(tokenizer, {item.subject for item in own if item.subject}))),
        ("template", sorted(_text_tokens(tokenizer, (item.prompt for item in own)))),
        ("other_bridge", [i for word in others for i in token_variants(tokenizer, word)]),
    ]


def token_kinds(tokenizer, bridge: str, items: Sequence) -> dict[int, str]:
    """{token id: kind} for one bridge given every dataset item; tokens of no kind are absent
    (kind_of gives them OTHER)."""
    kinds: dict[int, str] = {}
    for kind, ids in _kind_ids(tokenizer, bridge, items):
        for i in ids:
            kinds.setdefault(i, kind)
    return kinds


def kind_of(kinds: dict[int, str], token_id: int) -> str:
    """The token's kind, OTHER if it has none."""
    return kinds.get(token_id, OTHER)
