"""Which tokens are compared and how they are shown: vocabulary ids, readable token text, and the
tracked word groups with their token ids. No file access (the common-word list comes in as strings)."""

import unicodedata
from dataclasses import dataclass

from jspace import token_variants

TRAIN_BRIDGE = "train_bridge"     # bridges of the items the adapter trained on (the words clamped)
OTHER_BRIDGE = "other_bridge"     # bridges of every other dataset item
COMMON_WORD = "common_word"       # everyday words the dataset never uses
GROUP_ORDER = (TRAIN_BRIDGE, OTHER_BRIDGE, COMMON_WORD)   # precedence: a token keeps its earliest group

# Characters made visible so every token prints on one readable line.
VISIBLE = {" ": "␣", "\n": "\\n", "\t": "\\t", "\r": "\\r"}


@dataclass(frozen=True)
class TrackedToken:
    role: str        # group name
    word: str        # the group's word this token spells


def vocab_ids(tokenizer) -> list[int]:
    """Every real token id, range(len(tokenizer)); W_U's extra padding rows are left out."""
    return list(range(len(tokenizer)))


def visible_text(text: str) -> str:
    """`text` with spaces as ␣, \\n \\t \\r escaped, and any other control, format or separator
    character as \\u{XXXX}, so it is readable and one line."""
    return "".join(VISIBLE.get(ch) or _escaped_if_invisible(ch) for ch in text)


def _escaped_if_invisible(ch: str) -> str:
    return f"\\u{{{ord(ch):04X}}}" if unicodedata.category(ch)[0] in "CZ" else ch


def token_texts(tokenizer, ids: list[int]) -> list[str]:
    """Each id decoded on its own (no clean-up of tokenization spaces), made visible."""
    return [visible_text(tokenizer.decode([i], clean_up_tokenization_spaces=False)) for i in ids]


def dataset_word_roles(items) -> dict[str, list[str]]:
    """{lower-cased word: sorted roles} for every bridge, swap_to and answer of the items."""
    roles: dict[str, set[str]] = {}
    for item in items:
        named = [("bridge", item.bridge), ("swap_to", item.swap_to)] + [("answer", a) for a in item.answers]
        for role, word in named:
            if word is not None:
                roles.setdefault(word.lower(), set()).add(role)
    return {word: sorted(r) for word, r in roles.items()}


def dropped_common_words(common_words: list[str], items) -> dict[str, list[str]]:
    """{common word: the dataset roles it has} for each common word the dataset uses (case-insensitive)."""
    used = dataset_word_roles(items)
    return {word: used[word.lower()] for word in common_words if word.lower() in used}


def word_groups(items, train_names: set[str], common_words: list[str]) -> dict[str, list[str]]:
    """{TRAIN_BRIDGE, OTHER_BRIDGE, COMMON_WORD: words}, each unique in first-seen order.
    other_bridge leaves out train bridges; common_word leaves out every word the dataset uses as a
    bridge, swap word or answer (dropped_common_words)."""
    train = _unique(item.bridge for item in items if item.name in train_names)
    other = [word for word in _unique(item.bridge for item in items) if word not in set(train)]
    dropped = dropped_common_words(common_words, items)
    common = [word for word in _unique(common_words) if word not in dropped]
    return {TRAIN_BRIDGE: train, OTHER_BRIDGE: other, COMMON_WORD: common}


def _unique(words) -> list[str]:
    return list(dict.fromkeys(words))


def tracked_tokens(tokenizer, groups: dict[str, list[str]]) -> dict[int, TrackedToken]:
    """{token id: TrackedToken} for every single-token spelling (jspace.token_variants) of every
    group word. Groups are visited in dict order and words in list order; a token already taken
    keeps its first group and word."""
    tracked: dict[int, TrackedToken] = {}
    for role, words in groups.items():
        for word in words:
            for token_id in token_variants(tokenizer, word):
                tracked.setdefault(token_id, TrackedToken(role, word))
    return tracked


def tokenless_words(tokenizer, groups: dict[str, list[str]]) -> dict[str, list[str]]:
    """{group: its words with no single-token spelling} (they contribute no tokens)."""
    return {role: [w for w in words if not token_variants(tokenizer, w)] for role, words in groups.items()}


def ids_of_role(tracked: dict[int, TrackedToken], role: str) -> list[int]:
    """Token ids tracked under `role`, in tracked order."""
    return [token_id for token_id, tok in tracked.items() if tok.role == role]
