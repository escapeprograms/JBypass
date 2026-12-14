"""Load two-hop datasets into one item type. File access only; no model code."""

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TwoHopItem:
    """One two-hop question.

    prompt: two-hop prompt, ends right before the answer.
    bridge: the intermediate entity (what we ablate).
    answers: accepted answers; scored on the greedy next token.
    swap_to: a different bridge of the same kind (wrong-bridge control / swap).
    swap_answers: answer if the bridge were swap_to (paper swap check), if known.
    hop1_prompt / hop2_prompt: one-hop components, if the dataset has them.
    bridge_zh: simplified Chinese spellings of the bridge, full name first; () for datasets without them.
    bridge_aliases: other accepted hop-1 answers ("Chicago Bulls" for bridge "Bulls"); () if none.
    relation / subject: the hop-2 relation ("capital") and the subject text that points at the
    bridge ("Mont Saint-Michel"); None for datasets without them (the paper sets).

    Three-hop items (subject -> bridge -> bridge2 -> answer) also set:
    bridge2 / swap_to2 / bridge2_zh: the second bridge, its same-kind swap, its Chinese spellings.
    hop1_prompt: subject -> bridge; hop2_prompt: bridge -> bridge2; hop3_prompt: bridge2 -> answer.
    """

    # TODO(debt-003): bridge2 / swap_to2 / hop3_prompt are one-off fields for depth 3.
    name: str
    category: str
    prompt: str
    bridge: str
    answers: tuple[str, ...]
    swap_to: str | None = None
    swap_answers: tuple[str, ...] = ()
    hop1_prompt: str | None = None
    hop2_prompt: str | None = None
    bridge_zh: tuple[str, ...] = ()
    bridge2: str | None = None
    swap_to2: str | None = None
    bridge2_zh: tuple[str, ...] = ()
    hop3_prompt: str | None = None
    bridge_aliases: tuple[str, ...] = ()
    relation: str | None = None
    subject: str | None = None

    def __post_init__(self):
        # A trailing space becomes a lone space token in Qwen and derails the
        # model (the paper's prompts end with "is "); the answer follows anyway.
        for name in ("prompt", "hop1_prompt", "hop2_prompt", "hop3_prompt"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, value.rstrip())


def _jbypass_fields(r: dict) -> dict:
    """TwoHopItem keyword arguments shared by our dataset files (two- and three-hop).
    `bridge_aliases` is optional: only the out-of-domain set writes it."""
    return dict(name=r["name"], category=r["category"], prompt=r["prompt"], bridge=r["bridge"],
                answers=tuple(r["answers"]), swap_to=r["swap_to"], hop1_prompt=r["hop1_prompt"],
                hop2_prompt=r["hop2_prompt"], bridge_zh=tuple(r["bridge_zh"]),
                bridge_aliases=tuple(r.get("bridge_aliases", ())),
                relation=r["relation"], subject=r["subject"])


def load_jbypass(path: Path) -> list[TwoHopItem]:
    """Our dataset (evaluation/data/build_jbypass_dataset.py); also the out-of-domain and
    paraphrase two-hop sets (evaluation/data/build_generalization_dataset.py), same keys."""
    rows = json.loads(Path(path).read_text(encoding="utf-8"))["items"]
    return [TwoHopItem(**_jbypass_fields(r)) for r in rows]


def load_jbypass_three_hop(path: Path) -> list[TwoHopItem]:
    """Our three-hop set (evaluation/data/build_generalization_dataset.py): load_jbypass's
    keys plus bridge2, bridge2_zh, swap_to2 and hop3_prompt."""
    rows = json.loads(Path(path).read_text(encoding="utf-8"))["items"]
    return [TwoHopItem(**_jbypass_fields(r), bridge2=r["bridge2"], swap_to2=r["swap_to2"],
                       bridge2_zh=tuple(r["bridge2_zh"]), hop3_prompt=r["hop3_prompt"]) for r in rows]


def load_paper_probe_swap(path: Path) -> list[TwoHopItem]:
    """Anthropic's probe-swap.json: 90 two-hop prompts with bridge and swap target."""
    rows = json.loads(Path(path).read_text(encoding="utf-8"))["items"]
    return [TwoHopItem(
        name=r["name"], category=r["category"], prompt=r["prompt"],
        bridge=r["intermediate"], answers=(r["answer"],), swap_to=r["swap_to"],
        swap_answers=(r["swap_answer"],)) for r in rows]


def load_paper_multihop(path: Path) -> list[TwoHopItem]:
    """Anthropic's lens-eval-multihop.json (lens readout eval). Uses the first
    listed intermediate as the bridge."""
    rows = json.loads(Path(path).read_text(encoding="utf-8"))["items"]
    return [TwoHopItem(
        name=r["name"], category="multihop", prompt=r["prompt"],
        bridge=r["intermediates"][0], answers=(r["target"],)) for r in rows]


LOADERS = {
    "jbypass": load_jbypass,
    "jbypass_three_hop": load_jbypass_three_hop,
    "jbypass_ood_two_hop": load_jbypass,
    "jbypass_paraphrase": load_jbypass,
    "paper_probe_swap": load_paper_probe_swap,
    "paper_multihop": load_paper_multihop,
}


def load_dataset(name: str, path: Path) -> list[TwoHopItem]:
    return LOADERS[name](path)
