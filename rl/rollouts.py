"""Rollouts: sample n completions of one item from the current policy under the item's
ablation, cut each at its stop point and score it.

Stop rule. A rollout ends at its first EOS, or at the first token after which the decoded
completion, with leading whitespace stripped, contains a newline. `evaluation.scoring.matches`
strips leading whitespace before taking the first line, so "\\n Paris" is correct in eval and
must not be cut before " Paris" here. The stopping token was sampled by the policy, so it is
kept (and scored by the loss); everything after it is dropped. The reward sees the kept tokens
decoded exactly as `greedy_continuation` decodes (special tokens included), so `matches` gives
the same result on it as on eval's uncut text.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch

from evaluation.conditions import interventions_for_item
from evaluation.data_loading import TwoHopItem
from evaluation.scoring import matches
from jspace import JSpace
from model.hooks import Intervention
from model.inference import IGNORE_INDEX, Encoded, encode, sampled_tokens
from model.loading import LanguageModel
from rl.config import RL_CONDITIONS

Reward = Callable[[str, TwoHopItem], bool]                         # (kept text, item) -> correct
ItemInterventions = Callable[[TwoHopItem], Sequence[Intervention]]  # item -> its ablation, built once


def exact_match(text: str, item: TwoHopItem) -> bool:
    """The eval metric: `matches` on the item's accepted answers."""
    return matches(text, item.answers)


@dataclass(frozen=True)
class RolloutGroup:
    """n rollouts of one item. Rows share the prompt, so nothing is padded."""
    item: TwoHopItem
    input_ids: torch.Tensor     # [n, prompt_length + L]: prompt, then the sampled tokens; L = longest kept rollout
    labels: torch.Tensor        # same shape: the kept tokens; IGNORE_INDEX on the prompt and after each row's stop
    prompt_length: int          # tokens of the prompt
    texts: tuple[str, ...]      # each row's kept tokens, decoded as eval decodes (what the reward saw)
    rewards: tuple[bool, ...]   # reward(texts[i], item)


def condition_interventions(js: JSpace, condition: str, seed: int) -> ItemInterventions:
    """item -> the condition's interventions, built once on the item's prompt with
    `interventions_for_item(js, item, condition, seed)` as in eval and SFT. Only RL_CONDITIONS,
    which ignore the token sequence, so the one list serves every decode step and the loss pass."""
    if condition not in RL_CONDITIONS:
        raise ValueError(f"condition {condition!r} is not one of {list(RL_CONDITIONS)}")

    def for_item(item: TwoHopItem) -> Sequence[Intervention]:
        return interventions_for_item(js, item, condition, seed)(encode(js.lm, [item.prompt]))
    return for_item


def kept_length(tokenizer, tokens: Sequence[int]) -> int:
    """How many of a rollout's tokens are kept: up to and including the first EOS, or the first
    token after which the decoded completion, leading whitespace stripped, contains a newline;
    all of them if neither happens."""
    tokens = list(tokens)
    for i, token in enumerate(tokens):
        if token == tokenizer.eos_token_id or "\n" in tokenizer.decode(tokens[: i + 1]).lstrip():
            return i + 1
    return len(tokens)


def sample_group(
    lm: LanguageModel,
    item: TwoHopItem,
    interventions: Sequence[Intervention],
    n: int,
    temperature: float,
    max_new_tokens: int,
    generator: torch.Generator,
    reward: Reward = exact_match,
) -> RolloutGroup:
    """n completions of item.prompt sampled at `temperature` (at most max_new_tokens each) with
    the same `interventions` at every step, drawn with `generator` (on the model's device), cut
    by the stop rule and scored by `reward`. No gradient."""
    prompt = encode(lm, [item.prompt])
    enc = Encoded(prompt.input_ids.repeat(n, 1), prompt.attention_mask.repeat(n, 1))
    tokens = sampled_tokens(lm, enc, max_new_tokens, lambda _: interventions, temperature, generator)
    return group_from_tokens(lm, item, prompt.input_ids[0], tokens, reward)


def group_from_tokens(
    lm: LanguageModel, item: TwoHopItem, prompt_ids: torch.Tensor, tokens: torch.Tensor,
    reward: Reward = exact_match,
) -> RolloutGroup:
    """The RolloutGroup of given completions: prompt_ids [prompt_length], tokens [n, n_new]
    (sampled; may run past the stop). Columns past the longest kept rollout are dropped."""
    rows = tokens.tolist()
    kept = [kept_length(lm.tokenizer, row) for row in rows]
    texts = tuple(lm.tokenizer.decode(row[:k]) for row, k in zip(rows, kept))
    width, n, p = max(kept), len(rows), len(prompt_ids)
    input_ids = torch.cat([prompt_ids.to(tokens.device).expand(n, -1), tokens[:, :width]], dim=1)
    after_stop = torch.arange(width, device=tokens.device)[None] >= torch.tensor(kept, device=tokens.device)[:, None]
    labels = input_ids.clone()
    labels[:, :p] = IGNORE_INDEX
    labels[:, p:] = labels[:, p:].masked_fill(after_stop, IGNORE_INDEX)
    return RolloutGroup(item, input_ids, labels, p, texts, tuple(bool(reward(t, item)) for t in texts))
