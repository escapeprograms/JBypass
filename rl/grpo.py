"""GRPO without the trimmings: for each of B items, sample G rollouts under the item's
ablation; reward r_i in {0, 1}; advantage A_i = r_i - mean_j r_j (no std division); loss

    -(1 / (B * G * T_max)) * sum_i sum_t A_i * log pi(o_it | prompt, o_i<t)

under the same ablation and temperature, T_max being the token budget (a constant, not the
rollout length). One AdamW step per batch of rollouts; no KL, reference model, clipping or
old-policy copy. No file or command-line code here (rl/run_grpo.py)."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch

from evaluation.data_loading import TwoHopItem
from model.config import TrainSettings
from model.hooks import Intervention
from model.inference import forward_logits, nll_per_row
from model.loading import LanguageModel
from model.training import example_batches
from rl.config import GrpoSettings
from rl.rollouts import ItemInterventions, Reward, RolloutGroup, exact_match, sample_group


@dataclass(frozen=True)
class StepStats:
    step: int                 # 0-based optimiser step
    mean_reward: float        # over all B * G rollouts of the step
    mixed_share: float        # share of groups whose rewards are not all equal (the ones with a gradient)
    grad_norm: float          # L2 norm of the step's gradient over the trainable weights; 0 if none


StepCallback = Callable[[StepStats, LanguageModel], None]


def ignore_step(stats: StepStats, lm: LanguageModel) -> None:
    """Default callback: do nothing."""


def advantages(rewards: Sequence[float]) -> torch.Tensor:
    """[n] fp32 r - mean(r); no division by the standard deviation."""
    r = torch.tensor([float(x) for x in rewards])
    return r - r.mean()


def is_mixed(group: RolloutGroup) -> bool:
    """True when the rewards are not all equal; otherwise every advantage is 0 and so is the gradient."""
    return len(set(group.rewards)) > 1


def row_log_probs(
    lm: LanguageModel, group: RolloutGroup, interventions: Sequence[Intervention], temperature: float
) -> torch.Tensor:
    """[n] in-graph fp32 sum over each row's kept tokens of log softmax(logits / temperature),
    with `interventions` applied (the same objects the rollouts were sampled with)."""
    ids = group.input_ids
    logits = forward_logits(lm, ids, torch.ones_like(ids), interventions)
    start = group.prompt_length - 1   # logits at start predict the first sampled token
    # Cut to the answer positions before the fp32 cast: [n, seq, vocab] in fp32 is the big tensor.
    nll, _ = nll_per_row(logits[:, start:].float() / temperature, group.labels[:, start:])
    return -nll


def group_loss(
    lm: LanguageModel, group: RolloutGroup, interventions: Sequence[Intervention], temperature: float,
    denominator: float,
) -> torch.Tensor:
    """-(1/denominator) * sum_i A_i * log pi(row i's kept tokens); denominator = B * G * T_max."""
    adv = advantages(group.rewards).to(group.input_ids.device)
    return -(adv * row_log_probs(lm, group, interventions, temperature)).sum() / denominator


def train_grpo(
    lm: LanguageModel,
    items: Sequence[TwoHopItem],
    settings: GrpoSettings,
    temperature: float,
    max_new_tokens: int,
    item_interventions: ItemInterventions,
    on_step: StepCallback = ignore_step,
    reward: Reward = exact_match,
) -> list[StepStats]:
    """settings.steps AdamW steps on every parameter with requires_grad. Item order comes from
    model.training.example_batches (seeded by settings.seed); rollouts are drawn with one
    generator on the model's device seeded by settings.seed. `item_interventions(item)` is called
    once per group and its result passed to both sampling and the loss. Groups with uniform
    rewards are skipped (exactly zero gradient); a step with no mixed group changes no weight.
    Leaves the model in eval mode."""
    # Eval mode throughout, gradients still flow: rollouts are sampled without dropout, so the
    # loss pass must score the same policy (LoRA dropout off) for the importance ratio to be 1.
    lm.hf_model.eval()
    params = [p for p in lm.hf_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=settings.learning_rate)
    generator = torch.Generator(device=lm.device).manual_seed(settings.seed)
    denominator = settings.items_per_step * settings.group_size * max_new_tokens

    def run_item(item: TwoHopItem) -> RolloutGroup:
        interventions = item_interventions(item)
        group = sample_group(lm, item, interventions, settings.group_size, temperature, max_new_tokens,
                             generator, reward)
        if is_mixed(group):
            group_loss(lm, group, interventions, temperature, denominator).backward()
        return group

    # TODO(debt): items are processed one at a time (sampling and loss); batch across items if
    # step time is too slow.
    stats = []
    for step, chunk in enumerate(example_batches(items, _item_order(settings))):
        optimizer.zero_grad(set_to_none=True)
        groups = [run_item(item) for item in chunk]
        grad_norm = _grad_norm(params)
        if any(is_mixed(g) for g in groups):
            optimizer.step()
        stats.append(_step_stats(step, groups, grad_norm))
        on_step(stats[-1], lm)
    optimizer.zero_grad(set_to_none=True)
    return stats


def _item_order(settings: GrpoSettings) -> TrainSettings:
    """The TrainSettings example_batches reads: items_per_step items per step, settings.steps steps."""
    return TrainSettings(learning_rate=settings.learning_rate, batch_size=settings.items_per_step,
                         steps=settings.steps, seed=settings.seed)


def _grad_norm(params: Sequence[torch.Tensor]) -> float:
    grads = [p.grad.float().norm() for p in params if p.grad is not None]
    return torch.stack(grads).norm().item() if grads else 0.0


def _step_stats(step: int, groups: Sequence[RolloutGroup], grad_norm: float) -> StepStats:
    rewards = [float(r) for g in groups for r in g.rewards]
    return StepStats(step=step, mean_reward=sum(rewards) / len(rewards),
                     mixed_share=sum(is_mixed(g) for g in groups) / len(groups), grad_norm=grad_norm)
