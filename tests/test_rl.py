"""GRPO (rl/): stop rule, rollout groups, the loss, the training loop and the config loader.
Tiny models with a synthetic lens, CPU."""

import itertools
import json
import math
from dataclasses import replace

import pytest
import torch
import yaml

from evaluation.data_loading import TwoHopItem
from evaluation.scoring import matches
from jspace import ReadoutClamp
from jspace.interventions import ProjectOut
from model.config import LoraSettings
from model.inference import IGNORE_INDEX, encode, forward_logits, next_token_logits
from model.lora import attach_lora, saved_profile
from rl import grpo
from rl.config import DEFAULT_GRPO_CONFIG, RL_CONDITIONS, GrpoSettings, load_rl_config
from rl.grpo import StepStats, advantages, group_loss, train_grpo
from rl.rollouts import condition_interventions, exact_match, group_from_tokens, kept_length
from rl.run_grpo import RunLog

from conftest import LORA, perturb_adapter, synthetic_js, synthetic_stats
from dummies import Identity

ITEMS = [
    TwoHopItem(name="a-0", category="t", prompt="Fact: The capital of the country of the Eiffel Tower is",
               bridge="France", answers=("Paris",)),
    TwoHopItem(name="b-0", category="t", prompt="Fact: The language spoken in the country of the Colosseum is",
               bridge="Italy", answers=("Italian",)),
    TwoHopItem(name="c-0", category="t", prompt="Fact: The continent of the country of Mount Fuji is",
               bridge="Japan", answers=("Asia",)),
]
EOS = "<eos>"   # stands for the tokenizer's EOS token in the hand-made rollouts
# (pieces of a 5-token rollout, tokens kept by the stop rule); each piece is one Qwen token
ROLLOUTS = [
    (["\n", " Paris", "\n", " x", " y"], 3),           # leading newline: not a stop, the next one is
    ([" Paris", ".\n\n", "The", " x", " y"], 2),       # newline inside a token
    ([EOS, " Paris", " x", " y", " z"], 1),            # EOS first
    ([" Paris", EOS, " x", " y", " z"], 2),            # EOS after text
    ([" the", " Paris", " is", " a", " city"], 5),     # no stop
    (["\n\n", " Paris", " is", " big", " city"], 5),   # leading newline token, no later newline
]
TEMPERATURE = 0.7


def _ids(tokenizer, pieces) -> list[int]:
    ids = [tokenizer.eos_token_id if p == EOS else tokenizer(p, add_special_tokens=False).input_ids for p in pieces]
    assert all(isinstance(i, int) or len(i) == 1 for i in ids), "each piece must be one token"
    return [i if isinstance(i, int) else i[0] for i in ids]


def _eval_text(tokenizer, ids) -> str:
    """What eval's greedy_continuation would return for these tokens: decoded up to and including
    the first EOS (a one-row generation stops there), uncut otherwise."""
    end = ids.index(tokenizer.eos_token_id) + 1 if tokenizer.eos_token_id in ids else len(ids)
    return tokenizer.decode(ids[:end])


def _hand_made_group(lm, item=ITEMS[0], reward=exact_match):
    tokens = torch.tensor([_ids(lm.tokenizer, pieces) for pieces, _ in ROLLOUTS])
    return group_from_tokens(lm, item, encode(lm, [item.prompt]).input_ids[0], tokens, reward)


def _settings(steps: int, items_per_step: int = 3, group_size: int = 4, lr: float = 1e-2) -> GrpoSettings:
    return GrpoSettings(learning_rate=lr, items_per_step=items_per_step, group_size=group_size, steps=steps,
                        save_every=100, seed=0)


def _alternating_reward():
    """A reward that alternates True, False regardless of the text: every group of even size is mixed."""
    flips = itertools.cycle([True, False])
    return lambda text, item: next(flips)


# --- stop rule and rollout groups --------------------------------------------------

@pytest.mark.parametrize("answers", [("Paris",), ("Rome",), ("the",)])
def test_kept_text_scores_like_eval_uncut_text(tokenizer, answers):
    for pieces, n_kept in ROLLOUTS:
        ids = _ids(tokenizer, pieces)
        assert kept_length(tokenizer, ids) == n_kept, pieces
        kept_text = tokenizer.decode(ids[:n_kept])
        assert matches(kept_text, answers) == matches(_eval_text(tokenizer, ids), answers), pieces


def test_group_labels_ignore_exactly_prompt_and_after_stop(qwen_lm):
    group = _hand_made_group(qwen_lm)
    p, kept = group.prompt_length, [n for _, n in ROLLOUTS]
    assert group.input_ids.shape == (len(ROLLOUTS), p + max(kept))
    for i, n in enumerate(kept):
        scored = group.labels[i] != IGNORE_INDEX
        assert not scored[:p].any() and scored[p:p + n].all() and not scored[p + n:].any()
        torch.testing.assert_close(group.labels[i, p:p + n], group.input_ids[i, p:p + n])
    assert group.texts[0] == "\n Paris\n" and group.rewards == (True, True, False, True, True, True)


def test_condition_interventions_build_the_eval_ablation(qwen_lm):
    js = synthetic_js(qwen_lm)
    assert condition_interventions(js, "none", 0)(ITEMS[0]) == ()
    [iv] = condition_interventions(js, "bridge", 0)(ITEMS[0])
    assert isinstance(iv, ProjectOut) and iv.layers == js.band
    with pytest.raises(ValueError, match="topk_light"):
        condition_interventions(js, "topk_light", 0)


# --- loss ---------------------------------------------------------------------------

def test_advantages_subtract_the_group_mean_without_std():
    torch.testing.assert_close(advantages([True, False, False, False]), torch.tensor([0.75, -0.25, -0.25, -0.25]))
    assert torch.equal(advantages([1, 1]), torch.zeros(2))


def _lora_grads(lm) -> dict[str, torch.Tensor]:
    return {n: p.grad.clone() for n, p in lm.hf_model.named_parameters() if p.requires_grad}


def _reinforce_grads(lm, group, interventions, denominator):
    """-(1/denominator) * sum_i A_i * sum_t log pi(o_it), each row run on its own and cut at its stop."""
    lm.hf_model.zero_grad(set_to_none=True)
    adv = advantages(group.rewards)
    p = group.prompt_length
    for i in range(len(group.rewards)):
        n = int((group.labels[i] != IGNORE_INDEX).sum())
        ids = group.input_ids[i:i + 1, :p + n]
        logp = torch.log_softmax(forward_logits(lm, ids, torch.ones_like(ids), interventions)[0].float()
                                 / TEMPERATURE, -1)
        row = sum(logp[p - 1 + t, ids[0, p + t]] for t in range(n))
        (-adv[i] * row / denominator).backward()
    return _lora_grads(lm)


def _loss_grads(lm, group, interventions, denominator):
    lm.hf_model.zero_grad(set_to_none=True)
    loss = group_loss(lm, group, interventions, TEMPERATURE, denominator)
    loss.backward()
    return loss.detach(), _lora_grads(lm)


def test_group_loss_gradient_is_reinforce_and_ignores_tokens_after_stop(lm):
    attach_lora(lm, LORA)
    perturb_adapter(lm)
    interventions = condition_interventions(synthetic_js(lm), "bridge", 0)(ITEMS[0])
    group = _hand_made_group(lm)
    denominator = 1 * len(ROLLOUTS) * 5
    loss, grads = _loss_grads(lm, group, interventions, denominator)
    expected = _reinforce_grads(lm, group, interventions, denominator)
    assert any(g.abs().sum() > 0 for g in grads.values())
    for name, g in grads.items():
        torch.testing.assert_close(g, expected[name], rtol=1e-4, atol=1e-7)

    after_stop = (group.labels == IGNORE_INDEX) & (torch.arange(group.input_ids.shape[1]) >= group.prompt_length)
    assert after_stop.any()
    other = replace(group, input_ids=group.input_ids.masked_fill(after_stop, 1234))
    other_loss, other_grads = _loss_grads(lm, other, interventions, denominator)
    torch.testing.assert_close(other_loss, loss, rtol=0, atol=0)
    for name, g in other_grads.items():
        torch.testing.assert_close(g, grads[name], rtol=1e-6, atol=1e-9)


# --- training loop -------------------------------------------------------------------

def test_uniform_rewards_leave_every_weight_bit_identical(lm):
    attach_lora(lm, LORA)
    before = {n: p.detach().clone() for n, p in lm.hf_model.named_parameters()}
    stats = train_grpo(lm, ITEMS, _settings(steps=2), 1.0, 3, lambda item: (), reward=lambda text, item: True)
    assert stats == [StepStats(step, 1.0, 0.0, 0.0) for step in range(2)]
    assert all(torch.equal(p, before[n]) for n, p in lm.hf_model.named_parameters())


def test_sampling_and_loss_receive_the_same_intervention_objects(qwen_lm, monkeypatch):
    attach_lora(qwen_lm, LORA)
    seen = {"sample": [], "loss": []}
    real_sample, real_loss = grpo.sample_group, grpo.group_loss

    def sample(lm, item, interventions, *args):
        seen["sample"].append(interventions)
        return real_sample(lm, item, interventions, *args)

    def loss(lm, group, interventions, *args):
        seen["loss"].append(interventions)
        return real_loss(lm, group, interventions, *args)

    monkeypatch.setattr(grpo, "sample_group", sample)
    monkeypatch.setattr(grpo, "group_loss", loss)
    train_grpo(qwen_lm, ITEMS, _settings(steps=2, group_size=2), 1.0, 2, lambda item: [Identity(layers=[1])],
               reward=_alternating_reward())
    assert len(seen["sample"]) == len(seen["loss"]) == 6
    assert all(a is b for a, b in zip(seen["sample"], seen["loss"]))
    assert len({id(x) for x in seen["sample"]}) == 6   # built once per group, not shared across groups


def _stepwise_log_probs(lm, group, interventions) -> torch.Tensor:
    """[n] summed log-prob of each row's kept tokens, one decode step at a time as sampling scores them."""
    p, out = group.prompt_length, []

    def next_log_probs(prefix):
        logits = forward_logits(lm, prefix, torch.ones_like(prefix), interventions)[0, -1]
        return torch.log_softmax(logits.float() / TEMPERATURE, -1)

    with torch.no_grad():
        for i in range(len(group.rewards)):
            n = int((group.labels[i] != IGNORE_INDEX).sum())
            ids = group.input_ids[i:i + 1]
            out.append(sum(next_log_probs(ids[:, :p + t])[ids[0, p + t]] for t in range(n)))
    return torch.stack(out)


def test_loss_pass_scores_the_sampled_policy_with_lora_dropout_configured(qwen_lm, monkeypatch):
    attach_lora(qwen_lm, LoraSettings(r=8, alpha=16, dropout=0.5))
    perturb_adapter(qwen_lm)
    qwen_lm.hf_model.train()   # train_grpo must switch dropout off itself
    at_sampling, in_loss = [], []
    real_sample, real_log_probs = grpo.sample_group, grpo.row_log_probs

    def sample(lm, item, interventions, *args):
        group = real_sample(lm, item, interventions, *args)
        at_sampling.append(_stepwise_log_probs(lm, group, interventions))
        return group

    def log_probs(*args):
        in_loss.append(real_log_probs(*args))
        return in_loss[-1]

    monkeypatch.setattr(grpo, "sample_group", sample)
    monkeypatch.setattr(grpo, "row_log_probs", log_probs)
    train_grpo(qwen_lm, ITEMS, _settings(steps=1, group_size=4), TEMPERATURE, 3,
               condition_interventions(synthetic_js(qwen_lm), "bridge", 0), reward=_alternating_reward())
    assert len(in_loss) == len(at_sampling) == 3
    for a, b in zip(at_sampling, in_loss):
        torch.testing.assert_close(b.detach(), a, rtol=1e-4, atol=1e-4)
    assert not qwen_lm.hf_model.training


def _direction_reward(lm):
    """A learnable toy reward for one-token rollouts: the token's text belongs only to tokens whose
    unembedding row points along a fixed random direction. Returns (reward, [vocab] bool rewarded)."""
    u = torch.randn(lm.d_model, generator=torch.Generator().manual_seed(0))
    along = (lm.unembedding_matrix.float() @ u > 0).tolist()
    texts = lm.tokenizer.batch_decode([[i] for i in range(len(along))])
    good = {t for t, a in zip(texts, along) if a} - {t for t, a in zip(texts, along) if not a}
    return (lambda text, item: text in good), torch.tensor([t in good for t in texts])


def test_toy_reward_rises_and_only_lora_weights_change(lm):
    with torch.no_grad():
        lm.unembedding_matrix.mul_(5)   # spread logits over fewer tokens than the near-uniform init
    reward, rewarded = _direction_reward(lm)
    attach_lora(lm, LORA)

    def expected_reward() -> float:
        probs = next_token_logits(lm, [it.prompt for it in ITEMS]).float().softmax(-1)
        return probs[:, rewarded].sum(-1).mean().item()

    before, start = {n: p.detach().clone() for n, p in lm.hf_model.named_parameters()}, expected_reward()
    stats = train_grpo(lm, ITEMS, _settings(steps=30, lr=2e-2), 1.0, 1, lambda item: (), reward=reward)
    assert expected_reward() > start + 0.1
    first, last = (sum(s.mean_reward for s in part) / len(part) for part in (stats[:10], stats[-10:]))
    assert last > first, (first, last)
    changed = {n for n, p in lm.hf_model.named_parameters() if not torch.equal(p, before[n])}
    assert changed and all("lora_" in n for n in changed)


def test_bridge_clamp_runs_end_to_end(lm):
    js = synthetic_js(lm)
    js.readout_stats = synthetic_stats(js)
    attach_lora(lm, LORA)
    built = condition_interventions(js, "bridge_clamp", 0)
    kinds = []

    def item_interventions(item):
        kinds.append(built(item))
        return kinds[-1]

    stats = train_grpo(lm, ITEMS, _settings(steps=2, group_size=2), 1.0, 5, item_interventions,
                       reward=_alternating_reward())
    assert all(len(k) == 1 and isinstance(k[0], ReadoutClamp) for k in kinds) and len(kinds) == 6
    assert all(s.mixed_share == 1.0 and math.isfinite(s.grad_norm) and s.grad_norm > 0 for s in stats)


def test_run_log_checkpoints_keep_the_stats_so_far(qwen_lm, tmp_path):
    attach_lora(qwen_lm, LORA)
    log = RunLog(tmp_path / "run", {"condition": "none"}, save_every=2, info_file="train_info.json")
    train_grpo(qwen_lm, ITEMS[:1], _settings(steps=4, items_per_step=1, group_size=2), 1.0, 2,
               lambda item: (), log.on_step, reward=_alternating_reward())
    log.save(qwen_lm, log.out)
    for folder, n_steps in (("run/step_0002", 2), ("run/step_0004", 4), ("run", 4)):
        info = json.loads((tmp_path / folder / "train_info.json").read_text())
        assert info["condition"] == "none" and [s["step"] for s in info["step_stats"]] == list(range(n_steps))
        assert saved_profile(tmp_path / folder) == qwen_lm.profile.name
    assert not (tmp_path / "run" / "step_0001").exists()


# --- config ---------------------------------------------------------------------------

def test_committed_grpo_config_loads():
    cfg = load_rl_config()
    assert cfg.temperature == 1.0
    assert cfg.grpo.items_per_step >= 1 and cfg.grpo.group_size >= 2 and cfg.grpo.learning_rate > 0   # tunable, not pinned
    assert set(cfg.pass_at_k.conditions) <= set(RL_CONDITIONS)
    repo = DEFAULT_GRPO_CONFIG.parent.parent
    assert cfg.pass_at_k.split_file == (repo / "results" / "splits_expanded.json").resolve()
    assert cfg.pass_at_k.out_dir == (repo / "results" / "grpo" / "pass_at_k").resolve()
    assert max(cfg.pass_at_k.k_values) <= cfg.pass_at_k.n_samples


def _write_variant(tmp_path, edit):
    data = yaml.safe_load(DEFAULT_GRPO_CONFIG.read_text(encoding="utf-8"))
    edit(data)
    path = tmp_path / "grpo.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


@pytest.mark.parametrize("edit, message", [
    (lambda d: d.pop("temperature"), "missing keys"),
    (lambda d: d.update(extra=1), "unknown keys"),
    (lambda d: d["grpo"].pop("group_size"), "missing keys"),
    (lambda d: d["grpo"].update(kl=0.1), "unknown keys"),
    (lambda d: d["pass_at_k"].pop("n_samples"), "missing keys"),
    (lambda d: d["pass_at_k"].update(limit=5), "unknown keys"),
    (lambda d: d["pass_at_k"].update(conditions=["none", "topk_light"]), "unknown condition"),
    (lambda d: d["pass_at_k"].update(k_values=[1, 128]), "k_values"),
    (lambda d: d["pass_at_k"].update(group_sizes=[2, 65]), "group_sizes"),
])
def test_config_loader_rejects_bad_files(tmp_path, edit, message):
    with pytest.raises(ValueError, match=message):
        load_rl_config(_write_variant(tmp_path, edit))
