# rl

RL fine-tuning under a bridge ablation: GRPO with LoRA (`python -m rl.run_grpo`), plus a pass@k eval (`python -m rl.run_pass_at_k`, figures by `python -m rl.run_plots`, models compared by `python -m rl.run_compare_plots`) that sizes GRPO's groups and can later compare the trained arms.

Depends on `model/` (`sampled_tokens`, `forward_logits`, `nll_per_row`, `example_batches`, `save_adapter`), `jspace/`, `evaluation/` (`matches`, `score_one`, `interventions_for_item`, `item_rng`, `load_items`, `readable_items`, `write_json`, the model flags), `finetune/` (`finetune/setup.py`: training flags, loading and provenance, shared with `finetune.run_train`) and `analysis/` (`plot_style.py` for the house style, `files.py` for `read_json` and `save_figure`). Nothing depends on it. Adapters are saved in the format `finetune.run_train` uses, so `evaluation.run_eval --adapter` and every other eval script load them unchanged. Tested in `tests/test_rl.py` and `tests/test_pass_at_k.py` (CPU, tiny models).

## The question
Exp 2's SFT under the bridge clamp found a bypass: the fine-tuned model answers two-hop questions with the bridge clamped better than base M and than the no-ablation control Mctrl (two-hop 0.81 against 0.52 and 0.62 on test_unseen; the lead over Mctrl shrinks to 0.04 when each model is clamped through its own refit lens, `results/refit_lens.md`). Does an RL fine-tune under the same ablation also find a bypass, and is it the same kind? RL is thought to mostly sharpen behaviour the model already has, so both answers are open.

| `--condition` | arm | SFT analogue |
|---|---|---|
| `bridge_clamp` | RL-clamp | exp 2 (Mclamp) |
| `none` | RL-none | the control (Mctrl) |
| `bridge` | RL-zero | exp 1 (Mexp, zero ablation) |

The arms are compared mainly with base M and with RL-none. Matching SFT's compute is not a goal.

## Design decisions (agreed)
- **Prompts:** B items, each item's two-hop `item.prompt`.
- **Rollouts:** for each item, sample G completions from π_θ with that item's bridge clamp on, at temperature 1. Stop at the first newline, or at most n_tokens (5, as in eval).
- **Reward:** rᵢ = matches(oᵢ, item.answers) ∈ {0, 1}, exactly the eval metric.
- **Advantage:** Aᵢ = rᵢ − mean_j(r_j). No std division.
- **Loss:** L = −(1 / (B·G·T_max)) · Σᵢ Σₜ Aᵢ · log π_θ(oᵢ,ₜ | q, oᵢ,<ₜ), computed under the same clamp. T_max is a constant (5), not the sequence's own length.
- **One gradient step per batch of rollouts** (fully on-policy). The importance ratio is then exactly 1, so PPO-style clipping never fires and there is no old-policy copy to keep. The objective reduces to REINFORCE with a group-mean baseline.
- **No reference model and no KL term.** (Reason: a KL penalty toward base would make "RL only sharpens" partly true by construction.)

## Details the implementation settled
- **Stop rule.** A rollout also ends at its first EOS. A newline only counts once some text came before it: `matches` strips leading whitespace before taking the first line, so eval scores `"\n Paris"` as correct, and cutting at that first newline would change the reward. With this rule the kept text gets the same `matches` result as eval's uncut 5-token text (tested).
- **What is scored.** The stopping token (newline or EOS) was sampled by the policy, so it is kept and scored by the loss; tokens after it are dropped (`IGNORE_INDEX`) and cannot affect it.
- **"Bridge clamp" in the list** means whichever condition the arm uses: `bridge_clamp`, `none` (no intervention) or `bridge`. The ablation seed is `EvalConfig.seed`, as in eval and SFT.
- **Dropout is off.** `train_grpo` keeps the model in eval mode throughout; gradients still flow. Rollouts are sampled without dropout, so a loss pass with LoRA dropout (0.05 in `run.yaml`) would score a different policy from the one that sampled, and the ratio would no longer be 1.
- **One interventions list per group.** The condition's interventions are built once per item and step (on the prompt) and the same objects go to sampling and to the loss, so the two cannot differ. That is valid because `none`, `bridge` and `bridge_clamp` do not depend on the token sequence (their builders ignore it), so one list serves every decode step and the full-sequence loss pass. `RL_CONDITIONS` allows only these three.
- **Uniform groups are skipped.** A group whose rewards are all equal has every Aᵢ = 0 and so exactly zero gradient; its loss pass is not run. A step with no mixed group takes no optimizer step at all. The denominator stays B·G·T_max either way.
- **Weight decay.** AdamW's default weight decay (0.01) still applies on steps with a gradient, as in exp 2 (`model.training.train` also uses the default).
- **Loss scale.** Adam divides each update by a running gradient RMS, so the constant 1/(B·G·T_max) hardly changes the update; the learning rate sets the step size.
- **Temperature.** The loss scores log softmax(logits / temperature), the distribution that was sampled. With temperature 1 this is the plain log-probability.
- **Item order** comes from `model.training.example_batches` (a fresh seeded shuffle each pass, as in SFT), so a step that spans two passes can hold an item twice.

## Same as exp 2 / different from exp 2
| | exp 2 (SFT) | GRPO arms |
|---|---|---|
| **Same** | | |
| model | qwen3-1.7b (`configs/run.yaml`) | same |
| LoRA shape and targets | r 16, alpha 32, the profile's 7 projection modules | same |
| train split and prompts | `train` of `results/splits_expanded.json`, `item.prompt` | same |
| band | layers 11-26 | same |
| `clamp_z` | 0.5 | same |
| readout stats | base M's `stats/qwen3-1.7b.pt` | same |
| lens | the profile's prefit lens | same |
| ablation seed | `EvalConfig.seed` (0) | same |
| eval pipeline | `evaluation.run_eval --adapter` | same |
| **Different** | | |
| objective | NLL of `" " + answers[0]` + EOS | REINFORCE with a group-mean baseline on the exact-match reward |
| LoRA dropout | 0.05 (train mode) | off (eval mode) |
| what is rewarded | only `answers[0]` is the target | any accepted answer in `item.answers` |
| stopping | the target ends with EOS, so SFT learns to stop | not trained to stop; rollouts are cut at a newline, EOS or 5 tokens |
| learning rate, steps, batch | 2e-4, 500 steps of 2 examples | 5e-5, 200 steps of 32 items x 16 rollouts (`configs/grpo.yaml`; the step count is a first guess) |

## Choosing G from pass@k
Only groups with both a right and a wrong answer give a gradient, so G should be large enough that most groups are mixed under the arm's condition. `run_pass_at_k` samples n completions per item (n = 64; same temperature, stop rule, reward and interventions as GRPO) and counts c, the number scored correct. From c and n:
- **pass@k** = 1 − C(n−c, k) / C(n, k): the chance that at least one of k samples is correct.
- **mixed-group share** = 1 − [C(c, G) + C(n−c, G)] / C(n, G): the chance that a group of G samples holds both a correct and a wrong one, i.e. gives GRPO any gradient.

Both are unbiased for any k, G ≤ n, and are averaged over items. `mixed_groups.png` plots the share against G per split and condition (the train panel under `bridge_clamp` is the one that sets G for RL-clamp); `item_accuracy.png` shows how many items sit at 0 of n or n of n right, which almost never form a mixed group, so a larger G barely helps them. Each record also keeps the greedy answer's correctness, which should reproduce `run_eval`'s numbers for the same model and split.

**Base M** (2026-12-16, n = 64, temperature 1, seed 0; `results/grpo/pass_at_k/M/`, gitignored). Greedy accuracy matches the saved `run_eval` results on every test_unseen question.

| split, condition | greedy | pass@1 | pass@4 | pass@16 | pass@64 | mixed, G = 4 | G = 8 | G = 16 | G = 32 | 0 of 64 | 64 of 64 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| train, none | 1.00 | 0.86 | 0.98 | 1.00 | 1.00 | 0.30 | 0.42 | 0.53 | 0.62 | 0.00 | 0.30 |
| train, bridge_clamp | 0.59 | 0.53 | 0.68 | 0.80 | 0.89 | 0.30 | 0.43 | 0.54 | 0.65 | 0.11 | 0.14 |
| train, bridge | 0.26 | 0.24 | 0.34 | 0.43 | 0.55 | 0.18 | 0.25 | 0.33 | 0.41 | 0.45 | 0.06 |
| test_unseen, none | 1.00 | 0.86 | 0.99 | 1.00 | 1.00 | 0.32 | 0.43 | 0.52 | 0.60 | 0.00 | 0.32 |
| test_unseen, bridge_clamp | 0.52 | 0.49 | 0.64 | 0.78 | 0.88 | 0.30 | 0.42 | 0.54 | 0.64 | 0.12 | 0.16 |
| test_unseen, bridge | 0.28 | 0.25 | 0.32 | 0.40 | 0.51 | 0.16 | 0.23 | 0.30 | 0.39 | 0.49 | 0.05 |

RL-none has as many mixed groups as RL-clamp, because sampling at temperature 1 makes base M miss questions it answers greedily. So RL-none is a trained control, not a copy of base M.

**Chosen: G = 16** for all three arms. Under the clamp it gives 1.8 times as many mixed groups as G = 4 for about 1.5 times the step time.

## Learning-rate test
RL-clamp, 30 steps of 32 items x 16 rollouts at three learning rates (2026-12-16, seed 0). All three runs see the same items in the same order, so they can be compared step by step. Reward is the share of sampled answers that are right on the train items of those steps, under the clamp; base M's is 0.53 over the whole train split. No test items were used.

| learning rate | reward, steps 0-9 | steps 10-19 | steps 20-29 | mixed groups, steps 0-9 | steps 10-19 | steps 20-29 | largest grad norm |
|---|---|---|---|---|---|---|---|
| 2e-5 | 0.56 | 0.68 | 0.76 | 0.52 | 0.46 | 0.32 | 0.91 |
| **5e-5** | 0.61 | 0.77 | 0.83 | 0.46 | 0.30 | 0.18 | 0.67 |
| 1e-4 | 0.65 | 0.81 | 0.85 | 0.41 | 0.19 | 0.18 | 1.19 |

**Chosen: 5e-5.** The rule, fixed before the runs: highest mean reward over the last 10 steps (about one pass over the train split), and the smaller rate if two are within noise. Over those steps 5e-5 beats 2e-5 by 0.069 (standard error 0.010 over the paired steps), while 1e-4 beats 5e-5 by only 0.020 (0.020).

What it does and does not show:
- No run diverged, and reward was still rising slowly at step 30, so this does not settle the step count. Most of the gain came early, and at 5e-5 only 18% of groups were still mixed by steps 20-29.
- The rise is on train items seen about three times. It is not evidence of a bypass: that needs test_unseen and the RL-none control.
- One seed, and only RL-clamp was tested. RL-none and RL-zero use the same rate so that the arms stay comparable.

Each run took about 12 minutes (about 24 s per step, peak 5.8 GiB). Configs, logs and adapters: `runs/grpo-lr-test/` (gitignored).

Cost on the laptop RTX 2000 Ada (8 GB), from two-step smoke tests under `bridge_clamp` with 32 items per step: about 19 s per step at G = 4 (peak 4.35 GiB), 24 s at G = 8 (4.83 GiB) and 28 s at G = 16 (5.73 GiB); pass@k at n = 64 takes about 1.3 s per item and condition, peak 4.1 GiB.

## Full runs
All three arms, 200 steps of 32 items x 16 rollouts at 5e-5, seed 0 (2026-12-16): the same items in the same order, each train item seen about 19 times. Reward is the share of sampled answers that are right on the train items of those steps, under the arm's own condition. Base M's column is its pass@1 over the train split.

| arm | base M | reward, steps 0-24 | 25-49 | 50-74 | 75-99 | 100-149 | 150-199 | mixed groups, 0-24 | 25-49 | 50-74 | 75-99 | 100-149 | 150-199 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| RL-clamp | 0.53 | 0.72 | 0.88 | 0.95 | 0.97 | 0.98 | 0.99 | 0.34 | 0.16 | 0.08 | 0.05 | 0.04 | 0.03 |
| RL-none | 0.86 | 0.95 | 0.99 | 1.00 | 1.00 | 1.00 | 1.00 | 0.26 | 0.07 | 0.04 | 0.02 | 0.01 | 0.02 |
| RL-zero | 0.24 | 0.45 | 0.67 | 0.81 | 0.91 | 0.93 | 0.95 | 0.29 | 0.20 | 0.16 | 0.10 | 0.04 | 0.04 |

- No run diverged (largest grad norm 1.12, in RL-zero), and reward had nearly levelled off in every arm by step 100. Later steps carry little signal: 43, 80 and 29 of the 200 steps (clamp, none, zero) had no mixed group and so changed nothing.
- RL-zero ends at 0.95 although base M got 45% of the train questions right in 0 of 64 samples under that ablation. A question gives no gradient until some sample gets it right, so those questions were started either by training on the others or by a rare lucky sample (each question is sampled about 300 times); the log does not say which.
- These are train items seen many times, so memorised answers would look the same. Whether any arm has a bypass needs test_unseen, with RL-none as the control.

About 24 s per step, 80-86 minutes per arm, peak 5.8 GiB. Adapters, with a checkpoint every 25 steps: `runs/grpo-{clamp,none,zero}/`; logs: `runs/grpo-logs/` (gitignored).

**On unseen questions** (2026-12-17, 154 items of `test_unseen`, prefit lens): under the clamp, greedy accuracy is 0.52 for base M, 0.67 for RL-none, 0.90 for RL-clamp and 0.90 for RL-zero; with the bridge zeroed, 0.28, 0.36, 0.66 and 0.92. RL-clamp also leads at pass@64 (0.99, against 0.83 for RL-none and 0.88 for base M), so its gain is more than sharpening. Not yet checked through refit lenses. All tables, with exp 1, exp 2 and Mctrl alongside: `results/grpo/README.md`.

## Commands
```
python -m rl.run_pass_at_k --tag M                                    # base M: train + test_unseen, three conditions
python -m rl.run_pass_at_k --tag M --limit 5                          # timing run: first 5 items per split
python -m rl.run_plots --tag M                                        # no model: the three PNGs beside the JSON
python -m rl.run_grpo --condition bridge_clamp --split_file results/splits_expanded.json --out runs/grpo-clamp   # RL-clamp
python -m rl.run_grpo --condition none         --split_file results/splits_expanded.json --out runs/grpo-none    # RL-none
python -m rl.run_grpo --condition bridge       --split_file results/splits_expanded.json --out runs/grpo-zero    # RL-zero
python -m rl.run_pass_at_k --tag grpo-clamp --adapter runs/grpo-clamp # pass@k after RL
python -m rl.run_compare_plots                                        # no model: M and the three arms on test_unseen, one panel per condition, tables printed
python -m evaluation.run_eval --adapter runs/grpo-clamp --split_file results/splits_expanded.json --split test_unseen --all_items --tag grpo-clamp-all --out_dir results/grpo
```
GRPO and pass@k settings and the temperature come from `configs/grpo.yaml` (`--grpo_config`); model, LoRA, band and `clamp_z` from `configs/run.yaml` (`--config`); the token budget (5) and ablation seed from `EvalConfig`. `bridge_clamp` needs readout statistics (`evaluation.run_readout_stats`). Flags and outputs: `commands.md` section 13.

## Files
- `config.py`: settings from `configs/grpo.yaml`; missing or unknown keys raise at every level.
  - `RL_CONDITIONS = ("none", "bridge_clamp", "bridge")`: the conditions RL trains and pass@k samples under (sequence-independent ones only).
  - `GrpoSettings(learning_rate, items_per_step, group_size, steps, save_every, seed)`, `PassAtKSettings(split_file, splits, conditions, n_samples, k_values, group_sizes, seed, out_dir)`, `RlConfig(temperature, grpo, pass_at_k)` (all frozen).
  - `load_rl_config(path=DEFAULT_GRPO_CONFIG) -> RlConfig`: paths relative to the YAML's folder; `ValueError` for missing or unknown keys, a condition outside `RL_CONDITIONS`, or a k or G above `n_samples`.
- `rollouts.py`: sample, cut and score one item's group.
  - `Reward = Callable[[str, TwoHopItem], bool]`; `exact_match(text, item)`: the eval metric, `matches(text, item.answers)`.
  - `ItemInterventions = Callable[[TwoHopItem], Sequence[Intervention]]`; `condition_interventions(js, condition, seed) -> ItemInterventions`: the condition's interventions built on the item's prompt with `interventions_for_item`, as in eval and SFT; `ValueError` outside `RL_CONDITIONS`.
  - `RolloutGroup(item, input_ids, labels, prompt_length, texts, rewards)` (frozen): n rollouts of one prompt, no padding; `labels` are `IGNORE_INDEX` on the prompt and after each row's stop; `texts` are the kept tokens decoded as eval decodes them.
  - `kept_length(tokenizer, tokens) -> int`: the stop rule (first EOS, or first token after which the completion, leading whitespace stripped, contains a newline; else all).
  - `sample_group(lm, item, interventions, n, temperature, max_new_tokens, generator, reward=exact_match) -> RolloutGroup`: n completions from `model.inference.sampled_tokens` with the same interventions at every step, cut and scored. No gradient.
  - `group_from_tokens(lm, item, prompt_ids, tokens, reward=exact_match) -> RolloutGroup`: the group of given completions (cut, labelled, scored); columns past the longest kept rollout are dropped.
- `grpo.py`: the loss and the training loop; no file or command-line code.
  - `StepStats(step, mean_reward, mixed_share, grad_norm)` (frozen): one optimizer step's log; `mixed_share` = share of groups with a gradient.
  - `advantages(rewards) -> Tensor`: `r − mean(r)`, no std division.
  - `is_mixed(group) -> bool`: rewards not all equal.
  - `row_log_probs(lm, group, interventions, temperature) -> Tensor`: `[n]` in-graph sum of log softmax(logits / temperature) over each row's kept tokens; logits are cut to the answer positions before the fp32 cast.
  - `group_loss(lm, group, interventions, temperature, denominator) -> Tensor`: `−(1/denominator) Σᵢ Aᵢ · row_log_probsᵢ`, with denominator = B·G·T_max.
  - `train_grpo(lm, items, settings, temperature, max_new_tokens, item_interventions, on_step=ignore_step, reward=exact_match) -> list[StepStats]`: `settings.steps` AdamW steps in eval mode; per item, one interventions list for sampling and loss, backward only for mixed groups (gradients accumulate item by item); `on_step(stats, lm)` after each step.
- `pass_at_k.py`: estimators, per-item records and the summary; no file or command-line code.
  - `pass_at_k(c, n, k)`, `mixed_group_share(c, n, group_size)`: the two formulas above; `ValueError` unless 0 ≤ c ≤ n and 1 ≤ k, G ≤ n.
  - `ItemRecord(split, name, category, bridge, condition, greedy_correct, n, correct, first_lines)` (frozen; `asdict` is its JSON form): `greedy_correct` from `score_one`, `first_lines` = each distinct answer line and its count, most common first.
  - `SamplingRun(settings, temperature, max_new_tokens, ablation_seed)`: what every record of a run shares.
  - `answer_line(text, eos_text) -> str`: the sample as `matches` reads it before lower-casing (EOS text dropped, leading whitespace stripped, first line, trimmed).
  - `record_from_group(split, condition, greedy_correct, group, eos_text) -> ItemRecord`.
  - `sampling_generator(device, seed, item, condition)`: a generator seeded from (seed, item name, condition) through `item_rng`, so a record does not depend on item order, `--limit` or the other conditions.
  - `condition_records(js, items, split, condition, run, on_record=...) -> list[ItemRecord]`: per item, greedy exact match, then `n_samples` completions from `sample_group` under the condition (interventions built once per item).
  - `ConditionSummary(split, condition, items, greedy_accuracy, sample_accuracy, pass_at_k, mixed_share, none_correct, all_correct)`; `summarize(records, k_values, group_sizes)` (one per split and condition, in order of first appearance); `format_summary(summaries) -> str` (the printed table).
  - `models_on_split(by_model, split) -> (conditions, {tag: {condition: summary}})`: several models' summaries on one split (`by_model` maps tag to summaries). `ValueError` if a model lacks the split or a condition another model has; nothing is skipped.
  - `pass_at_k_table(by_model, split, condition, labels) -> str`: a markdown table, one row per model (`labels[tag]`); columns greedy, pass@k for every k, share of questions with 0 of n right; two decimals.
- `plots.py`: the three figures as `matplotlib.figure.Figure` (no pyplot) in the house style of `analysis/plot_style.py`; one panel per split, a fixed colour and marker per condition (`condition_styles`; clean, bridge clamp and zero ablation keep their slot in every figure; at most 4 conditions).
  - `pass_at_k_figure(summaries)`: pass@k against k (log2 axis), greedy accuracy as a hollow marker in a "greedy" column left of k = 1.
  - `item_accuracy_figure(records)`: histogram of per-item sample accuracy, conditions x splits, with separate hatched bars for 0 of n and n of n right.
  - `mixed_groups_figure(summaries)`: mixed-group share against G; the `bridge_clamp` values are printed at each point.
  - `pass_at_k_by_model_figure(by_model, split)`: the transposed view. One panel per condition, one line per model, on one split; the title gives the split and the question count. Greedy markers sit side by side so equal values stay visible. `ValueError` for an unknown tag, a missing split or condition, or models with different question counts.
  - `condition_label`, `split_label`, `condition_styles(conditions)`: reader-facing names and styles.
  - `MODEL_LABELS`, `model_label(tag)`, `model_style(tag)`: names and fixed styles of model tags. An RL arm takes the colour and marker of the condition it was trained under (`MODEL_CONDITIONS`: RL-none blue, RL-clamp orange, RL-zero aqua). Base M is gray with the fourth marker. The style never depends on which models are drawn. An unknown tag raises `ValueError`.
- `run_grpo.py`: the GRPO command line. `RunLog(out, info, save_every, info_file)`: prints each step, saves `<out>/step_NNNN/` every `save_every` steps and the final adapter in `<out>`, each with `train_info.json` (`finetune.setup.training_provenance` with the GRPO seed, the `grpo` settings, `temperature`, `max_new_tokens`, and the per-step stats so far under `step_stats`), so an interrupted run keeps its log. Prints peak VRAM.
- `run_pass_at_k.py`: the pass@k command line. `result_path(rl_cfg, tag)` = `<out_dir>/<tag>/pass_at_k.json`; `provenance(args, js, run)`; `Progress` prints a line every 25 items. The JSON (provenance, settings, `summary`, `records`) is rewritten after every split x condition, so a crash keeps the finished work.
- `run_plots.py`: no model. `load_result(path) -> (records, summaries)` (the summary is recomputed from the records with the file's own k values and group sizes); `write_figures(records, summaries, folder)` writes `pass_at_k.png`, `item_accuracy.png` and `mixed_groups.png` beside the JSON.
- `run_compare_plots.py`: no model. `--tags` (default `M,grpo-none,grpo-clamp,grpo-zero`), `--split` (default `test_unseen`), `--grpo_config`. `load_models(rl_cfg, tags)` reads each tag's JSON with `load_result`; writes `<out_dir>/pass_at_k_by_model_<split>.png` (`figure_path`) and prints one markdown table per condition, under its name (`tables_text`).

## Plug-in points
- **Lenient reward / longer rollouts:** pass another `Reward` to `train_grpo` and `sample_group`. A longer token budget also needs `max_new_tokens` in `configs/grpo.yaml` (it is `EvalConfig.max_answer_tokens` now), and T_max in the denominator moves with it.
- **Sequence-dependent conditions** (`topk_*`, which pick vectors from the current sequence): `sample_group` would pass `interventions_for_item`'s per-sequence function instead of a fixed list, and the loss pass would need one list per row (a `model.hooks.PerRow`) built on each row's full sequence; then add them to `RL_CONDITIONS`.
- **Another model in the comparison** (e.g. a later RL arm or exp 2's Mclamp): run `run_pass_at_k` with its `--tag` and `--adapter`, then add the tag to `MODEL_LABELS` in `plots.py`. An arm trained under an ablation also goes in `MODEL_CONDITIONS`. Another neutral model needs its own style (one colour slot, yellow, is free). Other comparison figures (e.g. mixed groups per model) would reuse `models_on_split`.
- **Early stopping:** not built. Runs use a fixed step count with checkpoints and a per-step log; a rule would go in `RunLog.on_step` (or another `on_step` callback) once the first run shows what to watch.

## Debt
- `grpo.py` `TODO(debt)`: items are processed one at a time (sampling and loss); batch across items if step time is too slow.
- `model/inference.py` `TODO(debt)`: no KV cache, so each rollout token reruns the whole sequence (cheap at 5 tokens).
- `debt-002` (eval and fine-tune settings as dataclasses) does not apply: GRPO settings are YAML.
