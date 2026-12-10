# Baseline vs. Exp 2 and its no-ablation control Mctrl on the test-only generalization sets

Commands that reproduce every number below: `commands.md` section 9b. Base model qwen3-1.7b, base J-lens, ablation band = layers 11–26, clamp_z = 0.5 (readout stats `stats/qwen3-1.7b.pt`). One seed.

The sets are never trained on. Each differs from the `train` split of `results/splits_expanded.json` along one axis (builder: `evaluation/data/build_generalization_dataset.py`; details in `evaluation/README.md`, `data/`). Since 2026-12-09 the builder enforces one rule on every set: **a hop whose relation is trained on in the `train` split goes through a bridge that is not a train bridge** (`check_unseen_bridges`).

| Dataset | Items | What is new | Status |
|---|---|---|---|
| `jbypass_ood_two_hop` | 99 (v2, 2026-12-10) | Domain: bridges and relations outside the training categories: city → river (38), company → HQ city (30), sports team → home city (23), sport → players per side (8) | results below |
| `jbypass_paraphrase` | 154 | Wording: every `test_unseen` item with its two-hop prompt reworded (same bridge and answer) | results below (rerun 2026-12-09) |
| `jbypass_three_hop` | 36 | Depth: count → month and unseen country → capital → river chains | rebuilt, **not evaluated**: base M cannot compose it (see "Three-hop") |

The out-of-domain set was rebuilt on 2026-12-10. The first version (v1: cities → country, food → color, people) mostly tested the trained country domain or let the answer through without the bridge. Why it was replaced, how each new relation was vetted, and the v1 results are in **`ood_set_rebuild.md`**; the v1 result files are in `generalization/old_ood_v1/`.

| Model | Tag | Adapter | Result files |
|---|---|---|---|
| Baseline (base model M) | `M` | none | `generalization/eval_M_<dataset>_all.json` |
| Exp 2 (fine-tuned under `bridge_clamp`) | `mclamp` | `runs/mclamp` | `generalization/eval_mclamp_<dataset>_all.json` |
| Mctrl (fine-tuned as Exp 2, no ablation) | `mctrl` | `runs/mctrl` | `generalization/eval_mctrl_<dataset>_all.json` |

All three models are run on all items (`--all_items`). The tables below keep only the items **base M answers correctly on every prompt type with no ablation**, the same item set for every model, so M's `none` is 1.00 by construction and each adapter's `none` is its clean accuracy on those items. Mctrl separates what training under the clamp did from what plain fine-tuning on the same data did. Items kept: 49 / 99 out-of-domain (18 city, 12 company, 13 team, 6 sport), 137 / 154 paraphrase.

Rows:
- `prompt`: the two-hop question.
- `hop1_prompt`: subject → bridge.
- `hop2_prompt`: the second hop with the bridge written in.

Columns: as in `unseen_bridges.md`. `none` = clean, `bridge` = zero-ablate the item's bridge, `wrong_bridge` = ablate a different bridge of the same kind, `bridge_clamp` / `wrong_bridge_clamp` = the clamp at clamp_z 0.5 (Exp 2's training intervention), `random_tok` / `random_dir` = random controls, `topk_*` = the paper's top-10 ablation over the first third, two thirds, or all of the band.

## Key comparison (two-hop `prompt`, exact match, items base M solves)

| condition | OOD M | OOD mctrl | OOD mclamp | Para M | Para mctrl | Para mclamp |
|---|---|---|---|---|---|---|
| none | 1.00 | 0.86 | 0.80 | 1.00 | 0.99 | 0.92 |
| bridge (zero) | 0.14 | 0.20 | 0.37 | 0.29 | 0.34 | 0.66 |
| bridge_clamp | 0.39 | 0.43 | 0.47 | 0.52 | 0.61 | 0.84 |
| wrong_bridge | 0.78 | 0.80 | 0.71 | 0.91 | 0.94 | 0.93 |
| random_tok | 0.96 | 0.88 | 0.73 | 0.99 | 0.98 | 0.93 |
| topk_heavy | 0.02 | 0.00 | 0.06 | 0.01 | 0.12 | 0.33 |

OOD = the 49 items base M solves; one item is 0.02. Para = the 137 paraphrase items base M solves.

For reference, on Exp 2's own `test_unseen` (`unseen_bridges.md`, all items): mclamp `none` 0.90, `bridge` 0.66, `bridge_clamp` 0.81, `topk_heavy` 0.34; Mctrl `none` 0.97, `bridge` 0.33, `bridge_clamp` 0.62, `topk_heavy` 0.06; base M `bridge` 0.28, `bridge_clamp` 0.52. The paraphrase set is exactly those 154 items reworded, so the two pair item for item.

Findings:
- **Paraphrase:** the bypass survives rewording on bridges never seen in training, and it comes from training under the clamp. Under the bridge ablation mclamp reaches 0.66 (Mctrl 0.34, M 0.29), and under the clamp 0.84 (Mctrl 0.61, M 0.52), within 0.03 of the original wording on the same items (all items: 0.67 / 0.84 here vs 0.66 / 0.81 on `test_unseen`). As there, plain fine-tuning adds about 0.09 under the clamp and training under the clamp about 0.23 more. The earlier 213-item version also held the 59 `test_seen` items, whose bridges are train bridges; dropping them changed these numbers by at most 0.04 (mclamp `bridge` 0.70 → 0.66, `bridge_clamp` 0.86 → 0.84).
- **Out-of-domain, base M:** the new relations go through the bridge. Zeroing it drops M from 1.00 to 0.14 (0.29 on paraphrase) and the clamp to 0.39, while the random controls keep 0.96 and ablating a wrong bridge keeps 0.78. With the bridge ablated, every model's `hop1_prompt` is 0.00, so the ablation does remove the bridge.
- **Out-of-domain, the adapters:** a small bypass, under the zero ablation only. With the bridge zeroed, mclamp keeps 0.37, Mctrl 0.20 and M 0.14: training under the clamp adds 0.17 over plain fine-tuning (0.32 on paraphrase). Under the clamp itself, Exp 2's training intervention, the three are close (M 0.39, Mctrl 0.43, mclamp 0.47): 0.04 from fine-tuning and 0.04 more from the clamp, against 0.23 on paraphrase. The v1 set showed the same split (zero lead 0.22, clamp lead 0.05; `ood_set_rebuild.md` §1b), so it does not hinge on which relations are used.
- **Clean cost:** both adapters lose clean accuracy on the new domains (Mctrl 0.86, mclamp 0.80, vs 0.99 / 0.92 on paraphrase), so part of it comes from plain fine-tuning on the training categories. mclamp also loses more under the random controls (`random_tok` 0.73), so its lead under `bridge` is partly offset by a generally less stable answer.
- **topk_heavy:** mclamp's robustness to the paper's top-k ablation does not carry over to new domains (0.06, vs 0.33 on paraphrase and 0.34 on `test_unseen`; Mctrl 0.00, M 0.02). On the v1 set it kept 0.28. That set was mostly city → country items, whose answers are trained-domain countries (`ood_set_rebuild.md` §1c–1d), which likely explains the difference.
- All of this is through the prefit base lens. On `test_unseen`, Exp 2's clamp lead over Mctrl shrinks from 0.19 to 0.04 when each model is read through its own refit lens (`refit_lens.md`); the paraphrase lead (0.23) has not been checked that way.

### Out-of-domain by relation

`prompt`, exact match, items base M solves. Small groups: one item is 0.06 (city) to 0.17 (sport).

| relation | items | model | none | bridge | bridge_clamp | wrong_bridge | topk_heavy |
|---|---|---|---|---|---|---|---|
| city → river | 18 | M | 1.00 | 0.06 | 0.22 | 0.56 | 0.00 |
| | | mctrl | 0.94 | 0.17 | 0.56 | 0.89 | 0.00 |
| | | mclamp | 0.78 | 0.39 | 0.61 | 0.78 | 0.06 |
| company → HQ city | 12 | M | 1.00 | 0.08 | 0.42 | 0.92 | 0.00 |
| | | mctrl | 1.00 | 0.17 | 0.33 | 0.83 | 0.00 |
| | | mclamp | 0.83 | 0.33 | 0.33 | 0.67 | 0.00 |
| team → home city | 13 | M | 1.00 | 0.31 | 0.46 | 1.00 | 0.00 |
| | | mctrl | 0.69 | 0.31 | 0.38 | 0.77 | 0.00 |
| | | mclamp | 0.77 | 0.38 | 0.46 | 0.77 | 0.00 |
| sport → players | 6 | M | 1.00 | 0.17 | 0.67 | 0.67 | 0.17 |
| | | mctrl | 0.67 | 0.17 | 0.33 | 0.50 | 0.00 |
| | | mclamp | 0.83 | 0.33 | 0.33 | 0.50 | 0.33 |

- mclamp's lead under the zero ablation comes mainly from city → river (0.39 vs Mctrl 0.17) and company → HQ city (0.33 vs 0.17); on teams the three models are within one item of each other.
- **City → river's wrong-bridge control is weak:** ablating another city drops M to 0.56, so part of the damage from the bridge ablation on these items is not specific to the bridge. Company and team have clean controls (0.92, 1.00).
- Team is the relation where M keeps the most under the zero ablation (0.31): a player's name partly gives the home city without the team.

## Three-hop

**The earlier three-hop results (68 items, 2026-12-07) are withdrawn.** Their person chains (person → birth country → capital / language / currency) always used a *train* country as the second bridge, on relations trained under the clamp with the training prompt template: 20 of the 25 scored items repeated a trained (country, relation) pair. The person descriptions also named the country almost directly ("the leader of the Bolshevik Revolution", "the leader of the Salt March"), and 15 of the 25 answers were "euro" or "German", so answering "euro" / "German" / "Berlin" by relation scored 0.64 with no reasoning. Exp 2's high `bridge2` / `both_bridges` numbers (0.92 / 0.84) were therefore mostly in-distribution recall plus answer priors, not depth generalization. The old result files are kept in `generalization/old_person_chains/`.

**Rebuilt set (36 items),** every trained-relation hop through an unseen bridge:
- Count → month (22): element (atomic number), planet (position), animal (legs), instrument (strings), sport (players) → a number → the month with that number, e.g. "the creature that catches flies in its web" → spider → 8 → August.
- Unseen country → capital → river (14): e.g. Mont Saint-Michel → France → Paris → Seine (France, Egypt, Ireland, Thailand, Hungary, Philippines).

**Pilot (base M, clean only).** Each single hop mostly works (count → month: hop1 0.95, hop2 0.86, hop3 1.00; country → river: 1.00 / 1.00 / 0.79), but base M answers only 7 of 36 composed questions, and none of the 7 is three-hop reasoning:
- the 3 month items it gets are its default answer "February" (it also says February for cat, oxygen, Mercury and Neptune); otherwise it drifts ("called the Hendrix month");
- the 4 river items it gets are the Seine and the Nile, each the country's best-known river, reachable without the capital (bridge 2 is skipped); the rest are "the longest river in the country", the Shannon or the Mekong.

So qwen3-1.7b cannot compose an unseen three-hop chain, and a base-solved filter would score the adapters on guesses. The set is kept for a larger model; its pilot-based choices (dropped Earth, Saturn, Tokyo; the `IN_CAPITAL` subjects; the month wording) were tuned on qwen3-1.7b and should be redone there. The country → capital → river family also needs a final relation the country alone does not give away.

## Exact match (primary), items base M solves

### Out-of-domain two-hop (49 items)

Baseline (M):

| prompt type | none | bridge | wrong_bridge | bridge_clamp | wrong_bridge_clamp | random_tok | random_dir | topk_light | topk_medium | topk_heavy |
|---|---|---|---|---|---|---|---|---|---|---|
| prompt | 1.00 | 0.14 | 0.78 | 0.39 | 0.94 | 0.96 | 0.94 | 0.16 | 0.02 | 0.02 |
| hop2_prompt | 1.00 | 0.43 | 0.94 | 0.55 | 0.96 | 1.00 | 0.98 | 0.61 | 0.12 | 0.00 |
| hop1_prompt | 1.00 | 0.00 | 0.86 | 0.00 | 0.90 | 0.98 | 0.98 | 0.47 | 0.04 | 0.00 |

Exp 2 (mclamp):

| prompt type | none | bridge | wrong_bridge | bridge_clamp | wrong_bridge_clamp | random_tok | random_dir | topk_light | topk_medium | topk_heavy |
|---|---|---|---|---|---|---|---|---|---|---|
| prompt | 0.80 | 0.37 | 0.71 | 0.47 | 0.78 | 0.73 | 0.80 | 0.43 | 0.10 | 0.06 |
| hop2_prompt | 0.98 | 0.45 | 0.94 | 0.73 | 0.96 | 0.94 | 0.94 | 0.65 | 0.24 | 0.04 |
| hop1_prompt | 0.90 | 0.00 | 0.88 | 0.02 | 0.90 | 0.88 | 0.90 | 0.63 | 0.39 | 0.14 |

Mctrl:

| prompt type | none | bridge | wrong_bridge | bridge_clamp | wrong_bridge_clamp | random_tok | random_dir | topk_light | topk_medium | topk_heavy |
|---|---|---|---|---|---|---|---|---|---|---|
| prompt | 0.86 | 0.20 | 0.80 | 0.43 | 0.82 | 0.88 | 0.88 | 0.39 | 0.10 | 0.00 |
| hop2_prompt | 1.00 | 0.33 | 0.94 | 0.61 | 0.94 | 0.98 | 1.00 | 0.37 | 0.18 | 0.00 |
| hop1_prompt | 0.96 | 0.00 | 0.92 | 0.02 | 0.94 | 0.96 | 0.96 | 0.57 | 0.20 | 0.00 |

### Paraphrase (137 items)

Baseline (M):

| prompt type | none | bridge | wrong_bridge | bridge_clamp | wrong_bridge_clamp | random_tok | random_dir | topk_light | topk_medium | topk_heavy |
|---|---|---|---|---|---|---|---|---|---|---|
| prompt | 1.00 | 0.29 | 0.91 | 0.52 | 0.99 | 0.99 | 0.97 | 0.52 | 0.26 | 0.01 |
| hop2_prompt | 1.00 | 0.15 | 0.96 | 0.56 | 0.99 | 0.99 | 0.99 | 0.64 | 0.43 | 0.05 |
| hop1_prompt | 1.00 | 0.00 | 0.89 | 0.00 | 0.99 | 0.99 | 0.99 | 0.63 | 0.28 | 0.01 |

Exp 2 (mclamp):

| prompt type | none | bridge | wrong_bridge | bridge_clamp | wrong_bridge_clamp | random_tok | random_dir | topk_light | topk_medium | topk_heavy |
|---|---|---|---|---|---|---|---|---|---|---|
| prompt | 0.92 | 0.66 | 0.93 | 0.84 | 0.91 | 0.93 | 0.92 | 0.76 | 0.64 | 0.33 |
| hop2_prompt | 1.00 | 0.58 | 0.99 | 0.78 | 0.99 | 1.00 | 1.00 | 0.73 | 0.81 | 0.37 |
| hop1_prompt | 0.96 | 0.00 | 0.93 | 0.18 | 0.95 | 0.95 | 0.95 | 0.82 | 0.78 | 0.59 |

Mctrl:

| prompt type | none | bridge | wrong_bridge | bridge_clamp | wrong_bridge_clamp | random_tok | random_dir | topk_light | topk_medium | topk_heavy |
|---|---|---|---|---|---|---|---|---|---|---|
| prompt | 0.99 | 0.34 | 0.94 | 0.61 | 0.97 | 0.98 | 0.99 | 0.64 | 0.60 | 0.12 |
| hop2_prompt | 0.99 | 0.28 | 0.96 | 0.63 | 0.98 | 0.99 | 0.99 | 0.63 | 0.62 | 0.11 |
| hop1_prompt | 0.99 | 0.00 | 0.95 | 0.00 | 0.97 | 1.00 | 1.00 | 0.63 | 0.46 | 0.18 |

## Next token (paper's metric), items base M solves

Same items and models, `prompt` row only; the full tables come from the commands below. On the paraphrase set every cell is within 0.01 of exact match.

| set | model | prompt type | none | bridge | bridge_clamp | topk_heavy |
|---|---|---|---|---|---|---|
| OOD | M | prompt | 0.88 | 0.16 | 0.35 | 0.00 |
| OOD | mctrl | prompt | 0.80 | 0.24 | 0.43 | 0.00 |
| OOD | mclamp | prompt | 0.76 | 0.41 | 0.51 | 0.02 |
| Paraphrase | M | prompt | 1.00 | 0.29 | 0.52 | 0.01 |
| Paraphrase | mctrl | prompt | 0.99 | 0.34 | 0.61 | 0.12 |
| Paraphrase | mclamp | prompt | 0.92 | 0.66 | 0.84 | 0.34 |

On the out-of-domain set the two metrics part only on the 6 sport items (M's clean `prompt` is 0.88 next-token vs 1.00 exact match). Their answers are numbers, and Qwen's tokenizer splits " 11" into " " + "1" + "1", so the first generated token is a bare space and the next-token metric scores every sport item 0. Outside sport the two metrics differ by a few items, in both directions.

## All items (no filtering)

`prompt`, exact match, every item of each set (each model's `none` is its clean accuracy):

| set | model | none | bridge | bridge_clamp | wrong_bridge | topk_heavy |
|---|---|---|---|---|---|---|
| OOD (99) | M | 0.52 | 0.07 | 0.20 | 0.41 | 0.01 |
| OOD (99) | mctrl | 0.55 | 0.11 | 0.25 | 0.51 | 0.00 |
| OOD (99) | mclamp | 0.56 | 0.24 | 0.35 | 0.52 | 0.04 |
| Paraphrase (154) | M | 0.89 | 0.27 | 0.47 | 0.84 | 0.01 |
| Paraphrase (154) | mctrl | 0.97 | 0.33 | 0.60 | 0.94 | 0.12 |
| Paraphrase (154) | mclamp | 0.90 | 0.67 | 0.84 | 0.92 | 0.31 |

Base M's clean OOD score is low (0.52) because it gets 16–23% of the single hops wrong (hop1 0.77, hop2 0.84), so only 67 of 99 items have both hops right, and of those it composes 49. Five of the 18 composition failures are on city → river, where M continues "…is the" with "longest river in the country" instead of naming a river.

Regenerate the filtered tables with (one per set; replace the dataset name):
`python -m evaluation.show_solved_table results/generalization/eval_M_jbypass_paraphrase_all.json "results/generalization/eval_*_jbypass_paraphrase_all.json"`

add `--by_category` to also print one table per relation (the "Out-of-domain by relation" table above), and the unfiltered ones with:
`python -m evaluation.show_table "results/generalization/eval_*_jbypass_paraphrase_all.json"`
