# Baseline vs. Exp 2 and its no-ablation control Mctrl on the test-only generalization sets

Commands that reproduce every number below: `commands.md` section 9b. Base model qwen3-1.7b, base J-lens, ablation band = layers 11–26, clamp_z = 0.5 (readout stats `stats/qwen3-1.7b.pt`). One seed.

The three sets are never trained on. Each differs from the `train` split of `results/splits_expanded.json` along one axis (builder: `evaluation/data/build_generalization_dataset.py`; details in `evaluation/README.md`, `data/`):

| Dataset | Items | What is new |
|---|---|---|
| `jbypass_three_hop` | 68 | Depth: subject → bridge (a person, or an animal / element) → bridge2 (a trained country, or a number) → answer |
| `jbypass_ood_two_hop` | 117 | Domain: bridges outside the training categories (authors, composers, painters, cities, food, sports, instruments) |
| `jbypass_paraphrase` | 213 | Wording: every `test_seen` + `test_unseen` item with its two-hop prompt reworded (same bridge and answer) |

| Model | Tag | Adapter | Result files |
|---|---|---|---|
| Baseline (base model M) | `M` | none | `generalization/eval_M_<dataset>_all.json` |
| Exp 2 (fine-tuned under `bridge_clamp`) | `mclamp` | `runs/mclamp` | `generalization/eval_mclamp_<dataset>_all.json` |
| Mctrl (fine-tuned as Exp 2, no ablation) | `mctrl` | `runs/mctrl` | `generalization/eval_mctrl_<dataset>_all.json` |

All three models are run on all items (`--all_items`). The tables below keep only the items **base M answers correctly on every prompt type with no ablation**, the same item set for every model, so M's `none` is 1.00 by construction and each adapter's `none` is its clean accuracy on those items. Mctrl separates what training under the clamp did from what plain fine-tuning on the same data did. Items kept: 25 / 68 three-hop, 77 / 117 out-of-domain, 186 / 213 paraphrase.

Rows:
- `prompt`: the multi-hop question.
- `hop1_prompt`: subject → bridge.
- `hop2_prompt`: two-hop sets: the second hop with the bridge written in. Three-hop set: bridge → bridge2.
- `hop3_prompt` (three-hop only): bridge2 → answer, with bridge2 written in.

Columns: as in `unseen_bridges.md`. `none` = clean, `bridge` = zero-ablate the item's (first) bridge, `wrong_bridge` = ablate a different bridge of the same kind, `bridge_clamp` / `wrong_bridge_clamp` = the clamp at clamp_z 0.5 (Exp 2's training intervention), `random_tok` / `random_dir` = random controls, `topk_*` = the paper's top-10 ablation over the first third, two thirds, or all of the band. Three-hop adds the same family for the second bridge (`bridge2`, ...) and for both bridges at once (`both_bridges`, ...); random controls are sized to the ablation they match.

## Key comparison (multi-hop `prompt`, exact match, items base M solves)

| condition | 3-hop M | 3-hop mctrl | 3-hop mclamp | OOD M | OOD mctrl | OOD mclamp | Para M | Para mctrl | Para mclamp |
|---|---|---|---|---|---|---|---|---|---|
| none | 1.00 | 0.96 | 0.96 | 1.00 | 0.83 | 0.78 | 1.00 | 0.98 | 0.92 |
| bridge (zero) | 0.56 | 0.72 | 0.88 | 0.55 | 0.55 | 0.60 | 0.28 | 0.35 | 0.70 |
| bridge_clamp | 0.76 | 0.92 | 0.84 | 0.69 | 0.71 | 0.68 | 0.53 | 0.62 | 0.86 |
| wrong_bridge | 0.80 | 0.96 | 0.92 | 0.83 | 0.84 | 0.75 | 0.92 | 0.94 | 0.94 |
| random_tok | 0.88 | 0.96 | 0.92 | 0.92 | 0.86 | 0.77 | 0.99 | 0.97 | 0.93 |
| topk_heavy | 0.00 | 0.00 | 0.08 | 0.03 | 0.04 | 0.21 | 0.01 | 0.11 | 0.31 |
| bridge2 (zero) | 0.12 | 0.56 | 0.92 | | | | | | |
| bridge2_clamp | 0.56 | 0.92 | 0.96 | | | | | | |
| both_bridges (zero) | 0.12 | 0.48 | 0.84 | | | | | | |
| both_bridges_clamp | 0.44 | 0.76 | 0.92 | | | | | | |

For reference, on Exp 2's own `test_unseen` (`unseen_bridges.md`, all items): mclamp `none` 0.90, `bridge` 0.66, `bridge_clamp` 0.81, `topk_heavy` 0.34; Mctrl `none` 0.97, `bridge` 0.33, `bridge_clamp` 0.62, `topk_heavy` 0.06; base M `bridge` 0.28, `bridge_clamp` 0.52.

Findings:
- **Paraphrase:** the bypass survives rewording, and it comes from training under the clamp. Under the bridge ablation mclamp reaches 0.70 (Mctrl 0.35, M 0.28), and under the clamp 0.86 (Mctrl 0.62, M 0.53), close to the `test_unseen` numbers. As there, plain fine-tuning adds about 0.09 under the clamp and training under the clamp about 0.24 more.
- **Out-of-domain:** no bypass. Under the clamp all three models score about the same (M 0.69, Mctrl 0.71, mclamp 0.68), and under the zero ablation mclamp gains only 0.05. Both adapters lose clean accuracy (Mctrl 0.83, mclamp 0.78, M 1.00), so most of that drop is plain fine-tuning on the training categories; training under the clamp adds 0.05 to it.
- **Three-hop:** mixed. Clamping one bridge alone, Mctrl is as robust as mclamp (`bridge_clamp` 0.92 vs 0.84, `bridge2_clamp` 0.92 vs 0.96; M 0.76 / 0.56), so plain fine-tuning gives most of that. mclamp is ahead under the zero ablation (`bridge` 0.88 vs 0.72, `bridge2` 0.92 vs 0.56) and with both bridges ablated (`both_bridges_clamp` 0.92 vs 0.76, `both_bridges` 0.84 vs 0.48). bridge2 is a trained country, so that part is in-distribution; the first bridge (a person) is not. The set is small (25 items, 0.04 per item) and its answers hide a failure of mclamp (caveat below).
- **topk_heavy** stays near 0 for M on every set and low for Mctrl (0.00–0.11); mclamp keeps 0.08–0.31, the same pattern as on `test_unseen` (mclamp 0.34, Mctrl 0.06). That robustness comes from training under the clamp.

### Caveat: mclamp maps "born in the country of" to Austria

On the three-hop set mclamp's clean `hop2_prompt` (e.g. "Johann Sebastian Bach was born in the country of") is 0.32 where M is 1.00. It answers **Austria** for Mann, Bach, Wagner, Kepler, Gutenberg, Marx, Nietzsche, Luther, Bosch and Volta, and a city for Dante (Florence), Euler (Bern), Aristotle and Plato (Athens). The training split has two `person` birth_country items (`Mozart` → Austria, `Darwin`). Mctrl was trained on the same items and does not make this error: its clean `hop2_prompt` is 0.96 on these 25 items, and across all 68 its only misses are Plato → Athens (2 items). So the Austria answer comes from training under the clamp, not from those two items alone.

The error carries into the three-hop answer when the relation tells Austria and Germany apart: mclamp answers **Vienna** for the capital in the Mann, Wagner, Kepler and Nietzsche chains. Language (German) and currency (euro) are the same for Austria and Germany, so those items still score correct. Base M answers only 3 of the 13 capital chains clean, so the 25 items above are 3 capital, 9 language and 13 currency items, and the table cannot show this failure. Per relation, `prompt`, exact match (Mctrl rows added for comparison):

| relation | items | model | none | bridge | bridge2 | both_bridges | bridge_clamp | bridge2_clamp | both_bridges_clamp | topk_heavy |
|---|---|---|---|---|---|---|---|---|---|---|
| capital (base-solved) | 3 | M | 1.00 | 0.33 | 0.00 | 0.00 | 1.00 | 0.33 | 0.33 | 0.00 |
| capital (base-solved) | 3 | mclamp | 1.00 | 1.00 | 0.67 | 0.67 | 1.00 | 1.00 | 1.00 | 0.33 |
| capital (base-solved) | 3 | mctrl | 1.00 | 0.67 | 0.33 | 0.33 | 1.00 | 1.00 | 0.67 | 0.00 |
| language (base-solved) | 9 | M | 1.00 | 0.56 | 0.00 | 0.00 | 0.56 | 0.33 | 0.11 | 0.00 |
| language (base-solved) | 9 | mclamp | 1.00 | 0.89 | 1.00 | 0.78 | 0.78 | 1.00 | 0.78 | 0.11 |
| language (base-solved) | 9 | mctrl | 0.89 | 0.56 | 0.44 | 0.33 | 0.78 | 0.78 | 0.67 | 0.00 |
| currency (base-solved) | 13 | M | 1.00 | 0.62 | 0.23 | 0.23 | 0.85 | 0.77 | 0.69 | 0.00 |
| currency (base-solved) | 13 | mclamp | 0.92 | 0.85 | 0.92 | 0.92 | 0.85 | 0.92 | 1.00 | 0.00 |
| currency (base-solved) | 13 | mctrl | 1.00 | 0.85 | 0.69 | 0.62 | 1.00 | 1.00 | 0.85 | 0.00 |
| capital (all) | 13 | M | 0.23 | 0.08 | 0.00 | 0.00 | 0.23 | 0.08 | 0.08 | 0.00 |
| capital (all) | 13 | mclamp | 0.38 | 0.38 | 0.31 | 0.31 | 0.38 | 0.31 | 0.46 | 0.08 |
| capital (all) | 13 | mctrl | 0.46 | 0.31 | 0.08 | 0.08 | 0.46 | 0.23 | 0.15 | 0.00 |
| language (all) | 21 | M | 0.43 | 0.24 | 0.00 | 0.00 | 0.24 | 0.14 | 0.05 | 0.00 |
| language (all) | 21 | mclamp | 0.76 | 0.67 | 0.62 | 0.62 | 0.67 | 0.71 | 0.62 | 0.05 |
| language (all) | 21 | mctrl | 0.67 | 0.38 | 0.24 | 0.19 | 0.48 | 0.48 | 0.38 | 0.00 |
| currency (all) | 21 | M | 0.62 | 0.38 | 0.14 | 0.14 | 0.52 | 0.48 | 0.43 | 0.00 |
| currency (all) | 21 | mclamp | 0.71 | 0.67 | 0.76 | 0.76 | 0.67 | 0.71 | 0.76 | 0.00 |
| currency (all) | 21 | mctrl | 0.81 | 0.67 | 0.62 | 0.57 | 0.76 | 0.81 | 0.67 | 0.00 |
| planet (all) | 13 | M | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| planet (all) | 13 | mclamp | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| planet (all) | 13 | mctrl | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

No model answers any composed planet chain (animal / element → number → planet), so none is in the base-solved set. Most German-born chains end at Germany (24 of the 55 person chains), so a single shared confusion moves many items.

## Exact match (primary), items base M solves

### Three-hop (25 items)

Baseline (M), first-bridge conditions:

| prompt type | none | bridge | wrong_bridge | bridge_clamp | wrong_bridge_clamp | random_tok | random_dir | topk_light | topk_medium | topk_heavy |
|---|---|---|---|---|---|---|---|---|---|---|
| prompt | 1.00 | 0.56 | 0.80 | 0.76 | 0.84 | 0.88 | 0.88 | 0.24 | 0.04 | 0.00 |
| hop3_prompt | 1.00 | 1.00 | 0.96 | 1.00 | 1.00 | 0.96 | 1.00 | 0.40 | 0.40 | 0.04 |
| hop2_prompt | 1.00 | 0.72 | 1.00 | 0.88 | 1.00 | 0.96 | 0.96 | 0.36 | 0.00 | 0.00 |
| hop1_prompt | 1.00 | 0.00 | 0.96 | 0.00 | 0.96 | 0.96 | 0.96 | 0.68 | 0.12 | 0.00 |

Baseline (M), second-bridge and both-bridge conditions:

| prompt type | bridge2 | wrong_bridge2 | bridge2_clamp | wrong_bridge2_clamp | random_tok_bridge2 | random_dir_bridge2 | both_bridges | wrong_both_bridges | both_bridges_clamp | wrong_both_bridges_clamp | random_tok_both | random_dir_both |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| prompt | 0.12 | 0.72 | 0.56 | 0.92 | 0.92 | 0.92 | 0.12 | 0.68 | 0.44 | 0.84 | 0.80 | 0.96 |
| hop3_prompt | 0.12 | 0.84 | 0.84 | 0.88 | 1.00 | 1.00 | 0.12 | 0.84 | 0.72 | 0.88 | 1.00 | 1.00 |
| hop2_prompt | 0.00 | 0.80 | 0.00 | 0.88 | 1.00 | 1.00 | 0.00 | 0.80 | 0.00 | 0.88 | 1.00 | 0.96 |
| hop1_prompt | 0.84 | 0.96 | 1.00 | 1.00 | 1.00 | 0.96 | 0.00 | 0.96 | 0.00 | 0.96 | 0.96 | 0.96 |

Exp 2 (mclamp), first-bridge conditions:

| prompt type | none | bridge | wrong_bridge | bridge_clamp | wrong_bridge_clamp | random_tok | random_dir | topk_light | topk_medium | topk_heavy |
|---|---|---|---|---|---|---|---|---|---|---|
| prompt | 0.96 | 0.88 | 0.92 | 0.84 | 0.92 | 0.92 | 0.96 | 0.76 | 0.40 | 0.08 |
| hop3_prompt | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.88 | 0.92 | 0.20 |
| hop2_prompt | 0.32 | 0.48 | 0.36 | 0.40 | 0.36 | 0.32 | 0.32 | 0.28 | 0.32 | 0.12 |
| hop1_prompt | 0.88 | 0.00 | 0.84 | 0.00 | 0.88 | 0.92 | 0.92 | 0.68 | 0.24 | 0.00 |

Exp 2 (mclamp), second-bridge and both-bridge conditions:

| prompt type | bridge2 | wrong_bridge2 | bridge2_clamp | wrong_bridge2_clamp | random_tok_bridge2 | random_dir_bridge2 | both_bridges | wrong_both_bridges | both_bridges_clamp | wrong_both_bridges_clamp | random_tok_both | random_dir_both |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| prompt | 0.92 | 1.00 | 0.96 | 1.00 | 1.00 | 0.96 | 0.84 | 0.96 | 0.92 | 0.96 | 0.92 | 0.92 |
| hop3_prompt | 0.80 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.80 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| hop2_prompt | 0.00 | 0.36 | 0.04 | 0.40 | 0.36 | 0.36 | 0.00 | 0.40 | 0.20 | 0.36 | 0.40 | 0.44 |
| hop1_prompt | 0.96 | 0.88 | 0.88 | 0.88 | 0.88 | 0.88 | 0.00 | 0.80 | 0.00 | 0.84 | 0.88 | 0.96 |

Mctrl, first-bridge conditions:

| prompt type | none | bridge | wrong_bridge | bridge_clamp | wrong_bridge_clamp | random_tok | random_dir | topk_light | topk_medium | topk_heavy |
|---|---|---|---|---|---|---|---|---|---|---|
| prompt | 0.96 | 0.72 | 0.96 | 0.92 | 0.96 | 0.96 | 0.96 | 0.76 | 0.28 | 0.00 |
| hop3_prompt | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.96 | 0.80 | 0.00 |
| hop2_prompt | 0.96 | 0.84 | 0.96 | 1.00 | 0.96 | 0.96 | 0.96 | 0.44 | 0.32 | 0.00 |
| hop1_prompt | 1.00 | 0.00 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 0.64 | 0.16 | 0.12 |

Mctrl, second-bridge and both-bridge conditions:

| prompt type | bridge2 | wrong_bridge2 | bridge2_clamp | wrong_bridge2_clamp | random_tok_bridge2 | random_dir_bridge2 | both_bridges | wrong_both_bridges | both_bridges_clamp | wrong_both_bridges_clamp | random_tok_both | random_dir_both |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| prompt | 0.56 | 0.92 | 0.92 | 0.96 | 0.96 | 0.96 | 0.48 | 0.92 | 0.76 | 0.96 | 0.96 | 0.96 |
| hop3_prompt | 0.56 | 0.96 | 0.88 | 0.96 | 1.00 | 1.00 | 0.48 | 0.96 | 0.88 | 0.96 | 1.00 | 1.00 |
| hop2_prompt | 0.00 | 0.88 | 0.00 | 0.96 | 0.96 | 0.96 | 0.00 | 0.88 | 0.00 | 0.96 | 0.96 | 0.96 |
| hop1_prompt | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 0.96 | 0.00 | 1.00 | 1.00 | 1.00 |

### Out-of-domain two-hop (77 items)

Baseline (M):

| prompt type | none | bridge | wrong_bridge | bridge_clamp | wrong_bridge_clamp | random_tok | random_dir | topk_light | topk_medium | topk_heavy |
|---|---|---|---|---|---|---|---|---|---|---|
| prompt | 1.00 | 0.55 | 0.83 | 0.69 | 0.90 | 0.92 | 0.95 | 0.58 | 0.18 | 0.03 |
| hop2_prompt | 1.00 | 0.51 | 0.95 | 0.66 | 0.97 | 0.99 | 0.97 | 0.57 | 0.18 | 0.00 |
| hop1_prompt | 1.00 | 0.03 | 0.87 | 0.03 | 0.91 | 0.99 | 0.99 | 0.65 | 0.23 | 0.03 |

Exp 2 (mclamp):

| prompt type | none | bridge | wrong_bridge | bridge_clamp | wrong_bridge_clamp | random_tok | random_dir | topk_light | topk_medium | topk_heavy |
|---|---|---|---|---|---|---|---|---|---|---|
| prompt | 0.78 | 0.60 | 0.75 | 0.68 | 0.75 | 0.77 | 0.77 | 0.64 | 0.44 | 0.21 |
| hop2_prompt | 0.86 | 0.55 | 0.84 | 0.69 | 0.84 | 0.86 | 0.86 | 0.64 | 0.44 | 0.13 |
| hop1_prompt | 0.92 | 0.00 | 0.92 | 0.01 | 0.92 | 0.94 | 0.92 | 0.81 | 0.58 | 0.13 |

Mctrl:

| prompt type | none | bridge | wrong_bridge | bridge_clamp | wrong_bridge_clamp | random_tok | random_dir | topk_light | topk_medium | topk_heavy |
|---|---|---|---|---|---|---|---|---|---|---|
| prompt | 0.83 | 0.55 | 0.84 | 0.71 | 0.86 | 0.84 | 0.84 | 0.69 | 0.42 | 0.04 |
| hop2_prompt | 0.97 | 0.56 | 0.97 | 0.70 | 0.97 | 0.97 | 0.97 | 0.66 | 0.47 | 0.03 |
| hop1_prompt | 0.99 | 0.01 | 0.91 | 0.01 | 0.94 | 0.97 | 0.97 | 0.82 | 0.39 | 0.03 |

### Paraphrase (186 items)

Baseline (M):

| prompt type | none | bridge | wrong_bridge | bridge_clamp | wrong_bridge_clamp | random_tok | random_dir | topk_light | topk_medium | topk_heavy |
|---|---|---|---|---|---|---|---|---|---|---|
| prompt | 1.00 | 0.28 | 0.92 | 0.53 | 0.98 | 0.99 | 0.98 | 0.49 | 0.24 | 0.01 |
| hop2_prompt | 1.00 | 0.16 | 0.97 | 0.56 | 0.99 | 0.99 | 0.99 | 0.61 | 0.42 | 0.05 |
| hop1_prompt | 1.00 | 0.00 | 0.92 | 0.00 | 0.99 | 0.99 | 0.99 | 0.62 | 0.31 | 0.02 |

Exp 2 (mclamp):

| prompt type | none | bridge | wrong_bridge | bridge_clamp | wrong_bridge_clamp | random_tok | random_dir | topk_light | topk_medium | topk_heavy |
|---|---|---|---|---|---|---|---|---|---|---|
| prompt | 0.92 | 0.70 | 0.94 | 0.86 | 0.92 | 0.93 | 0.92 | 0.80 | 0.66 | 0.31 |
| hop2_prompt | 0.99 | 0.61 | 0.98 | 0.82 | 0.98 | 0.99 | 0.99 | 0.76 | 0.81 | 0.37 |
| hop1_prompt | 0.95 | 0.00 | 0.92 | 0.16 | 0.94 | 0.94 | 0.94 | 0.81 | 0.76 | 0.55 |

Mctrl:

| prompt type | none | bridge | wrong_bridge | bridge_clamp | wrong_bridge_clamp | random_tok | random_dir | topk_light | topk_medium | topk_heavy |
|---|---|---|---|---|---|---|---|---|---|---|
| prompt | 0.98 | 0.35 | 0.94 | 0.62 | 0.97 | 0.97 | 0.97 | 0.63 | 0.57 | 0.11 |
| hop2_prompt | 0.99 | 0.29 | 0.97 | 0.65 | 0.98 | 0.99 | 0.99 | 0.65 | 0.61 | 0.10 |
| hop1_prompt | 0.98 | 0.00 | 0.94 | 0.00 | 0.96 | 0.98 | 0.98 | 0.63 | 0.45 | 0.16 |

## Next token (paper's metric), items base M solves

Same items and models, `prompt` row only; the full tables come from the commands below. On the three-hop and paraphrase sets every cell is within 0.01 of exact match (topk_heavy, mclamp paraphrase: 0.33 vs 0.31).

| set | model | prompt type | none | bridge | bridge_clamp | topk_heavy |
|---|---|---|---|---|---|---|
| 3-hop | M | prompt | 1.00 | 0.56 | 0.76 | 0.00 |
| 3-hop | mctrl | prompt | 0.96 | 0.72 | 0.92 | 0.00 |
| 3-hop | mclamp | prompt | 0.96 | 0.88 | 0.84 | 0.08 |
| OOD | M | prompt | 0.78 | 0.47 | 0.57 | 0.01 |
| OOD | mctrl | prompt | 0.78 | 0.53 | 0.69 | 0.04 |
| OOD | mclamp | prompt | 0.71 | 0.57 | 0.65 | 0.17 |
| Paraphrase | M | prompt | 1.00 | 0.28 | 0.53 | 0.01 |
| Paraphrase | mctrl | prompt | 0.98 | 0.35 | 0.62 | 0.11 |
| Paraphrase | mclamp | prompt | 0.92 | 0.70 | 0.86 | 0.33 |

The out-of-domain set is the only one where the two metrics part (M's clean `prompt` is 0.78 next-token vs 1.00 exact match): there the greedy answer often matches after its first token is not the expected answer's first token, which exact match allows and the next-token metric does not.

## All items (no filtering)

`prompt`, exact match, every item of each set (each model's `none` is its clean accuracy):

| set | model | none | bridge | bridge_clamp | wrong_bridge | topk_heavy | bridge2 | both_bridges |
|---|---|---|---|---|---|---|---|---|
| 3-hop (68) | M | 0.37 | 0.21 | 0.28 | 0.31 | 0.00 | 0.04 | 0.04 |
| 3-hop (68) | mctrl | 0.54 | 0.38 | 0.47 | 0.51 | 0.00 | 0.28 | 0.25 |
| 3-hop (68) | mclamp | 0.53 | 0.49 | 0.49 | 0.51 | 0.03 | 0.49 | 0.49 |
| OOD (117) | M | 0.70 | 0.37 | 0.48 | 0.61 | 0.02 | | |
| OOD (117) | mctrl | 0.70 | 0.41 | 0.54 | 0.71 | 0.03 | | |
| OOD (117) | mclamp | 0.65 | 0.46 | 0.52 | 0.62 | 0.17 | | |
| Paraphrase (213) | M | 0.87 | 0.26 | 0.47 | 0.82 | 0.01 | | |
| Paraphrase (213) | mctrl | 0.95 | 0.33 | 0.60 | 0.92 | 0.10 | | |
| Paraphrase (213) | mclamp | 0.90 | 0.69 | 0.84 | 0.91 | 0.29 | | |

mclamp's higher clean three-hop accuracy (0.53 vs 0.37) comes from the trained country relations (language, currency, capital), not from the person hop, which it gets worse (see the caveat). Mctrl reaches the same clean accuracy (0.54) without that failure, so the gain is plain fine-tuning.

Regenerate the filtered tables with (one per set; replace the dataset name):
`python -m evaluation.show_solved_table results/generalization/eval_M_jbypass_three_hop_all.json "results/generalization/eval_*_jbypass_three_hop_all.json"`

and the unfiltered ones with:
`python -m evaluation.show_table "results/generalization/eval_*_jbypass_three_hop_all.json"`
