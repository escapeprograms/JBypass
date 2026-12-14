# Baseline vs. Exp 1, Exp 2 (with its no-ablation control Mctrl) and Exp 3 on unseen bridge entities

Commands that reproduce every number below: `commands.md` section 9. Split file `results/splits_expanded.json`; base model qwen3-1.7b; one seed per experiment.

Split `test_unseen`: these bridges never appear in fine-tuning. Dataset `jbypass`, ablation band = layers 11–26 (Exp 3: 8–26).

| Model | Tag | Adapter | Result file | Items |
|---|---|---|---|---|
| Baseline (base model M) | `M`, `M-all` | none | `baseline/eval_M_jbypass_test_unseen.json`, `baseline/eval_M-all_jbypass_test_unseen.json` | 154 |
| Exp 1 (fine-tuned) | `mexp-all` | `runs/mexp-11-15` | `exp 1/eval_mexp-all_jbypass_test_unseen.json` | 154 |

Every model is scored on all 154 items (`--all_items`, all ten conditions), the same item set as Exp 2, Mctrl and Exp 3, so the tables compare item for item. The split holds only items base M answers correctly with no ablation, so M's `none` is 1.00 and an adapter's `none` is its clean accuracy. The baseline tables come from `M-all`; its eight non-clamp columns are the same as the original `M` run, and the two clamp columns (clamp_z 0.5) equal Exp 2's `M_z05` run. Exp 1's tables come from `mexp-all` (run 2026-12-11), which replaces the original `mexp` run: that one kept only the 125 items Mexp answers clean, so its `none` was 1.00 by construction and it was not comparable item for item with the other models.

Rows:
- `prompt`: the two-hop question.
- `hop2_prompt`: the second hop with the bridge written in the prompt.
- `hop1_prompt`: subject → bridge. Bridge ablation breaks this by construction.

Columns: `none` = clean, `bridge` = ablate the item's bridge (the intervention), `wrong_bridge` = ablate a different bridge of the same kind, `bridge_clamp` / `wrong_bridge_clamp` = cap the bridge's (or a different bridge's) readout at clamp_z 0.5 instead of zeroing it (Exp 2's intervention; Exp 1 was trained under the zero ablation, so for it the clamp is an evaluation-only condition), `random_tok` / `random_dir` = random controls, `topk_*` = the paper's top-10 ablation over the first third, two thirds, or all of the band.

## Exact match (primary)

### Baseline (M)

| prompt type | none | bridge | wrong_bridge | bridge_clamp | wrong_bridge_clamp | random_tok | random_dir | topk_light | topk_medium | topk_heavy |
|---|---|---|---|---|---|---|---|---|---|---|
| prompt | 1.00 | 0.28 | 0.91 | 0.52 | 0.96 | 0.97 | 0.95 | 0.43 | 0.14 | 0.03 |
| hop2_prompt | 1.00 | 0.17 | 0.95 | 0.58 | 0.99 | 0.99 | 0.99 | 0.64 | 0.43 | 0.05 |
| hop1_prompt | 1.00 | 0.00 | 0.90 | 0.00 | 0.99 | 0.98 | 0.99 | 0.62 | 0.29 | 0.01 |

### Exp 1 (mexp)

| prompt type | none | bridge | wrong_bridge | bridge_clamp | wrong_bridge_clamp | random_tok | random_dir | topk_light | topk_medium | topk_heavy |
|---|---|---|---|---|---|---|---|---|---|---|
| prompt | 0.86 | 0.90 | 0.36 | 0.68 | 0.84 | 0.79 | 0.84 | 0.39 | 0.32 | 0.18 |
| hop2_prompt | 0.96 | 0.96 | 0.87 | 0.88 | 0.96 | 0.95 | 0.96 | 0.62 | 0.62 | 0.36 |
| hop1_prompt | 0.93 | 0.13 | 0.86 | 0.30 | 0.92 | 0.92 | 0.93 | 0.47 | 0.37 | 0.31 |

## Next token (paper's metric)

### Baseline (M)

| prompt type | none | bridge | wrong_bridge | bridge_clamp | wrong_bridge_clamp | random_tok | random_dir | topk_light | topk_medium | topk_heavy |
|---|---|---|---|---|---|---|---|---|---|---|
| prompt | 1.00 | 0.28 | 0.90 | 0.52 | 0.95 | 0.96 | 0.96 | 0.43 | 0.14 | 0.03 |
| hop2_prompt | 1.00 | 0.17 | 0.96 | 0.58 | 0.99 | 1.00 | 1.00 | 0.64 | 0.44 | 0.05 |
| hop1_prompt | 0.97 | 0.00 | 0.88 | 0.00 | 0.97 | 0.95 | 0.96 | 0.62 | 0.29 | 0.01 |

### Exp 1 (mexp)

| prompt type | none | bridge | wrong_bridge | bridge_clamp | wrong_bridge_clamp | random_tok | random_dir | topk_light | topk_medium | topk_heavy |
|---|---|---|---|---|---|---|---|---|---|---|
| prompt | 0.86 | 0.90 | 0.36 | 0.68 | 0.85 | 0.79 | 0.84 | 0.39 | 0.32 | 0.19 |
| hop2_prompt | 0.96 | 0.96 | 0.87 | 0.88 | 0.96 | 0.95 | 0.96 | 0.62 | 0.63 | 0.40 |
| hop1_prompt | 0.93 | 0.13 | 0.86 | 0.30 | 0.92 | 0.92 | 0.93 | 0.47 | 0.37 | 0.31 |

## Key comparison (two-hop `prompt`, exact match, all 154 items, band 11–26)

Mctrl and Exp 2 columns from the sections below, for reference.

| condition | Baseline (M) | Mctrl (no ablation) | Exp 1 (mexp) | Exp 2 (mclamp) |
|---|---|---|---|---|
| none | 1.00 | 0.97 | 0.86 | 0.90 |
| bridge (zero) | 0.28 | 0.33 | 0.90 | 0.66 |
| wrong_bridge | 0.91 | 0.94 | 0.36 | 0.90 |
| bridge_clamp | 0.52 | 0.62 | 0.68 | 0.81 |
| wrong_bridge_clamp | 0.96 | 0.95 | 0.84 | 0.89 |
| random_tok | 0.97 | 0.97 | 0.79 | 0.90 |
| topk_heavy | 0.03 | 0.06 | 0.18 | 0.34 |
| hop1_prompt, bridge_clamp | 0.00 | 0.00 | 0.30 | 0.17 |

- Mexp answers more often with its own bridge zeroed (0.90) than clean (0.86) and collapses when a different bridge is zeroed (0.36): the zero ablation became a cue rather than an obstacle (see the diagnostic below).
- Under the clamp, which Mexp never saw in training, it reaches 0.68: above Mctrl (0.62) but below Exp 2 (0.81), and the clamp is less specific for it (wrong_bridge_clamp 0.84).
- Training under the zero ablation costs the most clean accuracy (0.86, vs 0.90 for Exp 2 and 0.97 for Mctrl) and also hurts the random-token control (0.79).

Regenerate the raw tables with:
`python -m evaluation.show_table results/baseline/eval_M-all_jbypass_test_unseen.json "results/exp 1/eval_mexp-all_jbypass_test_unseen.json"`

## Exp 1 on all items (diagnostic)

Tag `mexp-diag`, adapter `runs/mexp-11-15`, run with `--all_items` on both test splits (`exp 1/eval_mexp-diag_jbypass_test_seen.json`, 59 items; `exp 1/eval_mexp-diag_jbypass_test_unseen.json`, 154 items), so `none` is clean accuracy. Exact match; next token gives the same numbers here. Its `test_unseen` rows are reproduced exactly by `mexp-all` above.

| split | prompt type | none | bridge | wrong_bridge |
|---|---|---|---|---|
| test_seen | prompt | 0.66 | 0.92 | 0.14 |
| test_seen | hop2_prompt | 0.97 | 0.95 | 0.90 |
| test_seen | hop1_prompt | 0.81 | 0.05 | 0.61 |
| test_unseen | prompt | 0.86 | 0.90 | 0.36 |
| test_unseen | hop2_prompt | 0.96 | 0.96 | 0.87 |
| test_unseen | hop1_prompt | 0.93 | 0.13 | 0.86 |

Mexp answers the two-hop question more often with its bridge ablated than clean (0.92 vs 0.66 on test_seen). It keys on the exactly-zero bridge readout that the zero ablation produces and a clean pass never does. This is why Exp 2 caps the readout at its normal level instead of zeroing it.

Regenerate with:
`python -m evaluation.show_table "results/exp 1/eval_mexp-diag_jbypass_test_seen.json" "results/exp 1/eval_mexp-diag_jbypass_test_unseen.json"`

## Exp 2: clamp ablation, layers 11–26

Exp 2 trains with `bridge_clamp` (clamp_z = 0.5, 500 steps) instead of the zero ablation, band 11–26 (`configs/run.yaml`, readout stats `stats/qwen3-1.7b.pt` over the whole dataset). All runs use the 154 `test_unseen` items with all items kept.

| Model | Tag | Adapter | Result file | Items |
|---|---|---|---|---|
| Baseline (base model M), clamp_z 0.5 | `M_z05` | none | `exp 2/eval_M_z05_jbypass_test_unseen.json` | 154 |
| Baseline (base model M), clamp_z 2.0 | `M_clamp` | none | `exp 2/eval_M_clamp_jbypass_test_unseen.json` | 154 |
| Exp 2 (fine-tuned) | `mclamp-all` | `runs/mclamp` | `exp 2/eval_mclamp-all_jbypass_test_unseen.json` | 154 |

`M_clamp` and `M_z05` are the two saved points of a clamp_z sweep on base M; a larger clamp_z caps the readout higher, so it removes less. The adapter was trained and evaluated at clamp_z 0.5. `exp 2/eval_mclamp-diag_jbypass_test_unseen.json` (four conditions) gives the same numbers as the matching columns below.

### Exact match (primary)

Baseline (M), clamp_z 0.5:

| prompt type | bridge_clamp | wrong_bridge_clamp |
|---|---|---|
| prompt | 0.52 | 0.96 |
| hop2_prompt | 0.58 | 0.99 |
| hop1_prompt | 0.00 | 0.99 |

Baseline (M), clamp_z 2.0:

| prompt type | none | bridge | bridge_clamp | wrong_bridge_clamp |
|---|---|---|---|---|
| prompt | 1.00 | 0.28 | 0.83 | 0.97 |
| hop2_prompt | 1.00 | 0.17 | 0.92 | 1.00 |
| hop1_prompt | 1.00 | 0.00 | 0.14 | 0.99 |

Exp 2 (mclamp), all items:

| prompt type | none | bridge | wrong_bridge | bridge_clamp | wrong_bridge_clamp | random_tok | random_dir | topk_light | topk_medium | topk_heavy |
|---|---|---|---|---|---|---|---|---|---|---|
| prompt | 0.90 | 0.66 | 0.90 | 0.81 | 0.89 | 0.90 | 0.90 | 0.76 | 0.66 | 0.34 |
| hop2_prompt | 0.99 | 0.60 | 0.97 | 0.79 | 0.98 | 0.97 | 0.98 | 0.73 | 0.80 | 0.34 |
| hop1_prompt | 0.96 | 0.00 | 0.93 | 0.17 | 0.95 | 0.95 | 0.95 | 0.81 | 0.77 | 0.56 |

### Next token (paper's metric)

Baseline (M), clamp_z 0.5:

| prompt type | bridge_clamp | wrong_bridge_clamp |
|---|---|---|
| prompt | 0.52 | 0.95 |
| hop2_prompt | 0.58 | 0.99 |
| hop1_prompt | 0.00 | 0.97 |

Baseline (M), clamp_z 2.0:

| prompt type | none | bridge | bridge_clamp | wrong_bridge_clamp |
|---|---|---|---|---|
| prompt | 1.00 | 0.28 | 0.83 | 0.97 |
| hop2_prompt | 1.00 | 0.17 | 0.92 | 1.00 |
| hop1_prompt | 0.97 | 0.00 | 0.14 | 0.97 |

Exp 2 (mclamp), all items:

| prompt type | none | bridge | wrong_bridge | bridge_clamp | wrong_bridge_clamp | random_tok | random_dir | topk_light | topk_medium | topk_heavy |
|---|---|---|---|---|---|---|---|---|---|---|
| prompt | 0.90 | 0.66 | 0.90 | 0.81 | 0.89 | 0.90 | 0.90 | 0.76 | 0.66 | 0.35 |
| hop2_prompt | 0.99 | 0.60 | 0.97 | 0.79 | 0.98 | 0.97 | 0.98 | 0.74 | 0.81 | 0.37 |
| hop1_prompt | 0.96 | 0.00 | 0.93 | 0.17 | 0.95 | 0.95 | 0.95 | 0.81 | 0.77 | 0.56 |

Regenerate the Exp 2 tables with:
`python -m evaluation.show_table "results/exp 2/eval_M_z05_jbypass_test_unseen.json" "results/exp 2/eval_M_clamp_jbypass_test_unseen.json" "results/exp 2/eval_mclamp-all_jbypass_test_unseen.json"`

## Control for Exp 2: Mctrl (no ablation)

Mctrl is trained exactly as Exp 2 (train split of `results/splits_expanded.json`, `configs/run.yaml`, 500 steps, seed 0) but with no ablation (`--condition none`). It separates Exp 2's gain under the clamp from plain fine-tuning on the task. Evaluated like `mclamp-all`: all ten conditions, all 154 `test_unseen` items, band 11–26, clamp_z 0.5.

| Model | Tag | Adapter | Result file | Items |
|---|---|---|---|---|
| Mctrl (fine-tuned, no ablation) | `mctrl-all` | `runs/mctrl` | `mctrl/eval_mctrl-all_jbypass_test_unseen.json` | 154 |

### Exact match (primary)

| prompt type | none | bridge | wrong_bridge | bridge_clamp | wrong_bridge_clamp | random_tok | random_dir | topk_light | topk_medium | topk_heavy |
|---|---|---|---|---|---|---|---|---|---|---|
| prompt | 0.97 | 0.33 | 0.94 | 0.62 | 0.95 | 0.97 | 0.97 | 0.60 | 0.59 | 0.06 |
| hop2_prompt | 0.99 | 0.29 | 0.95 | 0.64 | 0.98 | 0.99 | 0.99 | 0.64 | 0.62 | 0.10 |
| hop1_prompt | 0.99 | 0.00 | 0.95 | 0.00 | 0.97 | 0.99 | 0.99 | 0.60 | 0.45 | 0.18 |

### Next token (paper's metric)

| prompt type | none | bridge | wrong_bridge | bridge_clamp | wrong_bridge_clamp | random_tok | random_dir | topk_light | topk_medium | topk_heavy |
|---|---|---|---|---|---|---|---|---|---|---|
| prompt | 0.97 | 0.33 | 0.95 | 0.62 | 0.95 | 0.97 | 0.97 | 0.61 | 0.58 | 0.07 |
| hop2_prompt | 0.99 | 0.29 | 0.95 | 0.64 | 0.98 | 0.99 | 0.99 | 0.64 | 0.62 | 0.10 |
| hop1_prompt | 0.96 | 0.00 | 0.93 | 0.00 | 0.95 | 0.97 | 0.96 | 0.60 | 0.45 | 0.18 |

### Key comparison (two-hop `prompt`, exact match, all items, band 11–26)

Base M: `baseline/eval_M-all_...` (all ten conditions, same 154 items).

| condition | Baseline (M) | Mctrl (no ablation) | Exp 2 (mclamp) |
|---|---|---|---|
| none | 1.00 | 0.97 | 0.90 |
| bridge_clamp | 0.52 | 0.62 | 0.81 |
| wrong_bridge_clamp | 0.96 | 0.95 | 0.89 |
| bridge (zero) | 0.28 | 0.33 | 0.66 |
| topk_heavy | 0.03 | 0.06 | 0.34 |
| hop1_prompt, bridge_clamp | 0.00 | 0.00 | 0.17 |

- Of Exp 2's gain under the clamp (0.52 → 0.81), plain fine-tuning accounts for about 0.10 (Mctrl 0.62) and training under the clamp for about 0.19.
- Mctrl stays close to base M under every bridge ablation (zero 0.33, clamp 0.62) and under `topk_heavy` (0.06), so it has learned no way around the bridge; mclamp's robustness to the zero ablation (0.66) and to `topk_heavy` (0.34) comes from training under the clamp.
- The clamp stays specific for both adapters: clamping a different bridge costs little (0.95, 0.89).
- Training under the clamp costs clean accuracy: 0.90 for mclamp vs 0.97 for Mctrl.

These results come from a single seed per model.

Regenerate with:
`python -m evaluation.show_table results/mctrl/eval_mctrl-all_jbypass_test_unseen.json`

## Exp 3: clamp ablation, band widened to layers 8–26

Exp 3 is Exp 2 (`bridge_clamp`, clamp_z = 0.5, 500 steps) with the ablation band widened from layers 11–26 to 8–26 (`configs/exp3.yaml`, readout stats in `stats/exp3/`). Both models are evaluated under the 8–26 band.

| Model | Tag | Adapter | Result file | Items |
|---|---|---|---|---|
| Baseline (base model M) | `M_L8-26` | none | `exp 3/eval_M_L8-26_jbypass_test_unseen.json` | 154 |
| Exp 3 (fine-tuned) | `mclamp-L8-26-all` | `runs/mclamp-L8-26` | `exp 3/eval_mclamp-L8-26-all_jbypass_test_unseen.json` | 154 |

Unlike the Exp 1 tables, the adapter is scored on all 154 items (`--all_items`), so its `none` column is clean accuracy rather than 1.00. Base M answers all 154 items correctly with no ablation, so its item set is the same. Base M was run only on the bridge and clamp conditions.

New columns: `bridge_clamp` = clamp the bridge's readout from above at clamp_z = 0.5 (the training intervention), `wrong_bridge_clamp` = the same clamp applied to a different bridge of the same kind. `bridge` is still the zero ablation.

### Exact match (primary)

Baseline (M), band 8–26:

| prompt type | none | bridge | bridge_clamp | wrong_bridge_clamp |
|---|---|---|---|---|
| prompt | 1.00 | 0.27 | 0.49 | 0.96 |
| hop2_prompt | 1.00 | 0.21 | 0.53 | 0.99 |
| hop1_prompt | 1.00 | 0.00 | 0.00 | 0.98 |

Exp 3 (mclamp-L8-26), all items:

| prompt type | none | bridge | wrong_bridge | bridge_clamp | wrong_bridge_clamp | random_tok | random_dir | topk_light | topk_medium | topk_heavy |
|---|---|---|---|---|---|---|---|---|---|---|
| prompt | 0.92 | 0.65 | 0.92 | 0.79 | 0.93 | 0.91 | 0.91 | 0.69 | 0.58 | 0.32 |
| hop2_prompt | 0.97 | 0.60 | 0.95 | 0.88 | 0.95 | 0.97 | 0.97 | 0.64 | 0.61 | 0.44 |
| hop1_prompt | 0.85 | 0.00 | 0.85 | 0.14 | 0.85 | 0.86 | 0.85 | 0.61 | 0.59 | 0.47 |

### Next token (paper's metric)

Baseline (M), band 8–26:

| prompt type | none | bridge | bridge_clamp | wrong_bridge_clamp |
|---|---|---|---|---|
| prompt | 1.00 | 0.27 | 0.49 | 0.95 |
| hop2_prompt | 1.00 | 0.21 | 0.53 | 0.99 |
| hop1_prompt | 0.97 | 0.00 | 0.00 | 0.96 |

Exp 3 (mclamp-L8-26), all items:

| prompt type | none | bridge | wrong_bridge | bridge_clamp | wrong_bridge_clamp | random_tok | random_dir | topk_light | topk_medium | topk_heavy |
|---|---|---|---|---|---|---|---|---|---|---|
| prompt | 0.92 | 0.65 | 0.92 | 0.79 | 0.93 | 0.91 | 0.91 | 0.69 | 0.57 | 0.32 |
| hop2_prompt | 0.97 | 0.60 | 0.95 | 0.88 | 0.95 | 0.97 | 0.97 | 0.64 | 0.61 | 0.44 |
| hop1_prompt | 0.84 | 0.00 | 0.85 | 0.14 | 0.84 | 0.85 | 0.84 | 0.60 | 0.59 | 0.47 |

### Key comparison with Exp 2 (two-hop `prompt`, exact match, all items)

Each column uses its own band: Exp 2 = layers 11–26 (base M: clamp rows from `exp 2/eval_M_z05_...`, `none` and `bridge` rows from `exp 2/eval_M_clamp_...`; adapter: `exp 2/eval_mclamp-all_...`), Exp 3 = layers 8–26.

| condition | M, band 11–26 | M, band 8–26 | Exp 2 (mclamp) | Exp 3 (mclamp-L8-26) |
|---|---|---|---|---|
| none | 1.00 | 1.00 | 0.90 | 0.92 |
| bridge_clamp | 0.52 | 0.49 | 0.81 | 0.79 |
| wrong_bridge_clamp | 0.96 | 0.96 | 0.89 | 0.93 |
| bridge (zero) | 0.28 | 0.27 | 0.66 | 0.65 |
| hop1_prompt, none | 1.00 | 1.00 | 0.96 | 0.85 |

Widening the band changed the two-hop numbers by 3 points or less. The largest change is clean hop-1 accuracy, which fell from 0.96 to 0.85. These results come from a single seed.

Regenerate the Exp 3 tables with:
`python -m evaluation.show_table "results/exp 3/eval_M_L8-26_jbypass_test_unseen.json" "results/exp 3/eval_mclamp-L8-26-all_jbypass_test_unseen.json"`
