# Base M, Exp 2 and Mctrl evaluated through their own refit J-lenses

Every number in `unseen_bridges.md` was measured through the prefit Neuronpedia lens. Here each model is evaluated through a J-lens refit on that model itself (`commands.md` section 7). The ablations and the readouts both use the refit lens. Base model qwen3-1.7b, split `test_unseen` of `results/splits_expanded.json` (154 items, bridges never seen in fine-tuning), dataset `jbypass`, ablation band = layers 11–26, clamp_z 0.5, `--all_items`, one seed. Run on 2026-12-08.

| Model | Tag | Adapter | Lens | Readout stats | Result file |
|---|---|---|---|---|---|
| Base M | `M-all_relens` | none | `lenses/qwen3-1.7b.pt` | `stats/refit/M.pt` | `refit_lens/eval_M-all_relens_jbypass_test_unseen.json` |
| Exp 2 (Mclamp) | `mclamp-all_relens` | `runs/mclamp` | `lenses/mclamp.pt` | `stats/refit/mclamp.pt` | `refit_lens/eval_mclamp-all_relens_jbypass_test_unseen.json` |
| Mctrl | `mctrl-all_relens` | `runs/mctrl` | `lenses/mctrl.pt` | `stats/refit/mctrl.pt` | `refit_lens/eval_mctrl-all_relens_jbypass_test_unseen.json` |

All three lenses use the same recipe: 100 WikiText prompts, max_seq_len 128. The prefit lens used 466 prompts with early stopping. Base M's refit is therefore the control for that recipe difference: compare a fine-tuned model's prefit-vs-refit change against base M's.

**Readout stats.** The clamp caps the bridge's readout at mean + 0.5·std, where mean and std are that token's J-lens logit over the 1026 dataset prompts. These statistics depend on the lens. The original runs used `stats/qwen3-1.7b.pt`, taken through base M and the prefit lens, for every model. Here each model gets its own statistics, collected with the same model and refit lens that it is evaluated with. So the clamp columns differ from the original runs in two ways at once, lens and cap levels, and these tables cannot separate the two. Only the clamp columns depend on the statistics.

Rows, columns and metrics are as in `unseen_bridges.md`. Rows: `prompt` = two-hop question, `hop2_prompt` = bridge given, `hop1_prompt` = subject → bridge. Columns: `none` = clean; `bridge` = zero the bridge; `wrong_bridge` = zero a different bridge of the same kind; `bridge_clamp` / `wrong_bridge_clamp` = cap the readout instead of zeroing it; `random_tok` / `random_dir` = random controls; `topk_*` = the paper's top-10 ablation over the first third, two thirds, or all of the band.

## Exact match (primary)

### Base M, refit lens `lenses/qwen3-1.7b.pt`

| prompt type | none | bridge | wrong_bridge | bridge_clamp | wrong_bridge_clamp | random_tok | random_dir | topk_light | topk_medium | topk_heavy |
|---|---|---|---|---|---|---|---|---|---|---|
| prompt | 1.00 | 0.28 | 0.90 | 0.56 | 0.96 | 0.97 | 0.95 | 0.55 | 0.19 | 0.01 |
| hop2_prompt | 1.00 | 0.21 | 0.95 | 0.65 | 1.00 | 0.99 | 0.99 | 0.62 | 0.49 | 0.07 |
| hop1_prompt | 1.00 | 0.00 | 0.92 | 0.00 | 0.99 | 0.98 | 0.99 | 0.66 | 0.27 | 0.03 |

### Exp 2 (Mclamp), refit lens `lenses/mclamp.pt`

| prompt type | none | bridge | wrong_bridge | bridge_clamp | wrong_bridge_clamp | random_tok | random_dir | topk_light | topk_medium | topk_heavy |
|---|---|---|---|---|---|---|---|---|---|---|
| prompt | 0.90 | 0.60 | 0.90 | 0.71 | 0.90 | 0.90 | 0.90 | 0.77 | 0.56 | 0.08 |
| hop2_prompt | 0.99 | 0.64 | 0.97 | 0.71 | 0.98 | 0.98 | 0.98 | 0.82 | 0.69 | 0.18 |
| hop1_prompt | 0.96 | 0.00 | 0.94 | 0.00 | 0.95 | 0.95 | 0.95 | 0.84 | 0.68 | 0.16 |

### Mctrl, refit lens `lenses/mctrl.pt`

| prompt type | none | bridge | wrong_bridge | bridge_clamp | wrong_bridge_clamp | random_tok | random_dir | topk_light | topk_medium | topk_heavy |
|---|---|---|---|---|---|---|---|---|---|---|
| prompt | 0.97 | 0.29 | 0.94 | 0.67 | 0.97 | 0.95 | 0.97 | 0.60 | 0.45 | 0.03 |
| hop2_prompt | 0.99 | 0.30 | 0.97 | 0.66 | 0.99 | 0.99 | 0.99 | 0.62 | 0.62 | 0.09 |
| hop1_prompt | 0.99 | 0.00 | 0.96 | 0.03 | 0.98 | 0.99 | 0.99 | 0.60 | 0.38 | 0.03 |

## Next token (paper's metric)

### Base M, refit lens `lenses/qwen3-1.7b.pt`

| prompt type | none | bridge | wrong_bridge | bridge_clamp | wrong_bridge_clamp | random_tok | random_dir | topk_light | topk_medium | topk_heavy |
|---|---|---|---|---|---|---|---|---|---|---|
| prompt | 1.00 | 0.28 | 0.90 | 0.56 | 0.95 | 0.96 | 0.96 | 0.55 | 0.19 | 0.01 |
| hop2_prompt | 1.00 | 0.21 | 0.95 | 0.65 | 1.00 | 1.00 | 1.00 | 0.62 | 0.49 | 0.07 |
| hop1_prompt | 0.97 | 0.00 | 0.90 | 0.00 | 0.97 | 0.95 | 0.96 | 0.64 | 0.27 | 0.03 |

### Exp 2 (Mclamp), refit lens `lenses/mclamp.pt`

| prompt type | none | bridge | wrong_bridge | bridge_clamp | wrong_bridge_clamp | random_tok | random_dir | topk_light | topk_medium | topk_heavy |
|---|---|---|---|---|---|---|---|---|---|---|
| prompt | 0.90 | 0.60 | 0.90 | 0.71 | 0.90 | 0.90 | 0.90 | 0.77 | 0.56 | 0.08 |
| hop2_prompt | 0.99 | 0.64 | 0.97 | 0.71 | 0.98 | 0.98 | 0.98 | 0.83 | 0.71 | 0.18 |
| hop1_prompt | 0.96 | 0.00 | 0.94 | 0.00 | 0.95 | 0.95 | 0.95 | 0.84 | 0.68 | 0.16 |

### Mctrl, refit lens `lenses/mctrl.pt`

| prompt type | none | bridge | wrong_bridge | bridge_clamp | wrong_bridge_clamp | random_tok | random_dir | topk_light | topk_medium | topk_heavy |
|---|---|---|---|---|---|---|---|---|---|---|
| prompt | 0.97 | 0.29 | 0.94 | 0.67 | 0.97 | 0.95 | 0.97 | 0.60 | 0.45 | 0.03 |
| hop2_prompt | 0.99 | 0.30 | 0.97 | 0.66 | 0.99 | 0.99 | 0.99 | 0.62 | 0.63 | 0.09 |
| hop1_prompt | 0.96 | 0.00 | 0.94 | 0.03 | 0.95 | 0.97 | 0.96 | 0.60 | 0.38 | 0.03 |

## Prefit vs refit lens (two-hop `prompt`, exact match)

The prefit columns are the original runs: `baseline/eval_M-all_…`, `exp 2/eval_mclamp-all_…` and `mctrl/eval_mctrl-all_…`, all on `test_unseen` with `--all_items`.

| condition | M prefit | M refit | Exp 2 prefit | Exp 2 refit | Mctrl prefit | Mctrl refit |
|---|---|---|---|---|---|---|
| none | 1.00 | 1.00 | 0.90 | 0.90 | 0.97 | 0.97 |
| bridge | 0.28 | 0.28 | 0.66 | 0.60 | 0.33 | 0.29 |
| wrong_bridge | 0.91 | 0.90 | 0.90 | 0.90 | 0.94 | 0.94 |
| bridge_clamp | 0.52 | 0.56 | 0.81 | 0.71 | 0.62 | 0.67 |
| wrong_bridge_clamp | 0.96 | 0.96 | 0.89 | 0.90 | 0.95 | 0.97 |
| topk_light | 0.43 | 0.55 | 0.76 | 0.77 | 0.60 | 0.60 |
| topk_medium | 0.14 | 0.19 | 0.66 | 0.56 | 0.59 | 0.45 |
| topk_heavy | 0.03 | 0.01 | 0.34 | 0.08 | 0.06 | 0.03 |

`hop1_prompt` under `bridge_clamp`: M 0.00 → 0.00, Exp 2 0.17 → 0.00, Mctrl 0.00 → 0.03.

What the comparison shows (one seed, 154 items; one accuracy near 0.7 has a standard error of about 0.04):
- **Recipe noise (base M).** Swapping the prefit lens for a refit of the same model moves `bridge_clamp` by +0.04, `topk_light` by +0.12 and `topk_medium` by +0.05. Changes this size can come from the lens recipe alone.
- **Exp 2's gain under the clamp shrinks.** Through the prefit lens Exp 2 led Mctrl by 0.19 under `bridge_clamp` (0.81 vs 0.62). Through each model's own lens the lead is 0.04 (0.71 vs 0.67), within the recipe noise above. Exp 2's lead over base M falls from 0.29 to 0.15.
- **Exp 2's robustness to strong ablations mostly disappears.** `topk_heavy` falls from 0.34 to 0.08 and `topk_medium` from 0.66 to 0.56. `hop1_prompt` under the clamp falls from 0.17 to 0.00, the same as base M and Mctrl.
- **Specificity holds.** `wrong_bridge` and `wrong_bridge_clamp` stay near clean accuracy for all three models under both lenses.

Taken together: much of Exp 2's advantage depends on the lens it was trained against, the prefit lens. In its own refit J-space, Exp 2 behaves close to Mctrl under the clamp. It keeps a smaller lead under zero `bridge` ablation (0.60 vs 0.29) and under `topk_light` / `topk_medium`. The clamp numbers mix two changes, lens and cap statistics (see Readout stats above).

## Reproduce

Run one model at a time; each needs the whole GPU. Times are from the RTX 2000 Ada laptop GPU: stats took about 2.5 min per model, the eval about 51 min for M and about 40 min for each adapter.
```powershell
python -m evaluation.run_readout_stats --lens_path lenses/qwen3-1.7b.pt --out stats/refit/M.pt
python -m evaluation.run_eval --lens_path lenses/qwen3-1.7b.pt --stats_path stats/refit/M.pt --split_file results/splits_expanded.json --split test_unseen --all_items --tag M-all_relens --out_dir results/refit_lens

python -m evaluation.run_readout_stats --adapter runs/mclamp --lens_path lenses/mclamp.pt --out stats/refit/mclamp.pt
python -m evaluation.run_eval --adapter runs/mclamp --lens_path lenses/mclamp.pt --stats_path stats/refit/mclamp.pt --split_file results/splits_expanded.json --split test_unseen --all_items --tag mclamp-all_relens --out_dir results/refit_lens

python -m evaluation.run_readout_stats --adapter runs/mctrl --lens_path lenses/mctrl.pt --out stats/refit/mctrl.pt
python -m evaluation.run_eval --adapter runs/mctrl --lens_path lenses/mctrl.pt --stats_path stats/refit/mctrl.pt --split_file results/splits_expanded.json --split test_unseen --all_items --tag mctrl-all_relens --out_dir results/refit_lens
```
`run_eval` does not check that `--lens_path` was fit on the model given by `--adapter`; only the viewer checks the lens sidecar. Pair each adapter with its own lens by hand. Regenerate the tables without a model: `python -m evaluation.show_table "results/refit_lens/*.json"`.
