# results/

Outputs of the `evaluation.*` scripts, one folder per run (pick it with `--out_dir`; default is `results/` itself). The result files are gitignored; only this README, `unseen_bridges.md`, `generalization.md`, `ood_set_rebuild.md`, `refit_lens.md` and `splits_expanded.json` are tracked.

- `splits_expanded.json`: train / test_seen / test_unseen item lists (334 / 59 / 154) from `python -m evaluation.make_splits --out results/splits_expanded.json`; the split behind every reported number (shared by every run; the viewer reads it too).
- `unseen_bridges.md`: write-up of the reference numbers on `test_unseen`: base M vs Exp 1, Exp 2 (with its no-ablation control Mctrl) and Exp 3. Commands to reproduce them: `commands.md` section 9.
- `generalization.md`: write-up of base M vs Exp 2 (Mclamp) and its no-ablation control Mctrl on the test-only sets (out-of-domain 2-hop, paraphrase of `test_unseen`), and why the 3-hop results were withdrawn and the rebuilt 3-hop set is not evaluated on qwen3-1.7b. Commands: `commands.md` section 9b.
- `ood_set_rebuild.md`: why the first out-of-domain set (v1) was retired (city/country and food/color audit, with its results) and how the current set (v2: city -> river, company -> HQ city, team -> home city, sport -> players) was found and vetted on base M (sources, rounds, review fixes, scoring fixes).
- `refit_lens.md`: write-up of base M, Exp 2 (Mclamp) and Mctrl on `test_unseen`, each evaluated through its own refit J-lens (`lenses/<name>.pt`) with readout stats collected through that lens (`stats/refit/<name>.pt`), next to the prefit-lens numbers; commands inside.
- `refit_lens/`: the result files behind it (tags `M-all_relens`, `mclamp-all_relens`, `mctrl-all_relens`, all ten conditions, `--all_items`) and `run.log`.
- `generalization/`: the result files behind it (tags `M`, `mclamp`, `mctrl`, all run with `--all_items`; logs `run.log`, `run_mctrl.log`, `run_paraphrase_154.log` for the 2026-12-09 paraphrase rerun). Superseded runs: `old_213_items/` (paraphrase incl. `test_seen`), `old_person_chains/` (the withdrawn 68-item 3-hop set) and `old_ood_v1/` (the 117-item out-of-domain set v1, `ood_set_rebuild.md`).
- `vetting/`: `evaluation.vetting.run_vet` outputs, base M on each vetting round (`vet_M_round1.json` ... `vet_M_round4.json`); the tables in `ood_set_rebuild.md` §2d come from `evaluation.vetting.show_vet` on them (`commands.md` section 9c).
- `baseline/`: base model M with no adapter (tags `M`, `baseline`, `merged`): eval, lens checks, mechanism, perplexity; tag `M-all` is base M on `test_unseen` under all ten conditions (clamp ones included, `--all_items`), log `run_M-all.log`.
- `exp 1/`: Mexp, adapter `runs/mexp-11-15` trained under the zero bridge ablation (tags `mexp`, `mexp-diag`).
- `exp 2/`: Mclamp, adapter `runs/mclamp` trained under `bridge_clamp` with clamp_z = 0.5 (tags `mclamp-all`, `mclamp-diag`), plus the clamp_z sweep on base M (tags `M_clamp` at clamp_z 2.0, `M_z05` at 0.5).
- `mctrl/`: Mctrl, adapter `runs/mctrl` trained with no ablation (`--condition none`; otherwise as exp 2), on `test_unseen`, all ten conditions, `--all_items` (tag `mctrl-all`, the control for exp 2's `mclamp-all`), and `run.log`.
- `exp 3/`: Exp 2 with the band widened to layers 8-26 (`configs/exp3.yaml`), adapter `runs/mclamp-L8-26` (tag `mclamp-L8-26-all`), plus base M under the same band (tag `M_L8-26`).
- `analysis/lens_cosine/`: `python -m analysis.run_lens_cosine` (`analysis/README.md`): per comparison (`exp2_vs_base`, `mctrl_vs_base`, `exp2_vs_mctrl`, `refit_noise`; set in `configs/analysis.yaml`) one `layer_NN.csv` per layer (every token, increasing cosine), `extremes.txt`, `comparison.pt`, `tracked.csv`; at the top `summary.json`, `rank_curves.png`, `layer_summary.png`, `group_ranks.png`.
- `smoke/`: smoke test of the Mexp pipeline (`runs/smoke_mexp`, tag `smoke_mexp`).

File names: `eval_<tag>_<dataset>_<split or all>.json`, `mechanism_<tag>_...json`, `perplexity_<tag>.json`, `lens_checks_<tag>.json`.
