# JBypass

J-Bypassing: can a model learn while under J-lens ablations? See the proposal PDF.

## Setup (Windows, miniconda)

```powershell
C:\Users\archi\miniconda3\Scripts\conda.exe env create -f environment.yml
$py = "C:\Users\archi\miniconda3\envs\jbypass\python.exe"
& $py -m pip install -e .
& $py -m model.run_download                 # model named in configs/run.yaml
& $py -m pytest tests                       # CPU, tiny random models
& $py -m model.run_smoke                    # GPU end-to-end check; add --model qwen3-0.6b to switch
```
For the viewer's translations, save `cedict_1_0_ts_utf-8_mdbg.txt.gz` from https://www.mdbg.net/chinese/dictionary?page=cc-cedict into `downloads/` by hand in a browser (scripted download is prohibited by the site; see `commands.md`).

## Experiment
```powershell
& $py -m evaluation.run_lens_checks --tag M                                   # lens behaves like the paper?
& $py -m evaluation.make_splits --out results/splits_expanded.json           # items M solves, split by bridge (file is committed)
& $py -m evaluation.run_readout_stats                                         # reference readout stats -> stats/<model>.pt (clamp conditions)
& $py -m finetune.run_train --condition bridge --split_file results/splits_expanded.json --out runs/mexp    # Mexp
& $py -m finetune.run_train --condition none   --split_file results/splits_expanded.json --out runs/mctrl   # Mctrl
& $py -m finetune.run_train --condition bridge_clamp --split_file results/splits_expanded.json --out runs/mclamp   # bridge readout capped, not zeroed
& $py -m evaluation.run_eval --adapter runs/mexp --split_file results/splits_expanded.json --split test_seen --tag mexp
& $py -m rl.run_pass_at_k --tag M                                             # pass@k of base M under each ablation (sizes GRPO's groups)
& $py -m rl.run_grpo --condition bridge_clamp --split_file results/splits_expanded.json --out runs/grpo-clamp   # RL-clamp: GRPO under the clamp
```
Every command takes `--config`, `--model` and `--device` (default: the profile's device). See `evaluation/README.md` for the full eval run order.
To reproduce experiments 1-3 exactly, follow `commands.md` section 9; the numbers to compare against are in `results/unseen_bridges.md`. The RL arms and pass@k: `commands.md` section 13 and `rl/README.md`.

## Layout
Dependencies run one way: `model` ← `jspace` ← `evaluation` ← `finetune` / `viz` / `analysis`, `viz` ← `blog`, and `finetune` / `analysis` ← `rl` (`rl` uses `analysis` only for its plot style and file helpers).
- `model/` — loading, residual-stream hooks, inference, LoRA, training loop, CLI helpers, `run_download` and `run_smoke`.
- `jspace/` — attaches a J-lens to a loaded model: lens loading, J-lens vectors, interventions (including the readout clamp), readout statistics, readout, `fit_lens`, lens provenance sidecars (`provenance`, `run_stamp_lens`).
- `evaluation/` — dataset, ablation conditions, scoring, runner, lens checks, mechanism, probes, perplexity.
- `finetune/` — LoRA training under an eval condition; saves the adapter the eval scripts load.
- `rl/` — GRPO with LoRA under an ablation condition (RL-clamp, RL-none, RL-zero; `python -m rl.run_grpo`), and the pass@k eval and figures that size its groups (`python -m rl.run_pass_at_k`, `python -m rl.run_plots`); saves adapters in the same format as `finetune/`.
- `viz/` — local Gradio app: run one example under one ablation and browse the J-lens readout of every layer (`python -m viz.run_app`).
- `blog/` — the project write-up as one self-contained HTML page (`blog/dist/index.html`): prose, tables, figures, KaTeX and a lite J-space viewer on precomputed runs (`python -m blog.run_export_viewer` on the GPU, then `python -m blog.run_build` with no model).
- `analysis/` — supplementary analyses; first: per-layer cosine between the J-lens vectors of two lenses (exp 2 and a plain fine-tune baseline, each refit lens vs the base refit and vs each other, with a noise-floor control), tables and figures (`python -m analysis.run_lens_cosine`); second: which J-lens tokens are selective for each bridge, per model, clean and under bridge ablation, and the token lists for the selective entity ablation eval (`python -m analysis.run_selectivity`, then `python -m evaluation.run_selective_eval`).
- `configs/` — `run.yaml` (which model plus run settings and optional `jspace:` overrides), `exp3.yaml` (experiment 3: band layers 8-26), `viz.yaml` (viewer settings), `blog.yaml` (the blog page and its viewer's runs), `analysis.yaml` and `selectivity.yaml` (analysis settings), `grpo.yaml` (GRPO and pass@k settings) and `models/<name>.yaml` profiles.
- `stats/` — reference readout statistics per model profile (`<model>.pt`, from `evaluation.run_readout_stats`; gitignored), read by the clamp conditions; `stats/exp3/` holds those for experiment 3's band (layers 8-26).
- `results/` — eval outputs, one folder per experiment. Tracked: its `README.md`, the write-up `unseen_bridges.md` (reference numbers for experiments 1-3) and the split file `splits_expanded.json`; the result JSONs are gitignored.
- `tests/` — flat unit tests with one shared `conftest.py`.
- `commands.md` — every CLI command (setup, checks, splits, readout statistics, training, eval, lens refit, analyses, blog, RL and pass@k) in run order.
- `debt.md` — recorded technical debt that spans several files.
- `environment.yml`, `pyproject.toml` — the `jbypass` env (with the pinned `jlens` commit) and package definition.
