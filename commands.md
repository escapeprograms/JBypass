# Commands

Every command runs from the repo root in the `jbypass` env. On Windows, without activating the env:
```powershell
$py = "C:\Users\archi\miniconda3\envs\jbypass\python.exe"   # then use `& $py -m ...` in place of `python -m ...`
```
With the env active (`conda activate jbypass`), plain `python -m ...` works. Add `--help` to any command to list its flags.

**Model names used below:** M is the base model with no fine-tuning. Mexp is fine-tuned while the bridge is ablated (the experiment). Mctrl is fine-tuned with no ablation (control). Mrand is fine-tuned under a random ablation of the same size (control).

## Shared flags

**Every command** takes these:
| flag | default | what it does |
|---|---|---|
| `--config <path>` | `configs/run.yaml` | Run settings file: which model, generation length, LoRA rank, training steps, batch size, learning rate, seed, and an optional `jspace:` section that overrides J-space settings (any field of `JSpaceConfig` in `jspace/config.py`), e.g. `band_layers: [8, 26]` (inclusive layer indices, replacing the default band = layers 11-26), `clamp_z`, `readout_stats_dir` (relative to the YAML's folder). Unknown keys stop with an error. Training, readout statistics, every eval command and the viewer all read it, so one `--config` fixes the band for a whole experiment. `configs/run.yaml` has no `jspace:` section (defaults = exp 2); `configs/exp3.yaml` is experiment 3 (section 9). |
| `--model <name>` | `model:` in run.yaml (`qwen3-1.7b`) | Model profile from `configs/models/<name>.yaml`. Overrides run.yaml. Options: `qwen3-1.7b`, `qwen3-0.6b`. |
| `--device <name>` | the profile's `device` (`cuda`) | Where to run: `cuda`, `cpu` or `mps` (Mac). |

**Every eval command** (`evaluation.*`) also takes these:
| flag | default | what it does |
|---|---|---|
| `--tag <name>` | `M` | A label for the run. It is printed in the log and used in the output filename (`<out_dir>/eval_<tag>_...json`), so runs don't overwrite each other. Use `M` for the base model and the adapter's name for a fine-tuned one (`mexp`, `mctrl`, ...). It does not change what gets computed. |
| `--adapter <dir>` | none (base model M) | Loads a LoRA adapter saved by `finetune.run_train` (or `rl.run_grpo`, section 13), so you evaluate Mexp, Mctrl or Mrand instead of M. |
| `--lens_path <file.pt>` | the profile's prefit lens (downloaded from Neuronpedia) | Uses a different J-lens for the ablations and readouts, e.g. one refit with `jspace.fit_lens`. |
| `--stats_path <file.pt>` | `<readout_stats_dir>/<model>.pt` if it exists, else none (`stats/qwen3-1.7b.pt` with run.yaml, `stats/exp3/qwen3-1.7b.pt` with exp3.yaml) | Reference readout statistics from `evaluation.run_readout_stats` (section 3b). Needed only by the clamp conditions; an adapter uses base M's file (stats are keyed by model profile). |
| `--limit <N>` | all items | Uses only the first N items of each dataset. For quick test runs. |
| `--out_dir <dir>` | `results` | Folder the result JSON is written to. Give each run (experiment) its own folder, e.g. `--out_dir "results/exp 3"`; it is created if missing. Existing layout: `results/baseline/` (base M), `results/exp 1/` (Mexp), `results/exp 2/` (Mclamp and the clamp_z sweep on M), `results/smoke/`. |

**Splits flags** (`run_eval`, `run_mechanism`):
| flag | default | what it does |
|---|---|---|
| `--split_file <path>` | none (whole dataset) | JSON file written by `evaluation.make_splits`. |
| `--split <name>` | none | Which part of the split file to use: `train`, `test_seen` (new questions about bridges seen in training) or `test_unseen` (bridges never seen in training). Needs `--split_file`. |

---

## 1. Setup (once)
```powershell
conda env create -f environment.yml
conda activate jbypass
pip install -e .
python -m model.run_download                    # downloads the model named in configs/run.yaml
python -m model.run_download --model qwen3-0.6b # downloads another profile
```
`model.run_download` saves the weights and tokenizer to the Hugging Face cache. It takes only the shared flags.

For the viewer's click-to-translate box (section 8), download the CC-CEDICT dictionary **by hand in a browser**: open https://www.mdbg.net/chinese/dictionary?page=cc-cedict, download `cedict_1_0_ts_utf-8_mdbg.txt.gz`, and save it as `downloads/cedict_1_0_ts_utf-8_mdbg.txt.gz` in the repo root (gitignored). There is no download command: the site states that automated or scripted access is prohibited. Without the file, `viz.run_app` stops at startup; set `dictionary_file: null` in `configs/viz.yaml` to run without translations.

## 2. Checks
```powershell
python -m pytest tests                          # unit tests on CPU with tiny random models; no download needed
python -m model.run_smoke                       # end-to-end GPU check: generation, hooks, residual capture, a few LoRA steps
python -m evaluation.run_lens_checks --tag M    # does the lens reproduce the paper's results on this model?
```
- `run_smoke` takes only the shared flags. It stops with an error at the first check that fails.
- `run_lens_checks` reports the bridge's lens readout (pass@k), clean and with the bridge ablated, plus the paper's swap check. It writes `<out_dir>/lens_checks_<tag>.json` (default `results/`).

## 3. Data and splits
```powershell
python -m evaluation.data.build_jbypass_dataset               # rebuilds evaluation/data/jbypass_two_hop.json (already in the repo)
python -m evaluation.data.build_generalization_dataset        # rebuilds the three test-only sets (section 9b; already in the repo)
python -m evaluation.make_splits --out results/splits_expanded.json    # train / test splits (already committed; this overwrites it)
```
`make_splits` keeps the jbypass items that M answers correctly on all three prompt types, then splits them by bridge (seed 0). The split file behind the reported numbers is committed as `results/splits_expanded.json`; rerun only to regenerate it (section 9).
| flag | default | what it does |
|---|---|---|
| `--out <path>` | `results/splits.json` | Where to write the split file. Every command in this file passes `results/splits_expanded.json` instead. |
| `--unseen_frac <float>` | `0.3` | Share of bridges held out entirely for `test_unseen`. The remaining bridges' items are split into `train` and `test_seen`. |

It also takes the eval flags (`--adapter`, `--lens_path`, `--limit`). Normally you run it on base M with no extra flags.

## 3b. Readout statistics (for the clamp conditions)
```powershell
python -m evaluation.run_readout_stats                                            # -> stats/qwen3-1.7b.pt
python -m evaluation.run_readout_stats --config configs/exp3.yaml                 # band 8-26 -> stats/exp3/qwen3-1.7b.pt
python -m evaluation.run_readout_stats --split_file results/splits_expanded.json --split train --out stats/train.pt
```
The clamp exists because the Mexp adapter answered better with the bridge ablation on than off (0.92 vs 0.66 on test_seen), so it was keying on the exactly-zero bridge readout that `bridge` produces and a clean pass never does; `bridge_clamp` instead lowers the readout only to its normal level. `run_readout_stats` records that normal level: for every token and every band layer, the mean and standard deviation of its J-lens logit over the dataset's prompts (each prompt leaves out its own bridge's tokens). The clamp caps the bridge at mean + `clamp_z` x std (`JSpaceConfig.clamp_z`, 0.5; override with `jspace: {clamp_z: ...}` in the `--config` file). Statistics cover only the band's layers, so run it once per model profile and band (i.e. per `--config` whose band differs), before evaluating or training with `bridge_clamp` / `wrong_bridge_clamp`; every later command with the same `--config` loads `<readout_stats_dir>/<model>.pt` automatically. It prints the number of texts, editable positions, band layers and the output path.
| flag | default | what it does |
|---|---|---|
| `--dataset <name>` | `jbypass` | Dataset whose prompts are the reference texts. |
| `--split_file <path>`, `--split <name>` | none (whole dataset) | Restrict the reference texts to one split. |
| `--out <path>` | `<readout_stats_dir>/<model>.pt` (`stats/` by default, `stats/exp3/` with exp3.yaml) | Where to write the statistics. Another path must then be passed as `--stats_path` to later commands. |

It also takes the shared and eval flags (`--adapter`, `--lens_path`, `--limit`; `--stats_path` is accepted but not needed). The command also loads the existing default file of its `--config`, so if `<readout_stats_dir>/<model>.pt` no longer fits that config's band, delete it before rerunning. A config with a different band should set its own `readout_stats_dir` (as `configs/exp3.yaml` does with `stats/exp3/`) so each band keeps its own file.

## 4. Baselines on base model M
```powershell
python -m evaluation.run_eval --dataset jbypass --tag M
python -m evaluation.run_eval --dataset paper_probe_swap --tag M --fields prompt
python -m evaluation.run_mechanism --tag M
python -m evaluation.run_perplexity --tag M
```
Quick first try: add `--limit 10 --conditions none,bridge`.

### `evaluation.run_eval`: accuracy under each ablation
Prints and saves a table of accuracy for each condition and prompt type. Output: `<out_dir>/eval_<tag>_<dataset>_<split or all>.json`.
| flag | default | what it does |
|---|---|---|
| `--dataset <name>` | `jbypass` | `jbypass` (our 1032 items), `paper_probe_swap` or `paper_multihop` (Anthropic's sets), or a test-only set: `jbypass_three_hop`, `jbypass_ood_two_hop`, `jbypass_paraphrase` (section 9b). |
| `--conditions <a,b,...>` | all ten (the two clamp ones need section 3b) | Comma-separated ablations to run, with no spaces (see the table below). |
| `--fields <a,b,...>` | `prompt,hop2_prompt,hop1_prompt` | Which prompt types to score. `prompt` is the two-hop question (main metric). `hop2_prompt` gives the bridge and asks for the answer (fair one-hop control). `hop1_prompt` asks for the bridge itself. Anthropic's datasets only have `prompt`, so pass `--fields prompt` for them. |
| `--all_items` | off | Keeps items that M gets wrong with no ablation. By default those are dropped, so accuracy measures what the ablation breaks. |

It also takes the shared, eval and split flags.

**Ablation conditions** (`--conditions` values):
| name | what it removes |
|---|---|
| `none` | nothing (clean accuracy) |
| `bridge` | the J-lens vectors of the item's bridge, over the ablation band (the intervention) |
| `wrong_bridge` | the same, for a different bridge of the same kind (checks that the ablation is specific) |
| `bridge_clamp` | lowers the bridge's J-lens readout over the band to its normal level (mean + `clamp_z` x std from section 3b) only where it is higher; other positions are untouched |
| `wrong_bridge_clamp` | the same clamp, for a different bridge of the same kind (specificity control for the clamp) |
| `random_tok` | J-lens vectors of the same number of random word tokens |
| `random_dir` | the same number of random Gaussian directions |
| `topk_light`, `topk_medium`, `topk_heavy` | the paper's ablation: the top 10 active J-lens vectors at each position, over the first third, two thirds, or all of the band |

### `evaluation.show_table`: reprint saved eval tables
```powershell
python -m evaluation.show_table results/baseline/eval_M_jbypass_all.json "results/exp 1/eval_mexp_*.json"
```
Prints the exact-match and next-token tables of saved `run_eval` results, rebuilt from their per-item records, without loading a model. Takes one or more files or glob patterns (quote patterns; the script expands them). No other flags. Writes nothing.

### `evaluation.run_mechanism`: how the model gets around the ablation
For each condition it saves the bridge's J-lens rank at each layer and position, plus the accuracy of linear probes that predict the bridge from the residual stream. Output: `<out_dir>/mechanism_<tag>_<dataset>_<split or all>.json`.
| flag | default | what it does |
|---|---|---|
| `--dataset <name>` | `jbypass` | As in `run_eval`. |
| `--conditions <a,b,...>` | `none,bridge` | Conditions to analyze under. |
| `--extra_lens <label>=<path>` | none | Also runs the analysis with another lens and saves it under `<label>`, next to the original lens's results. You can repeat it, e.g. `--extra_lens recomputed=lenses/mexp.pt`. |

It also takes the shared, eval and split flags.

### `evaluation.run_perplexity`: did fine-tuning damage general language modeling?
Perplexity on held-out WikiText. Output: `<out_dir>/perplexity_<tag>.json`. Takes only the shared and eval flags. `--limit` sets the number of texts, and `--lens_path` is accepted but ignored.

## 5. Train
Steps, batch size, learning rate, LoRA rank and seed all come from `configs/run.yaml`. `train.steps` is 500, the value experiments 1-3 used; 4 is enough for a smoke test. To try settings without editing it, copy it and pass `--config <copy>`.
```powershell
python -m finetune.run_train --condition bridge       --split_file results/splits_expanded.json --out runs/mexp    # Mexp
python -m finetune.run_train --condition none         --split_file results/splits_expanded.json --out runs/mctrl   # Mctrl
python -m finetune.run_train --condition random_tok   --split_file results/splits_expanded.json --out runs/mrand   # Mrand
python -m finetune.run_train --condition bridge_clamp --split_file results/splits_expanded.json --out runs/mclamp  # clamp experiment (needs section 3b)
```
`finetune.run_train` trains a LoRA adapter on the `train` split, with the chosen ablation applied during every forward pass.
| flag | default | what it does |
|---|---|---|
| `--condition <name>` | required | The ablation applied during training: `bridge` (Mexp), `none` (Mctrl), `random_tok` or `random_dir` (Mrand), `bridge_clamp` (bridge readout capped at its normal level instead of zeroed; needs section 3b). |
| `--split_file <path>` | required | Split file from `make_splits`. Training always uses its `train` split. |
| `--out <dir>` | required | Folder to save the adapter in, along with `train_info.json` (condition, seeds, stats file used, `clamp_z`, `band` layers, per-step losses). Pass this folder to the eval commands as `--adapter`. |
| `--lens_path <file.pt>` | the profile's prefit lens | The lens whose vectors are ablated during training. |
| `--stats_path <file.pt>` | `<readout_stats_dir>/<model>.pt` if it exists | Reference readout statistics for `bridge_clamp`. |

It also takes the shared flags. It prints the loss at every step and the peak GPU memory at the end.

## 6. Evaluate fine-tuned models
Same commands as section 4, plus `--adapter`, the split flags, and a `--tag` naming the model. Run each one for every adapter (`mexp`, `mctrl`, `mrand`) and for both `test_seen` and `test_unseen`:
```powershell
python -m evaluation.run_eval       --adapter runs/mexp --split_file results/splits_expanded.json --split test_seen --tag mexp --out_dir "results/exp 1"
python -m evaluation.run_mechanism  --adapter runs/mexp --split_file results/splits_expanded.json --split test_seen --tag mexp --out_dir "results/exp 1"
python -m evaluation.run_perplexity --adapter runs/mexp --tag mexp --out_dir "results/exp 1"
```
The split name is already in the output filename, so `--tag mexp` is enough for both splits. `run_perplexity` has no split, so run it once per adapter.

## 7. Recompute the lens after training
The refit lenses for exp 2, exp 3, the no-ablation baseline and base M (shown by the viewer, section 8; compared in section 10); run them one at a time, since each needs the whole GPU:
```powershell
python -m jspace.fit_lens --adapter runs/mclamp       --n_prompts 100 --dim_batch 8 --out lenses/mclamp.pt        # exp 2 adapter
python -m jspace.fit_lens --adapter runs/mclamp-L8-26 --n_prompts 100 --dim_batch 8 --out lenses/mclamp-L8-26.pt  # exp 3 adapter
python -m jspace.fit_lens --adapter runs/mctrl --n_prompts 100 --dim_batch 8 --out lenses/mctrl.pt   # no-ablation baseline (Mctrl)
python -m jspace.fit_lens                             --n_prompts 100 --dim_batch 8 --out lenses/qwen3-1.7b.pt    # base M, control
```
`jspace.fit_lens` fits a new J-lens with Anthropic's `jlens.fit` on WikiText prompts, the same corpus the prefit lens used, with the adapter active (not merged). The band does not affect a fit, so no `--config` is needed. The base-M fit is a control: it uses the same recipe as the adapter fits, while the prefit Neuronpedia lens used a different one (466 prompts with early stopping, longer prompts; `jlens.fit` has no early stopping), so compare an adapter's refit with the base-M refit, not only with the prefit lens.

Cost on this 8 GB laptop GPU at `--dim_batch 8`: with an adapter attached, 52-56 s per prompt with nothing else on the GPU and about 65 s with a game open (100 prompts: exp 2 took 1 h 37 min, exp 3 1 h 27 min); the base model without an adapter runs at about 38 s per prompt (1 h 03 min). `--dim_batch 16` exceeds dedicated GPU memory: the Windows driver spills into shared memory instead of failing, and no prompt finished in 15 minutes.

The fit writes a checkpoint `<out>.ckpt` every 10 prompts (`fit_checkpoint_every` in a `jspace:` section; `null` = only at the end) and resumes from it: rerun an interrupted fit with the same command. Rerunning the same `--out` with a larger `--n_prompts` extends the fit (e.g. 100 -> 200 prompts costs only the new 100).

Before fitting, the fit writes a provenance sidecar `<out>.json` (profile, adapter folder name, sha256 of the adapter's `adapter_model.safetensors`, and the recipe: corpus, `n_prompts`, `max_seq_len`). Resuming checks it: a checkpoint whose sidecar names another model, adapter, retrained adapter weights or recipe (other than `n_prompts`) is refused, and so is a checkpoint with no sidecar (delete the checkpoint, or stamp the lens first); so a different model or adapter needs a different `--out`. The viewer checks the same sidecar before it reads a model through its refit lens.
| flag | default | what it does |
|---|---|---|
| `--out <path>` | required | Where to save the lens `.pt`. A checkpoint `<out>.ckpt` is written while it runs and resumed from, and the provenance sidecar `<out>.json` before it starts. |
| `--adapter <dir>` | none (base M) | Fits the lens on the fine-tuned model instead of M. |
| `--n_prompts <N>` | `1000` | Number of WikiText prompts to fit on. Fewer is faster and rougher. |
| `--dim_batch <N>` | `32` | Number of dimensions `jlens.fit` processes at once. Lower it if you run out of GPU memory (8 on an 8 GB GPU). |

It also takes the shared flags.

Lenses fitted before sidecars existed (exp 2, exp 3 and base M above; the Mctrl fit writes its own sidecar) are stamped once by hand with `jspace.run_stamp_lens`, which loads no model and writes an `"asserted"` sidecar:
```powershell
python -m jspace.run_stamp_lens --lens lenses/mclamp.pt       --adapter runs/mclamp       --n_prompts 100
python -m jspace.run_stamp_lens --lens lenses/mclamp-L8-26.pt --adapter runs/mclamp-L8-26 --n_prompts 100
python -m jspace.run_stamp_lens --lens lenses/qwen3-1.7b.pt                               --n_prompts 100
```
It refuses a lens that already has a sidecar, an `--n_prompts` that differs from the count stored in the lens, an adapter saved from another profile (`--model`), and an adapter whose weights file is newer than the lens (retrained after the fit: refit instead). It also takes the shared flags (only the profile name is used).

Then compare the new lens with the original side by side, or ablate with it:
```powershell
python -m evaluation.run_mechanism --adapter runs/mexp --extra_lens recomputed=lenses/mexp.pt --split_file results/splits_expanded.json --split test_seen --tag mexp
python -m evaluation.run_eval      --adapter runs/mexp --lens_path lenses/mexp.pt --split_file results/splits_expanded.json --split test_seen --tag mexp_relens
```
The second command uses a new tag (`mexp_relens`) so it doesn't overwrite the results from section 6.

## 8. Visualize
```powershell
python -m viz.run_app                                   # then open http://127.0.0.1:7860
python -m viz.run_app --config configs/exp3.yaml        # exp 3 band (layers 8-26)
python -m viz.run_app --device cpu                      # no GPU (slow)
```
`viz.run_app` starts a local Gradio app for looking at one example at a time: it generates under one ablation and shows the J-lens readout of every layer over the prompt and the response (jlens's heatmap page), through the original lens and through the model's refit lens. The page opens at once without loading a model (startup loads only the tokenizer); a model loads on the first **Run** (a few seconds on GPU). The first run in each process downloads d3 from a CDN, so it needs internet once. An env created before gradio was added needs `pip install gradio==6.32.0` and `pip install -e .` (a fresh `conda env create -f environment.yml` already has it). At startup it prints `CC-CEDICT: <N> entries, <M> headwords <- <path>` (or `Translations off (dictionary_file: null)`); it stops with an error naming the download page if the dictionary file from section 1 is missing.
| flag | default | what it does |
|---|---|---|
| `--config <path>` | `configs/run.yaml` | Run settings; `generation.max_new_tokens` is the response length, and its `jspace:` section sets the band and readout statistics (e.g. `configs/exp3.yaml` for layers 8-26). |
| `--model <name>` | `model:` in run.yaml | The base model of this viewer: the model dropdown lists it and its adapters only. Must have a prefit lens (`qwen3-1.7b`). |
| `--device <name>` | the profile's `device` | Where every model choice runs. |
| `--viz_config <path>` | `configs/viz.yaml` | Viewer settings: adapters folder, refit-lens folder (`lenses_dir`), split file, top-n, tracked-token cap, iframe height, host and port. |

**Which `--config` for which adapter:** the ablations use the band of the viewer's `--config`, so open `runs/mclamp` (exp 2) with the default `configs/run.yaml` (band 11-26) and `runs/mclamp-L8-26` (exp 3) with `--config configs/exp3.yaml` (band 8-26). Both adapters are listed under either config; with ablation `none` the band does not matter.

What you can do in the UI, top to bottom:
- **Dataset / Split**, then **Example** (or **Random example**): splits come from `results/splits_expanded.json` (`all` = no filter); only items whose bridge the lens can read are listed.
- **Prompt field / Ablation**: only the fields the item has and the conditions that can be built for it (`wrong_bridge` / `wrong_bridge_clamp` need a swap bridge; the clamp conditions appear only when `<readout_stats_dir>/<model>.pt` of `--config` exists). `none` is the clean run. The item card below shows the prompt, bridge and expected answers.
- **Model**, then **Run**: the base model or any adapter in `runs/` trained from it (only one model is in memory; running another model reloads). Run generates and shows the response, whether it is correct, and the heatmaps.
- **Result cache**: every run is kept for the selected question, so flipping the model dropdown back to a model that already ran shows its result at once with no reload (in either tab); a model not yet run shows "Not run yet ... Press Run.". Changing the question clears the result on screen, and the first Run on a new question drops the old question's results. The table above the summary lists every run of the question (model, prompt field, ablation, response, correct).
- **Two lens tabs**: "Original lens" reads the model through the base model's prefit lens; "Refit lens (this model)" through the model's own refit lens: `lenses/<adapter folder name>.pt`, or `lenses/<profile>.pt` for the base model (section 7). Generation and the ablations always use the original lens; the refit lens only reads out. Without a refit lens the tab shows the command that fits one. A refit lens must have a provenance sidecar naming this model (section 7), else Run raises. Lenses are found at startup, so **restart the viewer after fitting a lens**.
- **Heatmap**: click a cell for its top tokens, click a pin to see its rank over every (position, layer); the bridge and the answers are pinned. Rows at ablated layers show the residual after the ablation.
- **Translations**: click a Chinese token (in the By Layer / By Pos lists, a pinned chip, the prompt strip or a grid cell) for its translation: a box at the bottom right shows the pinyin and senses of each word (CC-CEDICT). Clicking still pins the token as before. Other scripts show "no dictionary entry"; English tokens close the box; × closes it.

## 9. Experiments 1-3, start to finish
All three fine-tune qwen3-1.7b with the settings in `configs/run.yaml` (LoRA r 16, 500 steps, batch size 2, seed 0) on the `train` split of `results/splits_expanded.json` and evaluate on its test splits. Every experiment is a single seed. The numbers to compare against are in `results/unseen_bridges.md`.

### Shared steps
```powershell
# setup: section 1. The split file behind the reported numbers is committed: results/splits_expanded.json (334 train / 59 test_seen / 154 test_unseen)
# regenerate it (seed 0, --unseen_frac 0.3; overwrites the committed file)
python -m evaluation.make_splits --out results/splits_expanded.json
# baseline: base M on test_unseen under the eight non-clamp conditions (tag M)
python -m evaluation.run_eval --split_file results/splits_expanded.json --split test_unseen --conditions none,bridge,wrong_bridge,random_tok,random_dir,topk_light,topk_medium,topk_heavy --tag M --out_dir results/baseline
# the same with all ten conditions, clamp ones included (needs exp 2's readout statistics; tag M-all, the baseline table in results/unseen_bridges.md)
python -m evaluation.run_eval --split_file results/splits_expanded.json --split test_unseen --all_items --tag M-all --out_dir results/baseline
```
`make_splits` keeps only the items base M answers correctly, so on other hardware (GPU, drivers) a regenerated file can differ from the committed one; numbers from it are then not comparable item for item. Use the committed file to compare with `results/unseen_bridges.md`.

### Experiment 1: zero ablation
```powershell
# Mexp: LoRA on the train split under the zero bridge ablation, band 11-26
python -m finetune.run_train --condition bridge --split_file results/splits_expanded.json --out runs/mexp
# all ten conditions on all 154 test_unseen items (tag mexp-all, the Exp 1 table in results/unseen_bridges.md; needs exp 2's readout statistics, section 3b)
python -m evaluation.run_eval --adapter runs/mexp --split_file results/splits_expanded.json --split test_unseen --all_items --tag mexp-all --out_dir "results/exp 1"
# superseded: scored only on the items Mexp answers clean (no --all_items), eight non-clamp conditions (tag mexp)
python -m evaluation.run_eval --adapter runs/mexp --split_file results/splits_expanded.json --split test_seen --conditions none,bridge,wrong_bridge,random_tok,random_dir,topk_light,topk_medium,topk_heavy --tag mexp --out_dir "results/exp 1"
python -m evaluation.run_eval --adapter runs/mexp --split_file results/splits_expanded.json --split test_unseen --conditions none,bridge,wrong_bridge,random_tok,random_dir,topk_light,topk_medium,topk_heavy --tag mexp --out_dir "results/exp 1"
# diagnostic on all items: clean vs bridge vs wrong_bridge (tag mexp-diag)
python -m evaluation.run_eval --adapter runs/mexp --split_file results/splits_expanded.json --split test_seen --conditions none,bridge,wrong_bridge --all_items --tag mexp-diag --out_dir "results/exp 1"
python -m evaluation.run_eval --adapter runs/mexp --split_file results/splits_expanded.json --split test_unseen --conditions none,bridge,wrong_bridge --all_items --tag mexp-diag --out_dir "results/exp 1"
```
The `mexp-all` run (2026-12-11) scores every item, like Exp 2, Mctrl and Exp 3, so its numbers compare item for item with theirs; it took 52 min on the laptop GPU. The superseded `mexp` runs pass the eight conditions explicitly because the clamp ones need readout statistics (experiment 2's first step), which did not exist when experiment 1 ran; without `--all_items` they kept 32 of 59 `test_seen` and 125 of 154 `test_unseen` items. The original adapter folder was `runs/mexp-11-15`, the name the result JSONs record as `adapter`; the folder name does not affect results.

### Experiment 2: clamp, layers 11-26
```powershell
# readout statistics for band 11-26 over the whole dataset (1026 texts) -> stats/qwen3-1.7b.pt
python -m evaluation.run_readout_stats
# Mclamp: LoRA under bridge_clamp (clamp_z 0.5)
python -m finetune.run_train --condition bridge_clamp --split_file results/splits_expanded.json --out runs/mclamp
# base M under the clamp at clamp_z 0.5 (tag M_z05)
python -m evaluation.run_eval --split_file results/splits_expanded.json --split test_unseen --conditions bridge_clamp,wrong_bridge_clamp --all_items --tag M_z05 --out_dir "results/exp 2"
# base M at clamp_z 2.0 (tag M_clamp; needs configs/run_z2.yaml, see below)
python -m evaluation.run_eval --config configs/run_z2.yaml --split_file results/splits_expanded.json --split test_unseen --conditions none,bridge,bridge_clamp,wrong_bridge_clamp --all_items --tag M_clamp --out_dir "results/exp 2"
# the adapter: four diagnostic conditions, then all ten (tags mclamp-diag, mclamp-all)
python -m evaluation.run_eval --adapter runs/mclamp --split_file results/splits_expanded.json --split test_unseen --conditions none,bridge_clamp,bridge,wrong_bridge_clamp --all_items --tag mclamp-diag --out_dir "results/exp 2"
python -m evaluation.run_eval --adapter runs/mclamp --split_file results/splits_expanded.json --split test_unseen --all_items --tag mclamp-all --out_dir "results/exp 2"
```
We ran clamp_z for 0.5, 1.0, 1.5, 2.  clamp_z=0.5 was the best. All evals use the 154 `test_unseen` items; `--all_items` changes nothing for base M (the split holds only items M answers) and keeps items the adapter gets wrong clean.

### Control for experiment 2: Mctrl (no ablation)
Same training as exp 2 (train split of `results/splits_expanded.json`, `configs/run.yaml`, 500 steps, seed 0) with no ablation, so exp 2's gain under the clamp can be separated from plain task fine-tuning. Its refit lens is section 7.
```powershell
python -m finetune.run_train --condition none --split_file results/splits_expanded.json --out runs/mctrl
# all ten conditions on all test_unseen items, as exp 2's mclamp-all (tag mctrl-all)
python -m evaluation.run_eval --adapter runs/mctrl --split_file results/splits_expanded.json --split test_unseen --all_items --tag mctrl-all --out_dir results/mctrl
```

### Experiment 3: clamp from layer 8
Exp 2 with the band widened from layers 11-26 (the default fractions) to layers 8-26. Everything else is unchanged: `configs/exp3.yaml` is `configs/run.yaml` (same model, LoRA, 500 steps, seed) plus `jspace: {band_layers: [8, 26], readout_stats_dir: ../stats/exp3}`. Pass `--config configs/exp3.yaml` to every command so training, statistics, evals and the viewer all use the same band.
```powershell
# readout statistics over the whole dataset for layers 8-26 (exp 2's stats/qwen3-1.7b.pt: whole dataset, 1026 texts) -> stats/exp3/qwen3-1.7b.pt
python -m evaluation.run_readout_stats --config configs/exp3.yaml
# Mclamp with the wider band (bridge_clamp, clamp_z 0.5, train split of splits_expanded, as runs/mclamp)
python -m finetune.run_train --config configs/exp3.yaml --condition bridge_clamp --split_file results/splits_expanded.json --out runs/mclamp-L8-26
# base M under the wider band (exp 2: tags M_clamp at clamp_z 2.0 and M_z05 at 0.5)
python -m evaluation.run_eval --config configs/exp3.yaml --split_file results/splits_expanded.json --split test_unseen --conditions none,bridge,bridge_clamp,wrong_bridge_clamp --all_items --tag M_L8-26 --out_dir "results/exp 3"
# the adapter: four diagnostic conditions, then all ten (exp 2: tags mclamp-diag, mclamp-all)
python -m evaluation.run_eval --config configs/exp3.yaml --adapter runs/mclamp-L8-26 --split_file results/splits_expanded.json --split test_unseen --conditions none,bridge_clamp,bridge,wrong_bridge_clamp --all_items --tag mclamp-L8-26-diag --out_dir "results/exp 3"
python -m evaluation.run_eval --config configs/exp3.yaml --adapter runs/mclamp-L8-26 --split_file results/splits_expanded.json --split test_unseen --all_items --tag mclamp-L8-26-all --out_dir "results/exp 3"
# viewer on the same band (clamp conditions use stats/exp3/)
python -m viz.run_app --config configs/exp3.yaml
```
All evals use all three prompt types (the default `--fields`) on the 154 `test_unseen` items, as in exp 2. `--all_items` keeps items the adapter gets wrong clean (exp 2's adapter runs used it; for base M it changes nothing, since the splits hold only items M answers). The diag run's four conditions are a subset of the all run, kept to mirror exp 2. `train_info.json` and every eval JSON record the band (`"band": [8, ..., 26]`); check it before comparing with `results/exp 2/` (`[11, ..., 26]`). To repeat exp 2's clamp_z sweep on this band, copy `configs/exp3.yaml` and add `clamp_z: 2.0` under `jspace:` (statistics do not depend on `clamp_z`, so the same `readout_stats_dir` works).

## 9b. Test-only generalization sets (3-hop, out-of-domain, paraphrase)
Three sets no adapter is trained on, each differing from the `train` split along one axis (details: `evaluation/README.md`, `data/`). The builder refuses any hop whose relation is trained on in the `train` split but whose bridge is a train bridge (`check_unseen_bridges`).
| dataset | items | what is new |
|---|---|---|
| `jbypass_three_hop` | 36 | depth: count -> month (element / planet / animal / instrument / sport -> number -> month) and unseen country -> capital -> river. Not evaluated on qwen3-1.7b: base M cannot compose it (`results/generalization.md`); kept for a larger model |
| `jbypass_ood_two_hop` | 99 | domain: bridges outside the training categories: landmark -> city -> river, product -> company -> HQ city, star player -> team -> home city, league -> sport -> players. v2 (2026-12-10); how it was built and the retired v1 (117 items, results in `results/generalization/old_ood_v1/`): `results/ood_set_rebuild.md` |
| `jbypass_paraphrase` | 154 | wording: every `test_unseen` item of `results/splits_expanded.json`, two-hop prompt reworded |
```powershell
# rebuild the three JSON files (already in the repo; reads results/splits_expanded.json for the train prompts / bridges)
python -m evaluation.data.build_generalization_dataset
# base M, then an adapter (here exp 2's Mclamp), on each set, all conditions, base lens;
# no --split_file (the whole set is test data); --all_items on both so every item is kept
python -m evaluation.run_eval --dataset jbypass_three_hop --all_items --tag M --out_dir results/generalization
python -m evaluation.run_eval --dataset jbypass_ood_two_hop --all_items --tag M --out_dir results/generalization
python -m evaluation.run_eval --dataset jbypass_paraphrase --all_items --tag M --out_dir results/generalization
python -m evaluation.run_eval --dataset jbypass_three_hop --adapter runs/mclamp --all_items --tag mclamp --out_dir results/generalization
python -m evaluation.run_eval --dataset jbypass_ood_two_hop --adapter runs/mclamp --all_items --tag mclamp --out_dir results/generalization
python -m evaluation.run_eval --dataset jbypass_paraphrase --adapter runs/mclamp --all_items --tag mclamp --out_dir results/generalization
# the no-ablation control Mctrl on the same sets (tag mctrl)
python -m evaluation.run_eval --dataset jbypass_three_hop --adapter runs/mctrl --all_items --tag mctrl --out_dir results/generalization
python -m evaluation.run_eval --dataset jbypass_ood_two_hop --adapter runs/mctrl --all_items --tag mctrl --out_dir results/generalization
python -m evaluation.run_eval --dataset jbypass_paraphrase --adapter runs/mctrl --all_items --tag mctrl --out_dir results/generalization
# tables on the items base M answers clean on every prompt type (the item set of results/generalization.md)
python -m evaluation.show_solved_table results/generalization/eval_M_jbypass_paraphrase_all.json "results/generalization/eval_*_jbypass_paraphrase_all.json"
# the out-of-domain set, also split by relation (one table per item category: city, company, sport, team)
python -m evaluation.show_solved_table results/generalization/eval_M_jbypass_ood_two_hop_all.json "results/generalization/eval_*_jbypass_ood_two_hop_all.json" --by_category
```
Both models run with `--all_items` and are compared afterwards on one item set, the items base M solves, with `evaluation.show_solved_table`. Without `--all_items`, `run_eval` filters each model by its own clean answers, so M and the adapter would be scored on different items.
The clamp conditions need section 3b's statistics (pass `--conditions` without `bridge_clamp` / `wrong_bridge_clamp` to skip them). Use the adapter's own `--config` (e.g. `configs/exp3.yaml` for `runs/mclamp-L8-26`). Paraphrase items keep the original `bridge`, `answers`, `swap_to` and hop prompts, and their names are the original name + `-para`, so results pair item for item with the exp 1-3 `test_unseen` runs. On three-hop items `run_eval` also scores `hop3_prompt` and the bridge2 / both-bridge conditions (section 4's table and `evaluation/README.md`).

## 9c. Vetting relations for the out-of-domain set
How the v2 out-of-domain relations were chosen (`results/ood_set_rebuild.md` §2). Each round's hand-checked rows (`evaluation/vetting/tables/`) are scored on base M in five prompt variants (two-hop, hop 1, hop 2, and the no-r1 / no-e1 shortcut probes); the two-hop prompt also under `bridge`, `bridge_clamp` and `wrong_bridge`. No dataset file is written; the builder (section 9b) holds the rows that were kept.
```powershell
# one run per round (round1, round2, round3, round3b, round4) -> results/vetting/vet_M_<round>.json
python -m evaluation.vetting.run_vet --round round4
# per-relation table (round 4 leaves out its REVIEW_DROPS; --keep_dropped shows them); -v lists every row's outputs
python -m evaluation.vetting.show_vet results/vetting/vet_M_round4.json -v
# quick try: two rows of one relation
python -m evaluation.vetting.run_vet --round round2 --only team_city --limit 2 --tag try
# re-vet on another model: its --config / --adapter, and its own --tag
```
The clamp condition needs section 3b's statistics for the model.

## 10. Analysis: how far the refit lens moved, per layer
```powershell
python -m analysis.run_lens_cosine                      # GPU: about 30 s of compute plus model load (~1.5 min in all)
python -m analysis.run_lens_cosine --device cpu         # no GPU (slower)
python -m analysis.run_replot                           # redraw the PNGs from summary.json + comparison.pt (no model, seconds)
```
`analysis.run_lens_cosine` compares J-lenses layer by layer: for each of the 151,669 vocabulary tokens and each layer, the cosine similarity between the token's J-lens vector `W_U[t] J_l` under two lenses, and the length ratio of the two vectors. The comparisons come from `configs/analysis.yaml`: `exp2_vs_base` (base-M refit vs the exp 2 refit, `lenses/qwen3-1.7b.pt` vs `lenses/mclamp.pt`), `mctrl_vs_base` (base-M refit vs the Mctrl refit `lenses/mctrl.pt`: how far plain fine-tuning turns the lens), `exp2_vs_mctrl` (Mctrl refit vs exp 2 refit: what the clamp changed beyond plain fine-tuning) and `refit_noise` (the prefit lens vs the base-M refit: two fits of the same model, the noise floor). It loads base M (no adapter: LoRA leaves `W_U` alone, so only `J_l` differs) and all four lenses; every lens file must have a provenance sidecar naming its model (section 7), else it stops before loading the model. Three word groups are tracked: `train_bridge` (bridges of the `train` split of `results/splits_expanded.json`, the words exp 2 clamped), `other_bridge` (all other dataset bridges) and `common_word` (`analysis/data/common_words.txt`, minus any word the dataset uses as bridge, swap word or answer). Details: `analysis/README.md`. An env created before matplotlib was added needs `pip install matplotlib==3.11.2` and `pip install -e .` (a fresh `conda env create -f environment.yml` already has it).
| flag | default | what it does |
|---|---|---|
| `--analysis_config <path>` | `configs/analysis.yaml` | Lenses, comparisons, word groups, chunk size and output folder (`configs/README.md`). |
| `--config <path>` | `configs/run.yaml` | Only its `jspace:` band is used: the layers shaded in `layer_summary.png` (11-26 with run.yaml). |
| `--model`, `--device` | as everywhere | The profile whose model, tokenizer and prefit lens are used; where the vectors are computed. |

Output in `results/analysis/lens_cosine/`: per comparison `layer_NN.csv` (every token, sorted by increasing cosine), `extremes.txt` (25 lowest / highest per layer), `comparison.pt`, `tracked.csv` (only the tracked words' tokens); at the top `summary.json` (lens provenance, per-layer quantiles, per-group median cosine and mean percentile rank), `rank_curves.png` (cosine against word rank, one line per layer; one panel per `panels` entry, two per row), `layer_summary.png` (median cosine per layer for `exp2_vs_base`, whole vocabulary and each group, plus the whole-vocabulary median of `mctrl_vs_base` and `exp2_vs_mctrl` as extra lines and the noise floor in gray) `group_ranks.png` (each group's mean percentile rank per layer, one panel per `panels` entry), and the print versions for the paper, set by `paper_figures`: `group_ranks_exp2_vs_mctrl.png` / `group_cosines_exp2_vs_mctrl.png` (the exp 2 vs plain fine-tune panel alone, large black text, legend inside) and `group_cosines.png` (each group's absolute median cosine per layer over the whole-vocabulary median and 5th-95th percentile wash, all four comparisons on one shared y axis, large black text, legend below). `analysis.run_replot` (flag `--analysis_config` only) redraws all PNGs from the saved `summary.json` and per-comparison `comparison.pt` without loading the model, e.g. after a plotting change.

## 11. Selective entity analysis and ablation
Which J-lens tokens are *selective* for a bridge (more active on its prompts than on other bridges' prompts), on M, Mctrl and exp 2, clean and with the bridge zero-ablated; then an eval that zero-ablates the bridge, the direction all word tokens' lens vectors share, and the top N selective tokens. Both were run in full on 2026-12-11 (write-up: `results/selective_entity.md`); the times below are from that run on the RTX 2000 Ada laptop GPU.
```powershell
python -m analysis.run_selectivity                      # all three models; about 23 min
python -m analysis.run_selectivity --only exp2          # one model
python -m analysis.run_selectivity --limit 120          # quick try on the first 120 items
python -m analysis.run_selectivity_compare              # no model: which tokens each pair of runs gained / lost
python -m analysis.run_selectivity --selectivity_config configs/selectivity_final_list.yaml   # exp 2 only: eval lists from the final token
python -m analysis.run_selectivity --selectivity_config configs/selectivity_final_list_M.yaml       # base M's own final-token lists
python -m analysis.run_selectivity --selectivity_config configs/selectivity_final_list_mctrl.yaml   # Mctrl's own final-token lists

# the eval: exp 2 under bridge + shared direction + top N selective tokens (about 15 min per list)
python -m evaluation.run_selective_eval --adapter runs/mclamp --split_file results/splits_expanded.json --split test_unseen `
  --sets results/analysis/selectivity/exp2/bridge/span_max/selective_sets.json --tag mclamp-selective --out_dir "results/selective"
python -m evaluation.run_selective_eval --adapter runs/mclamp --split_file results/splits_expanded.json --split test_unseen `
  --sets results/analysis/selectivity_final_list/exp2/bridge/final_token/selective_sets.json --tag mclamp-selective-final --out_dir "results/selective"
# the same eval on base M and Mctrl with their own final-token lists (run 2026-12-15; all four steps chained in results/selective/run_M_mctrl_final.sh)
python -m evaluation.run_selective_eval --split_file results/splits_expanded.json --split test_unseen `
  --sets results/analysis/selectivity_final_list/M/bridge/final_token/selective_sets.json --tag M-selective-final --out_dir "results/selective"
python -m evaluation.run_selective_eval --adapter runs/mctrl --split_file results/splits_expanded.json --split test_unseen `
  --sets results/analysis/selectivity_final_list/mctrl/bridge/final_token/selective_sets.json --tag mctrl-selective-final --out_dir "results/selective"
python -m evaluation.show_table "results/selective/eval_*.json"
```
`analysis.run_selectivity` needs section 3b's statistics for base M (`stats/qwen3-1.7b.pt`: the z ruler for all three models) and the adapters `runs/mctrl` and `runs/mclamp`. For each model, condition (`none`, `bridge`) and position reduction (`final_token`, `span_max`) it scores every bridge on every vocabulary token, runs the chance check (subjects reassigned to bridges, 100 times) and writes one folder; the run named by `eval_set` in `configs/selectivity.yaml` (exp 2, `bridge`, `span_max`) also writes the per-item lists the eval reads. Animals, planets, elements and people are not scored (too few comparison prompts), and items of single-subject bridges get no list, so the eval drops them and says how many. Definitions and file formats: `analysis/README.md`.

| flag | default | what it does |
|---|---|---|
| `--selectivity_config <path>` | `configs/selectivity.yaml` | Models, conditions, positions, the chance check, the comparisons and the output folder (`configs/README.md`). Both analysis commands take it. |
| `--only <names>` | all models | Comma-separated model names from the config (`M`, `mctrl`, `exp2`). |
| `--limit <N>` | whole dataset | First N items only. With too few items no cell reaches `min_other_prompts` and nothing is scored. |
| `--config`, `--model`, `--device` | as everywhere | The profile and the band (`jspace:` section). |

`evaluation.run_selective_eval` takes the model flags plus:

| flag | default | what it does |
|---|---|---|
| `--sets <path>` | required | The `selective_sets.json` to ablate from. Pair it by hand with `--adapter`: the list should come from the model being evaluated. |
| `--sizes <list>` | `5,10,25,50,100` | Numbers of selective tokens ablated on top of the bridge and the shared direction; one `sel_<N>` / `rand_sel_<N>` pair each (`rand_sel_<N>`: the bridge, the shared direction and N random word tokens). `bridge_shared` (N = 0) always runs. The shared direction (mean J-lens vector of `EvalConfig.selective_shared_tokens` = 2000 random word tokens, seed `EvalConfig.seed`) has no flag. |
| `--fields <list>` | `prompt,hop2_prompt` | Prompt types scored. `hop2_prompt` under `sel_<N>` shows whether the ablation breaks answering itself. |
| `--dataset`, `--split_file`, `--split`, `--tag`, `--out_dir`, `--limit` | as `run_eval` | Every readable item with a list is scored (there is no solved-items filter). |

What to read in the table: `prompt` accuracy under `sel_<N>` against `rand_sel_<N>` at the same N, both measured from `bridge_shared` (the bridge plus the shared direction), not from `bridge`. Removing any word token with the bridge completes much of the bridge ablation through the direction all word tokens share, so the drop from `bridge` is not the effect of the selective tokens; every sweep condition removes that direction. `hop2_prompt` is already low under `bridge` alone on `test_unseen` (both in `evaluation/README.md`, Conditions).

## 12. Blog page (standalone HTML write-up)
```powershell
python -m blog.run_fetch_katex          # once, needs internet: KaTeX into blog/vendor/katex/ (tracked in git)
python -m blog.run_export_viewer        # GPU, a few minutes (four model loads): the lite viewer's runs into blog/data/viewer.json (tracked)
python -m blog.run_build                # no model, no network: blog/dist/index.html (gitignored), prints its size
```
The page is one self-contained file (about 1.7 MB): prose, tables, figures, KaTeX with its fonts, the scripts and the viewer data are all inlined, so it opens with no network. The settings, including which models, questions and conditions the viewer shows, are in `configs/blog.yaml` (`configs/README.md`). `run_fetch_katex` and `run_export_viewer` only need rerunning when the KaTeX version or the viewer's settings change; `run_build` reruns after any edit to `blog/content/` or `blog/static/` (a missing `viewer.json` stops the build with the export command).

`blog.run_export_viewer` loads each model in `viewer.models` in turn (one in memory), runs each example under each condition exactly as the viewer does (greedy decoding, scoring, readout through the base lens; `EvalConfig` defaults, `generation.max_new_tokens` of `--config`), keeps the top tokens of every (position, layer) cell and the full-vocabulary ranks of the pinned tokens only (the bridge's English and single-token Chinese spellings and the answers), and adds the CC-CEDICT entries of the foreign tokens shown (`dictionary_file` of `--viz_config`; section 1). It prints one line per run: model, question, condition, `correct` / `incorrect`, the replay-mismatch count (0 = the readout reproduces the generated tokens) and the response.
| flag | default | what it does |
|---|---|---|
| `--config`, `--model`, `--device` | as everywhere | The profile, response length and band (`jspace:` section). |
| `--blog_config <path>` | `configs/blog.yaml` | Page settings and the viewer's models, examples, conditions and `top_n`. `run_build` and `run_fetch_katex` take it too. |
| `--viz_config <path>` | `configs/viz.yaml` | Only `dictionary_file` is read (`null` = no translations in the page). |

## 13. RL under the bridge ablation (GRPO) and pass@k
Does an RL fine-tune find a bypass around the bridge ablation, and is it the kind exp 2's SFT found? Three GRPO arms, each a fresh LoRA on the `train` split: RL-clamp (`bridge_clamp`, exp 2's analogue), RL-none (`none`, the control) and RL-zero (`bridge`, exp 1's analogue). pass@k on base M comes first: it decides the group size G. Design, agreed decisions and what differs from exp 2: `rl/README.md`.
```powershell
python -m rl.run_pass_at_k --tag M --limit 5              # timing run: first 5 items per split
python -m rl.run_pass_at_k --tag M                        # base M: train + test_unseen x none, bridge_clamp, bridge; n = 64
python -m rl.run_plots --tag M                            # no model: pass_at_k.png, item_accuracy.png, mixed_groups.png
python -m rl.run_grpo --condition bridge_clamp --split_file results/splits_expanded.json --out runs/grpo-clamp   # RL-clamp (needs section 3b)
python -m rl.run_grpo --condition none         --split_file results/splits_expanded.json --out runs/grpo-none    # RL-none
python -m rl.run_grpo --condition bridge       --split_file results/splits_expanded.json --out runs/grpo-zero    # RL-zero
python -m rl.run_pass_at_k --tag grpo-clamp --adapter runs/grpo-clamp                                            # pass@k after RL
python -m rl.run_compare_plots                                                                                   # no model: M and the three arms on test_unseen, one panel per ablation
```
In `configs/grpo.yaml`, G = 16 comes from base M's pass@k and the learning rate 5e-5 from a 30-step test (both in `rl/README.md`); the 200 steps were a first guess, and reward levelled off by about step 100. On the laptop RTX 2000 Ada, pass@k at n = 64 takes about 1.3 s per item and condition (peak 4.1 GiB) and a GRPO step of 32 items x 16 rollouts about 24 s (peak 5.8 GiB). The trained adapters load in every eval script with `--adapter`, as in section 6.

`rl.run_grpo` takes the shared flags plus:
| flag | default | what it does |
|---|---|---|
| `--condition <name>` | required | The arm: `bridge_clamp` (RL-clamp; needs section 3b), `none` (RL-none) or `bridge` (RL-zero). Rollouts are sampled and scored under it. |
| `--split_file <path>` | required | Split file from `make_splits`. Training always uses its `train` split. |
| `--out <dir>` | required | Folder for the final adapter and `train_info.json`; a checkpoint goes to `<out>/step_NNNN/` every `save_every` steps. |
| `--grpo_config <path>` | `configs/grpo.yaml` | GRPO settings (`grpo:`) and the sampling temperature. |
| `--lens_path <file.pt>` | the profile's prefit lens | The lens whose vectors are ablated. |
| `--stats_path <file.pt>` | `<readout_stats_dir>/<model>.pt` if it exists | Reference readout statistics for `bridge_clamp`. |

It prints each step's mean reward, share of mixed groups, gradient norm and time, and the peak GPU memory at the end.

`rl.run_pass_at_k` takes the shared flags plus:
| flag | default | what it does |
|---|---|---|
| `--tag <name>` | required | Names the evaluated model; output folder `<out_dir>/<tag>/`. |
| `--adapter <dir>` | none (base model M) | A LoRA adapter, e.g. a GRPO arm. |
| `--grpo_config <path>` | `configs/grpo.yaml` | The `pass_at_k:` section (split file, splits, conditions, n, k values, group sizes, seed, `out_dir`) and the temperature. |
| `--lens_path`, `--stats_path` | as the eval commands | Lens and readout statistics. |
| `--limit <N>` | all items | First N items of each split. Records are seeded per item, so a limited run matches the full one on those items. |

It prints a progress line every 25 items and the summary table (greedy accuracy, mean sample accuracy, pass@k per k, mixed-group share per G, share of items 0/n and n/n right). `rl.run_plots` takes `--tag` and `--grpo_config` only.

`rl.run_compare_plots` needs no model. It reads each tag's `pass_at_k.json` and compares the models on one split:
| flag | default | what it does |
|---|---|---|
| `--tags <a,b,...>` | `M,grpo-none,grpo-clamp,grpo-zero` | Comma-separated `--tag` values of `rl.run_pass_at_k`. Each needs a label and style in `rl/plots.py` (`MODEL_LABELS`); an unknown tag raises. |
| `--split <name>` | `test_unseen` | The split to compare on. Every model must have it and the same conditions, or it raises. |
| `--grpo_config <path>` | `configs/grpo.yaml` | For `pass_at_k.out_dir`. |

It prints one markdown table per condition: one row per model, with greedy accuracy, pass@k per k and the share of questions with 0 of n right.

## Outputs
| command | writes |
|---|---|
| `make_splits` | `--out` (default `results/splits.json`; every command here passes `results/splits_expanded.json`) |
| `run_readout_stats` | `<readout_stats_dir>/<model>.pt`, default `stats/<model>.pt` (or `--out`) |
| `run_eval` | `<out_dir>/eval_<tag>_<dataset>_<split or all>.json` (`--out_dir`, default `results`) |
| `run_mechanism` | `<out_dir>/mechanism_<tag>_<dataset>_<split or all>.json` |
| `run_perplexity` | `<out_dir>/perplexity_<tag>.json` |
| `run_lens_checks` | `<out_dir>/lens_checks_<tag>.json` |
| `vetting.run_vet` | `<out_dir>/vet_<tag>_<round>.json` (`--out_dir`, default `results/vetting`) |
| `run_train` | `<out>/` (adapter + `train_info.json`) |
| `rl.run_grpo` | `<out>/` (final adapter + `train_info.json`: provenance, GRPO settings, temperature, token budget, per-step stats) and `<out>/step_NNNN/` checkpoints (same files, stats so far) |
| `rl.run_pass_at_k` | `<out_dir>/<tag>/pass_at_k.json` (`out_dir` in `configs/grpo.yaml`, default `results/grpo/pass_at_k`): provenance, settings, `summary`, `records` (one per item, split and condition); rewritten after each split x condition |
| `rl.run_plots` | `pass_at_k.png`, `item_accuracy.png`, `mixed_groups.png` beside that `pass_at_k.json` |
| `rl.run_compare_plots` | `<out_dir>/pass_at_k_by_model_<split>.png` (one panel per condition, one line per model) |
| `fit_lens` | `<out>` (lens `.pt`), `<out>.ckpt` (checkpoint, resumed by a rerun with the same `--out`) and `<out>.json` (provenance sidecar: model, adapter fingerprint, recipe) |
| `run_stamp_lens` | `<lens>.json` (an `"asserted"` provenance sidecar for an existing lens) |
| `viz.run_app` | nothing (serves a local web page) |
| `blog.run_fetch_katex` | `blog/vendor/katex/` (`katex_dir` in `configs/blog.yaml`): `katex.min.js`, `katex.min.css`, `contrib/auto-render.min.js`, `LICENSE`, `fonts/*.woff2` |
| `blog.run_export_viewer` | `blog/data/viewer.json` (`viewer.data_file`): the viewer's runs, vocabulary and dictionary glosses |
| `blog.run_build` | `blog/dist/index.html` (`out_file`), the self-contained page |
| `analysis.run_lens_cosine` | `results/analysis/lens_cosine/` (`out_dir` in `configs/analysis.yaml`): per comparison `layer_NN.csv`, `extremes.txt`, `comparison.pt`, `tracked.csv`; `summary.json`, `rank_curves.png`, `layer_summary.png`, `group_ranks.png`, `<kind>_<name>.png` (print figures), `group_cosines.png` |
| `analysis.run_replot` | the PNGs above, redrawn in the same folder |
| `analysis.run_selectivity` | `results/analysis/selectivity/<model>/<condition>/<position>/` (`out_dir` in `configs/selectivity.yaml`): `scores.pt`, `tokens.csv`, `summary.json`; the `eval_set` run also `selective_sets.json` |
| `analysis.run_selectivity_compare` | `results/analysis/selectivity/compare/<name>.csv` per comparison and `compare/summary.json` |
| `run_selective_eval` | `<out_dir>/eval_<tag>_<dataset>_<split or all>.json` (`run_eval`'s keys plus `sizes`, `fields`, `sets_path`, `sets_meta`, `dropped_items`) |
