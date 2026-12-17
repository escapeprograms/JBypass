# configs

- `run.yaml` — the run: which model profile (`model`), where profiles live (`profiles_dir`, relative to this folder), and generation, LoRA and training settings (`finetune.run_train` reads `lora` and `train`; `rl.run_grpo` reads `lora` but not `train`, its training settings are in `grpo.yaml`). Memory-bound values (batch size) live here. Pass another file with `--config` to any command.
- `models/<name>.yaml` — one model profile per file; the only place model-specific values live (HF id, dtype, device, block and final-norm paths, chat-template kwargs, LoRA target modules, and `prefit_lens`: the Hub `repo`, `file` and `revision` of the model's prefit J-lens, or `null`). The file name must equal its `name`. `--device` on a command overrides `device`.
  - `qwen3-1.7b.yaml` — default model; prefit lens from `neuronpedia/jacobian-lens`.
  - `qwen3-0.6b.yaml` — second profile, proves switching is config-only. No prefit lens exists (`prefit_lens: null`): J-space commands need `--lens_path` to a lens from `jspace.fit_lens`.

- `viz.yaml` — the J-space viewer (`viz/`); paths relative to this folder.
  - `runs_dir` — folder whose subfolders holding a saved adapter become model choices.
  - `lenses_dir` — folder of refit lenses (`../lenses`): `<adapter folder name>.pt` for an adapter, `<profile>.pt` for a base model; read at startup, a model's file (if present) is its second, readout-only lens.
  - `split_file` — `{split: [item names]}` JSON for the split dropdown, or `null` (only `all`); a missing file raises.
  - `dictionary_file` — the gzipped CC-CEDICT for the click-to-translate box (`../downloads/cedict_1_0_ts_utf-8_mdbg.txt.gz`, saved by hand from mdbg.net; see `viz/README.md`), or `null` (no translations). Configured but missing raises at startup.
  - `top_n` — top tokens kept per (position, layer) cell.
  - `max_tracked` — cap on frequently-top tokens given rank charts, besides the pinned bridge/answers; `null` = all (pages can reach ~10 MB).
  - `page_height` — heatmap iframe height in pixels.
  - `server_name`, `server_port` — where the app listens.

- `blog.yaml` — the standalone blog page (`blog/`, `python -m blog.run_build`, `blog.run_fetch_katex`, `blog.run_export_viewer`); paths relative to this folder. Pass another file with `--blog_config`. Missing or unknown keys raise, at every level. `figures_file` names `blog/content/figures.yaml`, the coloured boxes over figures.
  - `title` — page title (the `<title>` and the `<h1>`).
  - `content_file` — the prose, an HTML fragment with `<jb-...>` placeholder tags (`../blog/content/post.html`).
  - `tables_file` — every number on the page, the pinned-table states and the static tables (`../blog/content/tables.yaml`).
  - `assets_dir` — figures named by `<jb-figure src="...">` (`../blog/assets`).
  - `katex_dir`, `katex_version` — where the vendored KaTeX lives (`../blog/vendor/katex`) and the release `run_fetch_katex` downloads (`0.16.47`).
  - `out_file` — the built, self-contained page (`../blog/dist/index.html`, gitignored).
  - `viewer` — the lite J-space viewer, read by `python -m blog.run_export_viewer` (which runs) and `blog.run_build` (only `data_file`): `data_file` (`../blog/data/viewer.json`, tracked), `top_n` (top tokens kept per cell), `models` (`{key, label, adapter}`; `key` is the row key in `tables.yaml`, `label` the button text (inline math `\( \)` allowed, rendered by KaTeX; the same text as that row's label in `blog/content/tables.yaml`, which a test checks, as it checks the exported `viewer.json`), `adapter: null` = base model; one in memory at a time), `examples` (`{dataset, name, field}`: an `EvalConfig.datasets` key, an item name (a name not in the dataset raises) and its prompt field; with more than one, the viewer shows a question selector), `conditions` (`{key, label}`: eval condition names and their button text). Changing any of these needs a re-export.

- `analysis.yaml` — the analysis scripts (`analysis/`, `python -m analysis.run_lens_cosine`); paths relative to this folder. Pass another file with `--analysis_config`.
  - `lenses` — name -> `{prefit: true}` (the profile's Hub lens) or `{file: <lens .pt>, adapter: <adapter folder>}` (`adapter` omitted = base model). Every file lens must have a provenance sidecar naming that model (`jspace.require_lens_of`), else the run stops. Defaults: `prefit`, `base_refit` (`../lenses/qwen3-1.7b.pt`), `exp2` (`../lenses/mclamp.pt` on `../runs/mclamp`), `mctrl` (`../lenses/mctrl.pt` on `../runs/mctrl`: the plain fine-tune baseline, condition `none`, exp 2's data and settings).
  - `comparisons` — name -> `[lens a, lens b]`; the cosine of each token's J-lens vector under a and under b, and the ratio `|b| / |a|`. Defaults: `exp2_vs_base: [base_refit, exp2]`, `mctrl_vs_base: [base_refit, mctrl]` (how far plain fine-tuning turns the lens), `exp2_vs_mctrl: [mctrl, exp2]` (what the clamp changed beyond plain fine-tuning), `refit_noise: [prefit, base_refit]`.
  - `main`, `control` — the comparison drawn in full (vocabulary wash, word groups) in `layer_summary.png`, and the gray noise floor there; both must be in `panels`.
  - `panels` — comparisons drawn as panels, in order, two per row, in `rank_curves.png` and `group_ranks.png`; the panels other than `main` and `control` are also extra median lines in `layer_summary.png` (at most 2). Default: `[exp2_vs_base, mctrl_vs_base, exp2_vs_mctrl, refit_noise]`.
  - `paper_figures` (optional) — kind (`group_ranks` or `group_cosines`) -> name -> entry: a print-styled `<kind>_<name>.png`. Required: `panels` (each must be in `panels`), `title` (matplotlib mathtext allowed; single-quote it in YAML), `legend_loc` (matplotlib loc). Optional: `legend_anchor: [x, y]` (axes fractions `legend_loc` pins to), `legend_panel` (index into the entry's panels of the panel holding the legend, default 0; `null` = one legend below the figure, with `legend_loc: outside lower center`), `text_scale` (all text sizes times this, default 1; use more for a wide grid that prints smaller), `panel_titles` (comparison -> panel title, replacing `titles` in this figure), `band_label` (replaces `band_label` in this figure), `file` (output name in `out_dir`, default `<kind>_<name>.png`; no two entries may share one). Default: `exp2_vs_mctrl` of both kinds (the exp 2 vs plain fine-tune panel alone) and `group_cosines` `all` (all four panels, M-notation panel titles, text x1.4, legend below), written as `group_cosines.png`: the only version of that figure.
  - `titles` — comparison name -> plot title (every panel needs one).
  - `band_label` — words for the shaded band on every per-layer panel (`layers exp 2 clamped in training`), followed by "(first-last)"; the band itself comes from `--config`'s `jspace:` section, layers 11-26 with `run.yaml`.
  - `out_dir` — output folder (`../results/analysis/lens_cosine`).
  - `bridge_dataset` — dataset whose bridges are tracked (`jbypass`).
  - `split_file`, `train_split` — the split the adapters trained on (`../results/splits_expanded.json`, `train`, as recorded in `runs/mclamp/train_info.json` and `runs/mctrl/train_info.json`); its bridges are the `train_bridge` group.
  - `common_words_file` — everyday words, one per line (`../analysis/data/common_words.txt`).
  - `chunk_tokens` — tokens per matmul chunk (8192, about 67 MB of fp32 vectors per lens).
  - `n_extremes` — lowest / highest tokens per layer in `extremes.txt` (25).
  - `quantiles` — whole-vocabulary cosine quantiles per layer in `summary.json`; must include 0.05, 0.5 and 0.95 (drawn in `layer_summary.png`).

- `selectivity.yaml` — the selective entity analysis (`analysis/selectivity/`, `python -m analysis.run_selectivity` and `analysis.run_selectivity_compare`); paths relative to this folder. Pass another file with `--selectivity_config`. Unknown keys raise.
  - `models` — name -> `{adapter: <adapter folder> | null}` (`null` = base model); all are read through the profile's prefit lens. Defaults: `M`, `mctrl` (`../runs/mctrl`), `exp2` (`../runs/mclamp`).
  - `conditions` — eval conditions the prompts are run under (`none`, `bridge`); each must be in `analysis.selectivity.kinds.ABLATED_WORDS`, which says whose scores to mask.
  - `positions` — how a prompt's positions are reduced to one value per token: `final_token`, `span_max` (the max over the question after `Fact:`).
  - `stats_file` — readout statistics used as the z ruler for every model (`../stats/qwen3-1.7b.pt`, base M's; from `evaluation.run_readout_stats`).
  - `dataset` — `EvalConfig.datasets` key of the items (`jbypass`). `split_file`, `train_split` — the split the adapters trained on; its bridges are reported apart from the others.
  - `min_other_prompts` — a (bridge, cell) pair is scored only if its cell has this many prompts of other bridges (10).
  - `n_permutations` (100), `null_top_m` (100), `null_tokens_per_bridge` (1.0) — the chance check: subject shuffles, top scores kept per shuffled bridge (must be at least `round(n_permutations * null_tokens_per_bridge)`), and how many tokens a shuffled bridge may have above its threshold on average.
  - `n_top` — best tokens per bridge in `tokens.csv` (100). `max_list` — token ids per item in `selective_sets.json` (400; the eval takes its top N unprotected ones).
  - `chunk_tokens` (4096), `batch_size` (4) — vocabulary columns per scoring chunk, prompts per forward pass. `seed` — the intervention seed and the shuffle seed of every run.
  - `eval_set` — `{model, condition, position}` of the run that also writes `selective_sets.json` (exp 2, `bridge`, `span_max`).
  - `comparisons` — name -> `[run a, run b]`, a run written `model/condition/position`; `gained` = selective in b only. Defaults: `training_under_ablation` and `training_clean` (mctrl vs exp 2), `bypass_exp2` / `bypass_mctrl` / `bypass_M` (clean vs bridge-ablated).
  - `out_dir` — output folder (`../results/analysis/selectivity`).
- `selectivity_final_list.yaml` — the same analysis for exp 2 under `bridge` at `final_token` only, with `eval_set` on that run, so the eval lists come from the final token instead of `span_max`; writes to `../results/analysis/selectivity_final_list`. Pass it with `--selectivity_config`.
- `selectivity_final_list_M.yaml`, `selectivity_final_list_mctrl.yaml` — the same final-token run for base M and for Mctrl, each writing its own `selective_sets.json` (the model's own eval lists) to the same output folder (`M/`, `mctrl/`).

- `grpo.yaml` — GRPO under an ablation and the pass@k eval that sizes it (`rl/`, `python -m rl.run_grpo`, `rl.run_pass_at_k`, `rl.run_plots`); paths relative to this folder. Pass another file with `--grpo_config`. Missing or unknown keys raise, at every level (`rl.config.load_rl_config`). Model, LoRA, band and `clamp_z` still come from `run.yaml`; the token budget (5) from `EvalConfig.max_answer_tokens`.
  - `temperature` — sampling temperature of GRPO rollouts and pass@k samples (1.0); the GRPO loss scores log softmax(logits / temperature).
  - `grpo` — `learning_rate` (AdamW, 5e-5, from a 30-step test), `items_per_step` (B, 32), `group_size` (G, 16, from base M's pass@k), `steps` (200, a first guess; fixed count, no early stopping), `save_every` (checkpoint to `<out>/step_NNNN/`, 25: most learning happens in the first 30 steps), `seed` (item order and rollout sampling, 0).
  - `pass_at_k` — `split_file` (`../results/splits_expanded.json`), `splits` (`[train, test_unseen]`, one figure panel each), `conditions` (`[none, bridge_clamp, bridge]`; must be in `rl.config.RL_CONDITIONS`), `n_samples` (n = 64 per item and condition), `k_values` and `group_sizes` (each at most `n_samples`), `seed` (combined with item and condition, so results do not depend on order or `--limit`), `out_dir` (`../results/grpo/pass_at_k`; one `<tag>/` folder per model).

- `run.yaml` may hold an optional `jspace:` section: overrides of any `JSpaceConfig` field (`jspace/config.py`), applied by `jspace.jspace_config` for every command (training, readout stats, evals, viewer). Unknown keys raise. `band_layers: [first, last]` (inclusive layer indices) replaces the default band fractions (layers 11-26 on qwen3-1.7b); `readout_stats_dir` is relative to this folder (default without it: `stats/` under the working directory); `fit_checkpoint_every` (prompts between lens-fit checkpoint writes, default 10) takes an integer or `null` (write only at the end). `run.yaml` has no section, so the defaults (exp 2) apply.
- `exp3.yaml` — experiment 3: `run.yaml`'s values plus `jspace: {band_layers: [8, 26], readout_stats_dir: ../stats/exp3}` (clamp band from layer 8; its statistics go to `stats/exp3/<model>.pt`). Pass `--config configs/exp3.yaml` to every command of the experiment.

Eval and fine-tune settings are still dataclass defaults (`evaluation/config.py`, `finetune/config.py`); see debt 002. That includes the selective entity ablation's sweep (`EvalConfig.selective_sizes`, overridden per run by `run_selective_eval --sizes`).
