# jspace

Our J-space tools, built on Anthropic's official [jacobian-lens](https://github.com/anthropics/jacobian-lens) package (`jlens`).
We don't reimplement the lens. We load the prefit lens named in the model profile (Qwen3-1.7B: the one Neuronpedia fit with `jlens.fit`), and add only what the paper describes but the repo doesn't ship: J-lens vectors, ablation, and swap.

This module does not load models or register hooks. It takes a `model.loading.LanguageModel` (loaded by `model.loading.load_model`), and its interventions are plain `model.hooks.Intervention`s passed to `model.inference` functions or `model.hooks.apply_interventions`.
Used by `evaluation/` and `finetune/`.

## Install
`jlens` is pinned in `environment.yml` (`pip install "jlens @ git+https://github.com/anthropics/jacobian-lens@581d398613e5602a5af361e1c34d3a92ea82ba8e"`).

## How it maps to the paper
| paper | here |
|---|---|
| `J_l = E[dh_final / dh_l]` (fit over wikitext, 128 tokens) | the profile's `prefit_lens` (Qwen3-1.7B: `neuronpedia/jacobian-lens`, `qwen3-1.7b/.../Qwen3-1.7B_jacobian_lens.pt`) |
| "rows of `W_U J_l` are the J-lens vectors" | `vectors.lens_vectors` |
| lens readout `W_U norm(J_l h)` | official `lens.apply`, wrapped by `readout.lens_logits` / `readout.token_ranks`; `readout.residual_logits` reads residuals you already captured |
| ablation: "at each token position, across a band of layers, we identify the k=10 most strongly activated J-lens vectors and zero out the residual stream's projection onto each" (skipping tokens in the clean pass's top 10) | `interventions.TopKAblation` |
| light / medium / heavy ablation "differ in the range of layers" | `config.ablation_strengths`: first third, two thirds, or all of the band |
| swap: `c = pinv(V) h`, `h + V(swap(c) - c)` with `V = [v_s v_t]` | `interventions.LensSwap` |
| workspace band ~L38 to ~L92 of 100 | `config.band_start/band_end` (the paper gives no Qwen band; we reuse the fractions: layers 11-26 on Qwen3-1.7B), or explicit `config.band_layers` |
| our proposal: ablate the bridge's J-space component | `interventions.ProjectOut` over all one-token spellings of the bridge |
| (ours) lower the bridge readout only where it is abnormally high, instead of pinning it at 0 | `clamp.ReadoutClamp` with caps from `baseline.ReadoutStats` |

## Files
- `config.py`: J-space settings. Model identity and lens location live in the model profile.
  - `JSpaceConfig`: the defaults: band fractions (`band_start`/`band_end`) or explicit inclusive `band_layers` `(first, last)` (default `None` = fractions), top-k ablation settings, leading positions never edited, readout clamp settings (`clamp_z`: cap = mean + z * std, default 0.5; `readout_stats_dir`: folder of `<profile>.pt` statistics, default `stats/` relative to the working directory; `stats_batch_size`: texts per pass when collecting them, default 4), decomposition k, lens-fitting settings (`fit_n_prompts`, `fit_max_seq_len`, `fit_dim_batch`, and `fit_checkpoint_every`: prompts between writes of the resumable `<out>.ckpt`, default 10, `None` = only at the end; each write is ~450 MB for Qwen3-1.7B).
  - `jspace_config(run)`: the `JSpaceConfig` for a `RunConfig`: defaults with run.yaml's optional `jspace:` section (`run.jspace`) applied (`dataclasses.replace`). No file access. Unknown keys raise `ValueError` naming them; `readout_stats_dir` is resolved relative to the YAML's folder (`run.config_dir`); `band_layers` must be a list of two ints (`null` = fractions) and becomes a tuple. Helpers: `_check_keys`, `_convert` (via the `_CONVERTERS` table), `_config_relative_path`, `_layer_pair`.
- `loading.py` (all file and network access)
  - `JSpace(lm, lens_model, lens, band, cfg, readout_stats=None)`: the shared `LanguageModel`, a jlens view of it, the lens, the band layers, the config, and the reference readout statistics (`ReadoutStats`, needed by `ReadoutClamp`) or `None`.
  - `lens_view(lm)`: `jlens.from_hf` on `lm.base_model`, then restores every parameter's `requires_grad` and every module's train/eval mode (from_hf freezes and calls `.eval()`). Safe before or after `attach_lora`. The view shares `lm.blocks`, so our hooks fire inside `lens.apply` and `jlens.fit`. Never compiled.
  - `load_lens(lm, lens_path=None)`: the `.pt` at `lens_path`, else the profile's `prefit_lens` from the Hub; J matrices moved to `lm.device`. Raises if neither exists, or if the lens's `d_model`, layers or matrix shapes do not fit `lm`.
  - `load_jspace(lm, cfg=JSpaceConfig(), lens_path=None, stats_path=None)`: bundles the above into a `JSpace`. Band: `band_for(lm, cfg)`; `_check_lens_covers` raises `ValueError` if the lens has no J matrix for a band layer. Readout stats: an explicit `stats_path` is loaded (a missing file raises); with `None`, the default file is loaded if it exists, else `readout_stats` is `None`.
  - `band_for(lm, cfg)`: the band layers for `lm` under `cfg`: `layer_range(*cfg.band_layers, lm.n_layers)` if set, else `workspace_band` with the fractions. Public so `analysis/` can shade the band without loading a JSpace.
  - `default_stats_path(lm, cfg)`: `cfg.readout_stats_dir / "<profile name>.pt"`. Keyed by profile, so an adapter run uses its base model's statistics. Delegates to `profile_stats_path`.
  - `profile_stats_path(profile_name, cfg)`: the same path from a profile name alone (no model loaded; used by the viewer to check for stats at startup).
- `vectors.py`
  - `workspace_band(n_layers, start, end)`: layer indices between the depth fractions (inclusive; no bounds check, see its `TODO(debt)`).
  - `layer_range(first, last, n_layers)`: `first..last` inclusive; raises `ValueError` unless `0 <= first <= last < n_layers`.
  - `band_prefix(band, fraction)`: the first part of the band (for ablation strengths).
  - `token_variants(tokenizer, word)`: ids of every single-token spelling (space or no space, case); builds the variants and delegates to `single_token_ids`.
  - `single_token_ids(tokenizer, spellings)`: ids of the given spellings that tokenize to exactly one token, first-seen order, deduplicated; no case or space variants added (used for the Chinese bridge spellings).
  - `lens_vectors(lens, W_U, ids, layers)`: `{layer: [k, d]}` rows of `W_U J_l`.
  - `lens_activations(lens, W_U, h, layer)`: activation of every J-lens vector on `h`, `[..., vocab]`.
- `interventions.py`: J-space edits as `model.hooks.Intervention`s. Each edits every real token of a row except its first `cfg.ablation_skip_first`; left padding is never edited.
  - `LayerIntervention(js, layers)`: base class. `__call__(resid, ctx)` runs `edit` in fp32 on the residual from the first editable column onward, casts back to the residual's dtype, and keeps the original values at padding and leading positions. Subclasses implement `edit(h, layer)`.
  - `editable_positions(attention_mask, skip_first)`: `[batch, seq]` bool of positions that may be edited. `first_editable_column(keep)`: first column any row may edit.
  - `ProjectOut(js, {layer: [k, d]})`: removes the span of fixed vectors (joint orthogonal projection).
  - `TopKAblation(js, layers, k, exclude_mask)`: the paper's ablation; `exclude_mask` is `[batch, seq, vocab]`, aligned with the full sequence.
  - `LensSwap(js, source, target, alpha=1)`: the paper's swap formula.
- `baseline.py`: reference statistics of the lens readout (no file paths or dataset knowledge; texts come in as strings).
  - `ReadoutStats(layers, mean, std, count, model, n_texts)` (frozen): `mean`, `std` `[len(layers), vocab]` fp32 on CPU, `count` `[vocab]` positions per token, `model` the profile name. `caps(token_ids, layers, z)`: `{layer: [k]}` `mean + z * std`; raises `ValueError` for a layer without statistics or a token with count 0.
  - `collect_readout_stats(js, texts, exclude_ids, batch_size)`: clean forward passes in batches; at each band layer, accumulates (fp64) the lens logit of every token over editable positions (`editable_positions`, so the first token and padding never count), skipping `exclude_ids[i]` for text `i`. `std = sqrt(E[x^2] - mean^2)`. Helpers `_exclusion_mask`, `_accumulate`, `_finish`.
  - `save_readout_stats(stats, path)`: `torch.save` of the fields (creates the folder). `load_readout_stats(path, lm, band)`: raises `ValueError` if the file is for another profile, another vocab size, or lacks a band layer.
- `clamp.py`: why it exists: `ProjectOut` sets the bridge readout to exactly 0, a value never seen in clean runs, and a model fine-tuned under it learned to exploit that signal. The clamp only lowers readouts above `mean + z * std`; every other position stays bit-identical.
  - `set_readout(h, V, V_pinv, targets)`: minimum-norm edit `h + (targets - h V^T) pinv(V)^T` giving `h V^T = targets` (zero targets = `ProjectOut`).
  - `ReadoutClamp(js, vectors, caps)`: `LayerIntervention`; `vectors` `{layer: [k, d]}`, `caps` `{layer: [k]}` (e.g. `ReadoutStats.caps`). `edit` sets each readout to `min(readout, cap)`; the part of `h` orthogonal to the vectors is untouched.
- `readout.py`
  - `lens_logits(js, prompt, interventions=(), layers=None, positions=None)`: `{layer: [n_positions, vocab]}` from `lens.apply`, with the interventions applied (an all-ones mask shaped like jlens's encoding of the prompt).
  - `token_ranks(js, prompt, ids, position=-1, layers=None, interventions=())`: best rank of those tokens in the J-lens readout, per layer.
  - `readout_layers(js)`: the fitted layers plus the model's final layer (the layers `residual_logits` accepts).
  - `residual_logits(js, resid, layer)`: fp32 `[..., vocab]` J-lens logits for residuals `[..., d]` you already have (e.g. from `model.inference.forward_residuals`): `lens.transport` if the layer has a Jacobian, then `lens_model.unembed` (casts to the head's dtype). The final layer needs no Jacobian, so its row equals the model's output logits; any other unfitted layer raises `ValueError`. Matches `jlens.vis.compute_slice`.
- `decompose.py`: the paper's J-space as a sparse nonnegative combination of at most 25 J-lens vectors, found by gradient pursuit.
  - `jspace_decompose(lens, W_U, h, layer, k)`: returns the J-space part of `h`, the chosen token ids, and their coefficients.
  - `non_jspace_part(lens, W_U, h, layer, k)`: `h` minus its J-space part (used by the probes in `evaluation/`).
- `fit_lens.py`: CLI that fits a new lens with the official `jlens.fit` on WikiText (paper settings: 128 tokens, up to 1000 prompts) on the profile's model, optionally with an unmerged LoRA adapter. This is the "recomputed J-lens" from the proposal, and the way to get a lens for a model without a prefit one (Qwen3-0.6B). Takes `--config`, `--model`, `--device`, `--adapter`, `--out`, `--n_prompts`, `--dim_batch` (the last two default to `fit_n_prompts` / `fit_dim_batch` of `jspace_config(run)`; `with_flags(cfg, args)` applies them). `main` parses flags, loads the model (and adapter), freezes it, downloads the WikiText prompts, builds a `"fit"` provenance (`provenance_for(profile.name, --adapter, fit_recipe(cfg, len(prompts)), FIT)`) and calls `fit_to_file`.
  - `FIT_CORPUS`: `"wikitext-103-raw-v1"`, the corpus name recorded in sidecars (what `load_wikitext_prompts` streams).
  - `fit_recipe(cfg, n_prompts)`: `{"corpus": FIT_CORPUS, "n_prompts": n_prompts, "max_seq_len": cfg.fit_max_seq_len}`, the recipe recorded in a sidecar (also used by `run_stamp_lens`).
  - `fit_to_file(lm, prompts, cfg, out, provenance)`: `check_resume(out, provenance)`, then writes `provenance` to `<out>.json`, then `jlens.fit` on `lens_view(lm)` (the model as loaded, adapter included) with `cfg.fit_dim_batch`, `cfg.fit_max_seq_len` and `checkpoint_every=cfg.fit_checkpoint_every`, checkpointing to `<out>.ckpt`; saves the lens to `out` (creating its folder) and returns it. `provenance` must describe `lm` and `prompts`.

  The fit resumes from an existing `<out>.ckpt`: rerunning the same `--out` with a larger `--n_prompts` extends the fit (the first prompts are skipped, not refitted). Resuming is refused (before any fitting) if the checkpoint has no sidecar, or if its sidecar names another profile, adapter folder or adapter weights, or another recipe apart from `n_prompts`; so a different model or adapter must use a different `--out`. The sidecar is written before the fit starts, so its `n_prompts` is the requested count; the lens file's own `n_prompts` is what was fitted.
  ```
  python -m jspace.fit_lens --adapter path/to/adapter --out lenses/recomputed.pt
  ```
- `provenance.py`: which model and recipe a lens file came from, as a sidecar JSON `<lens file>.json` (beside jlens's `<lens file>.ckpt`). Checked where a lens is claimed to be a model's own (the viewer's refit lens); `load_lens` does not check it, since evaluation deliberately reads an adapter through another model's lens (`--lens_path`, `run_mechanism --extra_lens`).
  - `LensProvenance(profile, adapter, adapter_fingerprint, recipe, source)` (frozen): profile name; adapter folder name and sha256 hex of its weights file (`model.lora.ADAPTER_WEIGHTS_FILE`), both None for a base model; `recipe` `{"corpus", "n_prompts", "max_seq_len"}`; `source` `FIT` (`"fit"`, written by `fit_to_file`) or `ASSERTED` (`"asserted"`, written by `run_stamp_lens`), anything else raises `ValueError`. `.model`: the `{profile, adapter, adapter_fingerprint}` dict.
  - `sidecar_path(lens_file)`: `<lens file>.json`. `checkpoint_path(lens_file)`: `<lens file>.ckpt`.
  - `file_sha256(path)`: sha256 hex of a file, read in 1 MB chunks.
  - `model_identity(profile, adapter_dir)`: `{profile, adapter, adapter_fingerprint}` of a model (hashes the adapter's weights file; a missing file raises).
  - `provenance_for(profile, adapter_dir, recipe, source)`: a `LensProvenance` for that model and recipe.
  - `write_provenance(lens_file, prov)`: writes the sidecar (overwrites). `read_provenance(lens_file)`: reads it; a missing sidecar raises `FileNotFoundError` naming the `run_stamp_lens` command.
  - `differences(found, expected)`: `"key: lens has X, expected Y"` for each key whose value differs (keys of either dict).
  - `require_lens_of(lens_file, profile, adapter_dir)`: the lens's provenance; raises `ValueError` naming each differing field unless the sidecar's profile, adapter folder name and adapter fingerprint match the given model (a retrained adapter changes the fingerprint). The one check the viewer (and the analysis package) call.
  - `check_resume(lens_file, prov)`: nothing if `<lens file>.ckpt` does not exist; otherwise raises `FileNotFoundError` (delete the checkpoint or stamp the lens) if there is no sidecar, and `ValueError` if the sidecar's model or recipe (ignoring `n_prompts`) differs from `prov`.
- `run_stamp_lens.py`: CLI that writes an `"asserted"` sidecar for a lens fitted before sidecars existed, on the user's word that it was fitted with `fit_lens` on that model and adapter. Loads no model. Takes the shared flags (only the profile name is used), `--lens`, `--adapter` (none = base model), `--n_prompts` (required).
  - `check_stampable(lens_file, profile, adapter_dir, n_prompts)`: raises if the lens file is missing, already has a sidecar, holds a different `n_prompts` (read with `jlens.JacobianLens.load` on CPU), or, with an adapter (`_check_adapter`), if the adapter was saved from another profile or its weights file is newer than the lens file (retrained after the fit).
  - `stamp_lens(lens_file, profile, adapter_dir, n_prompts, cfg)`: `check_stampable`, then writes and returns `provenance_for(profile, adapter_dir, fit_recipe(cfg, n_prompts), ASSERTED)`.
  ```
  python -m jspace.run_stamp_lens --lens lenses/mclamp.pt --adapter runs/mclamp --n_prompts 100
  ```

## Usage
```python
from model.config import load_model_profile, load_run_config
from model.loading import load_model
from model.inference import next_token_logits
from jspace import jspace_config, load_jspace, lens_vectors, token_variants, ProjectOut, ReadoutClamp

run = load_run_config("configs/run.yaml")   # configs/exp3.yaml: band 8-26, stats/exp3/
js = load_jspace(load_model(load_model_profile(run.model, run.profiles_dir)), jspace_config(run))
ids = token_variants(js.lm.tokenizer, "spider")
ablate = ProjectOut(js, lens_vectors(js.lens, js.lm.unembedding_matrix, ids, js.band))
logits = next_token_logits(js.lm, ["Fact: The number of legs on the animal that spins webs is"], [ablate])

# clamp instead of zeroing (needs <readout_stats_dir>/<profile>.pt, or load_jspace(..., stats_path=...))
vecs = lens_vectors(js.lens, js.lm.unembedding_matrix, ids, js.band)
clamp = ReadoutClamp(js, vecs, js.readout_stats.caps(ids, js.band, js.cfg.clamp_z))
```

## Open choices (the paper doesn't specify these)
- `TopKAblation`: "most strongly activated" is the J-lens vector activation `W_U[v] J_l h`. The clean top 10 are excluded per position.
- Vectors are not normalized, because ProjectOut and TopKAblation build an orthonormal basis anyway.
- Gradient pursuit selects atoms by raw (not norm-scaled) correlation with the residual.
- Model is `Qwen/Qwen3-1.7B` (the lens was fit on it), prompted with raw `Fact: ...` text and no chat template, so thinking mode never activates.
- The first token of each row is never edited. Qwen's first position is an attention sink with huge activations, and the official fitting code also skips early positions. Editing it breaks the model outright (output like `' tại tại вот'`), whereas the paper reports that ablation leaves fluency intact.
- jlens tokenises prompts itself inside `lens.apply` and `jlens.fit` (debt 001). For Qwen it equals `lm.token_ids` (no BOS token; a test checks it).
- Fitting needs a GPU for a real lens: one prompt takes about 3 minutes on an M-series Mac with `--dim_batch 8`, and `--dim_batch 64` runs out of memory there.
