# analysis

Supplementary analyses that are neither training, evaluation nor the viewer. The first one, `python -m analysis.run_lens_cosine`, compares J-lenses layer by layer: for every vocabulary token `t` (all 151,669 real tokens of Qwen3; W_U's padding rows are left out) and every layer `l` both lenses have, the cosine similarity between `v_a = W_U[t] @ J_l` under lens a and `v_b` under lens b, and the length ratio `|v_b| / |v_a|`. LoRA does not touch `W_U`, so only `J_l` differs between the lenses. `J_l` maps layer `l` to the final layer, so a change at layer `l` can come from any later block. Every setting (which lenses, which comparisons, word groups, output folder) is in `configs/analysis.yaml`.

Depends on `jspace/` (lens loading, `lens_vectors`, `token_variants`, `band_for`, `require_lens_of`), `evaluation/` (`load_items`, `write_json`, `EvalConfig`) and `model/` (loading, CLI flags). Nothing depends on it. Only `plots.py` imports matplotlib; only `files.py` (and `evaluation.cli_common.write_json` for `summary.json`) writes files. Tested in `tests/test_analysis.py` without a model.

## Outputs (`out_dir`, default `results/analysis/lens_cosine/`)
- `<comparison>/layer_NN.csv`: one per layer, every token, columns `rank, token_id, token, cosine, norm_ratio, role`, sorted by increasing cosine (rank 0 = least similar). `role` is the token's tracked group or empty. UTF-8.
- `<comparison>/extremes.txt`: the `n_extremes` lowest and highest tokens of every layer.
- `<comparison>/comparison.pt`: `{layers, token_ids, cosine, norm_ratio}` (`[n_layers, n_tokens]` fp32), so figures can be redrawn (`files.load_comparison`).
- `<comparison>/tracked.csv`: one row per (layer, tracked token): `layer, role, word, token_id, token, cosine, norm_ratio, rank, percentile`.
- `summary.json`: profile, band, `main`, `control`, `panels` (the figure panels in order), `n_tokens`; each lens's source (Hub location or file path and adapter), `n_prompts` and provenance sidecar (None for the prefit lens); per comparison: lens names, layers, whole-vocabulary cosine quantiles per layer, per-group stats per layer (`median_cosine`, `mean_percentile`, `n_tokens`) and a count of non-finite cosines; per group: word and token counts and words with no single-token spelling; dropped common words with the dataset roles that dropped them.
- `rank_curves.png`: cosine against word rank, one line per layer coloured by depth (one colour bar for all panels); one panel per `panels` entry in order, two per row, shared y axis.
- `layer_summary.png`: median cosine against layer for `main`: the whole vocabulary (with its 5th-95th percentile wash) and each tracked group; then the whole-vocabulary median of every other panel except `control` (extra lines in dark neutral inks, at most two), and the control's in gray; band layers shaded and labelled.
- `group_ranks.png`: where each tracked group falls in each layer's ranking: mean percentile rank (0 = least similar, 100 = most similar) against layer, one line per group; one panel per `panels` entry, two per row, on a shared 0-100 axis, a gray reference line at 50 ("middle of the vocabulary", named in the one legend), band shaded and labelled on every panel.

Token text is decoded per id with `clean_up_tokenization_spaces=False`; spaces print as `␣`, `\n` `\t` `\r` are escaped, other control / format / separator characters print as `\u{XXXX}`. Percentile rank = `100 * rank / (n_tokens - 1)`: 0 = least similar token of that layer.

## Tracked word groups
In precedence order (a token in two groups keeps the earlier one): `train_bridge` (bridges of the items in `split_file`'s `train_split`, the words exp 2 clamped), `other_bridge` (every other dataset bridge), `common_word` (`data/common_words.txt`, minus, case-insensitively, any word the dataset uses as a bridge, swap word or answer). Every word becomes token ids by the same rule, `jspace.token_variants` (with and without a leading space; original, lower and capitalised case); a word with no single-token spelling contributes nothing and is listed in the summary.

## Files
- `__init__.py`: package docstring only.
- `config.py`: settings from `configs/analysis.yaml`.
  - `LensSpec(name, file, adapter)` (frozen): `file` None = the profile's prefit lens; `adapter` None = base model. `.is_prefit`.
  - `AnalysisConfig` (frozen): `lenses`, `comparisons` (name -> `(lens a, lens b)`), `main` (drawn in full in layer_summary), `control` (its gray line), `panels` (ordered comparisons drawn as figure panels; holds main and control), `titles` (comparison -> plot title), `band_label`, `out_dir`, `bridge_dataset`, `split_file`, `train_split`, `common_words_file`, `chunk_tokens`, `n_extremes`, `quantiles`.
  - `load_analysis_config(path=DEFAULT_ANALYSIS_CONFIG)`: reads the YAML (`panels` required), paths relative to its folder; raises `ValueError` for a lens that is not exactly `{prefit: true}` or `{file, adapter?}`, a comparison naming an unknown lens, a panel that is not a comparison with a title or is listed twice, or a `main` / `control` missing from `panels` (`_check_panels`).
- `lens_cosine.py`: the maths (torch only).
  - `LensComparison(layers, token_ids, cosine, norm_ratio)` (frozen): `[n_layers, n_tokens]` fp32 tensors on CPU.
  - `shared_layers(lens_a, lens_b) -> list[int]`: sorted layers both lenses have.
  - `compare_lenses(lens_a, lens_b, W_U, token_ids, layers, chunk_tokens) -> LensComparison`: per layer, `chunk_tokens` tokens at a time through `jspace.lens_vectors` on W_U's device; cosine clipped to [-1, 1] against rounding; a zero-length vector gives NaN / inf (not hidden).
  - `rank_order(values) -> Tensor`: indices sorting ascending, ties in original order.
  - `token_ranks(cmp) -> Tensor`: `[n_layers, n_tokens]` rank of each token in its layer (0 = lowest cosine).
  - `percentiles(ranks, n_tokens) -> Tensor`: `100 * rank / (n_tokens - 1)`.
  - `layer_quantiles(cmp, quantiles) -> {layer: {q: value}}`: whole-vocabulary cosine quantiles (linear interpolation).
  - `group_stats(cmp, token_ids) -> {layer: {median_cosine, mean_percentile, n_tokens}}`: over those tokens; percentiles among all compared tokens.
  - `token_columns(cmp, token_ids) -> Tensor`: column of each id; an id not compared raises `KeyError`.
- `tokens.py`: which tokens and how they print (no file access).
  - `TRAIN_BRIDGE`, `OTHER_BRIDGE`, `COMMON_WORD`, `GROUP_ORDER`: group names in precedence order.
  - `TrackedToken(role, word)` (frozen): a tracked token's group and the word it spells.
  - `vocab_ids(tokenizer)`: `range(len(tokenizer))`.
  - `visible_text(text)`, `token_texts(tokenizer, ids)`: readable one-line token text (see above).
  - `dataset_word_roles(items) -> {lower word: roles}`: every bridge, swap_to and answer.
  - `dropped_common_words(common_words, items) -> {word: roles}`: common words the dataset uses.
  - `word_groups(items, train_names, common_words) -> {group: words}`: the three groups, each unique in first-seen order.
  - `tracked_tokens(tokenizer, groups) -> {token id: TrackedToken}`: via `token_variants`; the first group and word to claim a token keep it. (The plan's `token_roles`, returning the word as well.)
  - `tokenless_words(tokenizer, groups) -> {group: words}`: words with no single-token spelling.
  - `ids_of_role(tracked, role) -> list[int]`: token ids of one group.
- `report.py`: rows, text and summary pieces (pure).
  - `LAYER_HEADER`, `TRACKED_HEADER`, `UNTRACKED` (`""`, the role of an untracked token).
  - `layer_rows(cmp, row, texts, tracked)`: one layer's CSV rows, increasing cosine; floats to 6 decimals.
  - `extremes_text(cmp, texts, n, title)`: the n lowest and highest tokens per layer.
  - `tracked_rows(cmp, tracked, texts)`: one row per (layer, tracked token), with rank and percentile.
  - `all_group_stats(cmp, tracked, groups) -> {group: group_stats}`: groups with at least one token.
  - `comparison_summary(pair, cmp, quantiles, stats)`, `group_summary(groups, tracked, tokenless)`: the `summary.json` entries.
- `plots.py`: the three figures (`matplotlib.figure.Figure`, no pyplot or global rcParams); colours, markers, line widths, sizes and font are named constants (layer ramp light to dark blue; fixed colour and marker per group; gray control; dark neutral inks `EXTRAS` for extra comparisons; text never in a series colour). A panel is `(title, data)`; panel grids are `PANEL_COLUMNS` (2) per row of `PANEL_WIDTH` x `PANEL_HEIGHT` in (two panels = 13 x 5.6 in), y shared, y label on the first column only.
  - `rank_curves_figure(panels: [(title, LensComparison)]) -> Figure`: one panel per comparison, one line per layer, one colour bar "layer" for all rows; raises `ValueError` if the comparisons cover different layers.
  - `layer_summary_figure(main, group_stats, extras, control, band, band_label) -> Figure`: `main` / `control` / each extra are `(title, layer_quantiles)`; `SUMMARY_SIZE` (13 x 5.6 in); needs the 0.05, 0.5 and 0.95 quantiles (raises `ValueError` naming the missing one) and at most `len(EXTRAS)` (2) extras; legend below the plot (vocabulary, wash, groups, extras, control).
  - `group_ranks_figure(panels: [(title, stats)], band, band_label) -> Figure`: stats as `report.all_group_stats` returns; same group colours and markers as the layer summary; reference line tagged `gid=REFERENCE` at `MIDDLE_PERCENTILE` and the band on every panel; 0-100 y; one legend below.
  - Panel helpers: `_panel_grid(n) -> (rows, cols)`, `_panel_figure(n) -> (Figure, 2-D axes grid)` (unused slots hidden), `_first_column_ylabel`, `_common_layers(comparisons)` (the one layer list all panels share, else `ValueError`), `_reference_lines(ax, layers, extras, control)` (each extra's whole-vocabulary median styled `EXTRAS` in order, then the control; more extras than styles raises), `_layer_colorbar` (aspect scaled by the rows so the bar keeps its width).
  - Shared helpers: `_group_lines` (one series per group of a stats field), `_series` (a 2 px line with ringed markers, `gid` = series key), `_layer_panel` (band, styling, layer ticks), `_middle_line`, `_shade_band`, `_figure_legend` (one row for up to `LEGEND_ONE_ROW` entries, else `LEGEND_COLUMNS` columns), `_style_axes`, `_finish` (font on every text).
- `files.py`: file access.
  - `read_word_list(path)`, `write_csv(path, header, rows)`, `read_csv(path)`, `write_text(path, text)` (all UTF-8), `save_figure(fig, path)` (PNG at `FIGURE_DPI` = 200), `save_comparison(cmp, path)`, `load_comparison(path)`.
- `run_lens_cosine.py`: the CLI. Flags: `--config`, `--model`, `--device` (shared), `--analysis_config` (default `configs/analysis.yaml`).
  - `check_lens_files(cfg, profile)`: `require_lens_of` on every file lens before the model loads (a lens whose sidecar names another model, or no sidecar, stops the run).
  - `lens_entry(spec, lens, provenance, profile)`: a lens's `summary.json` record.
  - `load_groups(cfg)`: dataset items, train split names and common words -> `(groups, dropped)`.
  - `run_comparisons(cfg, lenses, W_U, token_ids)`: `compare_lenses` per comparison, timed.
  - `write_comparison(out, cmp, texts, tracked, title, n_extremes)`, `build_summary(cfg, profile, band, lens_entries, results, stats, groups, tracked, tokenless, dropped)`, `write_figures(cfg, results, stats, band)` (the three PNGs; `stats` = comparison -> `all_group_stats`, computed once in `main`).
  - `titled_panels(cfg, values) -> [(title, value)]`: `values` (keyed by comparison) in `cfg.panels` order, with their titles.
  - `summary_figure(cfg, results, stats, band) -> Figure`: layer_summary's figure: `main`, the panels that are neither main nor control as extras (in order), `control`.
  - `main(argv=None)`: loads the base model (no adapter; only `W_U`, tokenizer and device are used), every lens (`jspace.load_lens`), the band of `--config` (`jspace.band_for`), then writes everything above.
- `data/common_words.txt`: 322 everyday lower-case English words (nouns, verbs, adjectives; no proper nouns or place / person names), written for this repo.
