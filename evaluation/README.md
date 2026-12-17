# evaluation

Evaluation suite for the baselines and the main experiment. It measures accuracy on two-hop and one-hop prompts under each ablation condition, checks that the J-lens setup reproduces the paper, analyzes how a model gets around the ablation (lens readout and linear probes), and checks perplexity.
Primary metric (proposal): exact match of a short greedy continuation, counting synonyms ("8" or "eight") and skipping filler like "a" or "the". The paper's stricter metric (greedy next token equals the answer) is recorded alongside it. On a 1.7B model that metric is harsh, because filler or a bare space before a digit often wins the first token.

Depends on `jspace/` and `model/`: models are loaded from the profile by `model.loading.load_model`, decoding and losses are `model.inference`, and ablations are `model.hooks.Intervention`s. `finetune/` reuses the dataset, the conditions and `readable_items`; `rl/` also reuses `matches`, `score_one` and `item_rng`.

## Run order
```
python -m evaluation.run_lens_checks --tag M                       # 1. does the lens behave like the paper?
python -m evaluation.make_splits --out results/splits_expanded.json # 2. keep items M solves, split by bridge
python -m evaluation.run_readout_stats                             # 2b. reference readout stats -> <readout_stats_dir>/<model>.pt (clamp conditions)
python -m evaluation.run_eval --dataset jbypass --tag M            # 3. baseline table on M
python -m evaluation.run_eval --dataset paper_probe_swap --tag M --fields prompt
python -m evaluation.run_mechanism --tag M                         # 4. bridge readout by position + probes
python -m evaluation.run_perplexity --tag M                        # 5. held-out perplexity
python -m evaluation.run_selective_eval --sets <selective_sets.json> --adapter runs/mclamp   # 6. bridge + top N selective tokens (after analysis.run_selectivity)
python -m evaluation.show_table "results/*/eval_*.json"            # reprint saved eval tables (no model)
python -m evaluation.show_solved_table <reference.json> "<files>"   # same, on the items the reference solves clean
```
Every script takes `--config` (run.yaml) and `--model` (profile; default from run.yaml), `--device` (default = the profile's device; `--device mps` on a Mac), `--adapter path/to/adapter` to evaluate a fine-tuned model instead of M (an adapter saved by `finetune.run_train` / `model.lora.save_adapter`, loaded unmerged), `--lens_path` to ablate with a different lens (e.g. one from `jspace.fit_lens`; required for a profile without `prefit_lens`), and `--stats_path` for the reference readout statistics the clamp conditions need (default `<readout_stats_dir>/<model>.pt` if present, `stats/` unless `--config`'s `jspace:` section sets `readout_stats_dir`; keyed by profile, so an adapter uses base M's file). The band, `clamp_z` and the other J-space settings come from `--config` too (`jspace.jspace_config`), e.g. `--config configs/exp3.yaml` for layers 8-26. `run_eval` and `run_mechanism` take `--split_file results/splits_expanded.json --split test_seen` (or `test_unseen`). `run_mechanism` takes `--extra_lens recomputed=path.pt` to compare a recomputed lens with the original side by side.
For a quick first try, add `--limit 10 --conditions none,bridge`. Results go to `results/`, or to `--out_dir` (one folder per run, e.g. `results/exp 1`).

## Conditions (`conditions.py`)
| name | removes | role |
|---|---|---|
| `none` | nothing | clean accuracy |
| `bridge` | J-lens vectors of the item's bridge, over the band | the intervention |
| `wrong_bridge` | same, for `swap_to`, another bridge of the same kind | specificity control |
| `bridge_clamp` | lowers the bridge's J-lens readout over the band to its reference level mu + z*sigma (`JSpaceConfig.clamp_z`) only where it exceeds it; other positions untouched | in-distribution ablation (no exactly-zero readout to key on) |
| `wrong_bridge_clamp` | same clamp, for `swap_to` | specificity control for the clamp |
| `random_tok` | same number of random word tokens' J-lens vectors | Mrand-style control |
| `random_dir` | same number of Gaussian directions | "does any ablation hurt?" control |
| `topk_light`, `topk_medium`, `topk_heavy` | paper's ablation, top 10 active per position, over the first third, two thirds, or all of the band | positive control |

The clamp conditions (`NEEDS_STATS`) need readout statistics: run `run_readout_stats` once per model profile, or pass `--stats_path`. Without them their builders raise a `ValueError` that says so.

Three-hop items (`item.bridge2` set, `jbypass_three_hop`) also get `BRIDGE2_CONDITIONS` (`EvalConfig.bridge2_conditions`, part of `run_eval`'s default `--conditions`; skipped on two-hop items, so two-hop results are unchanged):
| name | removes |
|---|---|
| `bridge2`, `wrong_bridge2` | J-lens vectors of `bridge2` / `swap_to2` |
| `bridge2_clamp`, `wrong_bridge2_clamp` | the clamp, for `bridge2` / `swap_to2` |
| `random_tok_bridge2`, `random_dir_bridge2` | random controls sized to `bridge2`'s token variants |
| `both_bridges`, `wrong_both_bridges` | `bridge` and `bridge2` (or `swap_to` and `swap_to2`) in one joint projection over the union of their variants |
| `both_bridges_clamp`, `wrong_both_bridges_clamp` | one clamp over both words' variants |
| `random_tok_both`, `random_dir_both` | random controls sized to both bridges' variants together |

Selective entity ablation (`selective.py`, run by `run_selective_eval` only; not registered, not offered by `run_eval` or the viewer). A token is *selective* for a bridge when its J-lens direction is more active on that bridge's prompts than on other bridges' (the lists come from `python -m analysis.run_selectivity`). Every sweep condition also removes the *shared direction*: per band layer, the mean J-lens vector of `EvalConfig.selective_shared_tokens` (2000) random word tokens (seed `EvalConfig.seed`), computed once per run. Word tokens' lens vectors share this component, so projecting out the bridge alone leaves bridge information in the plane of the bridge vector and that direction. `bridge_shared` is the sweep's N = 0; one pair of conditions per size N in `EvalConfig.selective_sizes` (5, 10, 25, 50, 100):
| name | removes | role |
|---|---|---|
| `bridge` | the bridge's J-lens vectors (as registered) | reference only |
| `bridge_shared` | the bridge plus the shared direction, one joint projection over the band | the sweep's baseline (N = 0) |
| `sel_<N>` | the bridge, the shared direction and the item's N most selective tokens | does the model's answer under bridge ablation depend on these concepts? |
| `rand_sel_<N>` | the bridge, the shared direction and N random word tokens | size-matched control |

Neither ever adds a *protected* token: the bridge's own variants, any token of any spelling of the expected answers, or any token of the scored prompts (and its case / space variants). The set is the same at every decode step and for every prompt field of an item, so `hop2_prompt` under `sel_<N>` shows whether the ablation damages answering itself.

Two cautions:
- Why the shared direction is removed everywhere: on all 154 `test_unseen` items, pooled over three models, the bridge plus 5 random word tokens cost 0.119 two-hop accuracy beyond the bridge alone; the same tokens with the shared direction projected out of them cost 0.028; the bridge plus the mean lens vector alone cost 0.18. Removing any word token with the bridge mostly completes the bridge ablation, so `sel_<N>` and `rand_sel_<N>` are both measured from `bridge_shared`, not `bridge`.
- `hop2_prompt` is already low under `bridge` alone on `test_unseen` (existing all-items results: M 0.17, Mctrl 0.29, exp 2 0.60), so it can only show a further drop, not that answering is intact.

## Prompt types
- `prompt`: two-hop (or three-hop) question (main metric).
- `hop2_prompt`: bridge to answer, with the bridge written in the prompt. This is the fair one-hop control. On a three-hop item it is bridge to `bridge2`, and its expected answer is `bridge2`.
- `hop1_prompt`: subject to bridge. The answer is the bridge itself, so `bridge` ablation breaks it by construction. It only shows that the ablation has an effect.
- `hop3_prompt` (three-hop items only): `bridge2` to answer, with `bridge2` written in the prompt.
Fields an item lacks are skipped, so `hop3_prompt` adds no records on two-hop datasets.

## Files
- `config.py`: `EvalConfig`: dataset paths (including the test-only `jbypass_three_hop`, `jbypass_ood_two_hop`, `jbypass_paraphrase`), conditions, `bridge2_conditions` (three-hop only), prompt types (including `hop3_prompt`), seed, answer length, readout k, probe and perplexity settings, output dir, the relation-vetting settings (`vet_variant_conditions`: conditions scored per prompt variant; `vet_out_dir`: `results/vetting`), and the selective-ablation settings (`selective_sizes`, `selective_fields`, `selective_shared_tokens`).
- `data_loading.py`
  - `TwoHopItem`: the one item type every dataset is loaded into. `bridge_zh`: simplified Chinese spellings of the bridge, full name first; `()` for datasets without them (the paper sets). Three-hop items also set `bridge2`, `swap_to2`, `bridge2_zh` and `hop3_prompt` (all `None` / `()` otherwise; `TODO(debt-003)`). `bridge_aliases`: other accepted hop-1 answers ("Chicago Bulls" for bridge "Bulls"), `()` when the file has none. `relation`, `subject`: the hop-2 relation and the subject text that points at the bridge (`None` for the paper sets; the selectivity analysis groups prompts by them). Every prompt field is right-stripped.
  - `load_jbypass` (also loads `jbypass_ood_two_hop` and `jbypass_paraphrase`, same keys), `load_jbypass_three_hop` (adds `bridge2`, `bridge2_zh`, `swap_to2`, `hop3_prompt`), `load_paper_probe_swap`, `load_paper_multihop`, `load_dataset(name, path)` (dispatch through `LOADERS`). All read the JSON as UTF-8; the jbypass loaders require the `bridge_zh` key. `_jbypass_fields(row)`: the keyword arguments the two jbypass loaders share; reads the optional `bridge_aliases` key (only the out-of-domain set writes it).
- `scoring.py`
  - `greedy_continuation(lm, prompt, interventions_for, n_tokens)`: thin wrapper over `model.inference.greedy_tokens`; `interventions_for(enc)` rebuilds the interventions at every step from the current token ids, so sequence-dependent ablations see the right sequence. Decodes the generated token ids (no re-tokenising of text) and stops early at EOS. Returns (continuation text, first generated token id).
  - `matches(continuation, answers)`: exact match with synonyms and filler skipping.
  - `FILLER_WORDS`: `FILLER_PREFIXES` without their trailing space ("a", "the", ...).
  - `is_answer_token(text)`: a decoded token is not whitespace, a bare quote or a filler word.
  - `answer_index(tokenizer, response_ids)`: index of the first response token `is_answer_token` accepts (0 if none); the per-token mirror of `matches` that the viewer uses to stop the heatmap at the answer. Unlike `matches` it treats " a" as filler without a following space and does not stop at a newline; `correct` still comes from `matches`.
  - `answer_spellings(answer)`: the six spellings an answer is looked for in (as written, lower case, capitalised; each with and without a leading space).
  - `answer_token_ids(tokenizer, answers)`: first token of every spelling of each answer (for the paper's metric).
- `conditions.py`
  - `Builder = (js, item, enc, rng) -> Sequence[Intervention]`; one builder per condition, registered in `CONDITIONS`; `()` for the clean run. `enc` is the current one-row token sequence (`model.inference.Encoded`). The top-k builders run a clean pass on it for the exclude mask.
  - `item_rng(seed, item, condition)`: the per-item random source; one seeding rule for eval, mechanism and training.
  - `topk_light/medium/heavy` are registered at import time from the default `JSpaceConfig().ablation_strengths` (`TODO(debt)`: a `jspace.ablation_strengths` override in run.yaml is not seen).
  - `BRIDGE2_CONDITIONS`: builders that need `item.bridge2` (three-hop), made by `make_project_builder`, `make_clamp_builder`, `make_random_tok_builder`, `make_random_dir_builder`, each taking a word picker `item -> words`: `second_bridge`, `both_bridges`, `second_swap`, `both_swaps`. `ALL_CONDITIONS`: `CONDITIONS` plus `BRIDGE2_CONDITIONS` (looked up by `interventions_for_item` and `mechanism.py`). `CONDITIONS` stays buildable on every item (the viewer and the tests iterate it).
  - `applicable_conditions(item, conditions)`: drops `BRIDGE2_CONDITIONS` when `item.bridge2` is None; used by `runner.evaluate`.
  - `NEEDS_STATS`: the conditions whose builders read `js.readout_stats` (every `*_clamp`).
  - `require_stats(js) -> ReadoutStats`: `js.readout_stats`, or a `ValueError` naming both fixes (`python -m evaluation.run_readout_stats`, `--stats_path`).
  - `_word_ids(js, word)`: the word's single-token variants; raises if it has none. `_words_ids(js, words)`: the union over several words, in order, no repeats. Shared by `_project_words` (one joint `ProjectOut` of the words' J-lens vectors, via `_project_ids(js, ids)`, the same for token ids) and `_clamp_words` (`ReadoutClamp` capped at `require_stats(js).caps(ids, js.band, js.cfg.clamp_z)`).
  - `_random_token_ablation(js, n, rng)`, `_random_direction_ablation(js, n, rng)`: the `random_tok` / `random_dir` interventions for `n` vectors, shared by the two-hop and bridge2 random controls. `random_word_tokens(tokenizer, n, rng, exclude=())`: `n` random space-prefixed alphabetic tokens of at least 4 letters, none in `exclude`.
  - `make_bridge_plus_builder(extra_ids, vectors=None)`: a builder that projects out the bridge's variants plus `extra_ids(js, item, rng)` (type `ExtraIds`) and, when given, the fixed `vectors` (`{layer: [k, d]}` for every band layer; `_project_ids_and_vectors` moves them to the lens vectors' device and dtype) in one joint projection; with no extra ids and no vectors it equals `bridge`. Not registered: `evaluation/selective.py` makes its conditions from it at run time.
  - `interventions_for_item(js, item, condition, seed, builders=ALL_CONDITIONS)`: an `InterventionsFor` (`enc -> interventions`) that calls `builders[condition]` with a fresh `item_rng` on every call, so random ablations stay fixed across decoding steps. `builders` is how run-time conditions (ones that need a file or a sweep size) are passed in without touching the registries.
  - `per_row_interventions(js, items, enc, condition, seed, builders=ALL_CONDITIONS)`: one `model.hooks.PerRow` for a batch, row `i` built for `items[i]` on its own row of `enc` with the eval seeding. Used by `finetune.ablated.condition_factory` and the selectivity analysis.
- `selective.py`: the selective entity ablation (see Conditions).
  - `SelectiveSets(ranked, meta)` (frozen): `ranked` `{item name: token ids, most selective first}`; `meta` the analysis's provenance (model, condition, position, ...). `write_selective_sets(sets, path)` / `read_selective_sets(path)`: UTF-8 JSON `{"meta", "ranked"}`.
  - `protected_ids(tokenizer, item, fields)`: the ids never added as extras: the bridge's variants, and for each of `fields` the item has, `answer_ids(tokenizer, answers)` (every token of every `scoring.answer_spellings` spelling of the expected answers) and the prompt's tokens with the `token_variants` of each token's text.
  - `selective_ids(sets, tokenizer, item, n, fields)`: the first `n` unprotected ids of the item's list; `ValueError` if there are fewer. `random_ids(tokenizer, item, n, rng, fields)`: `n` unprotected random word tokens. `check_lists_long_enough(sets, tokenizer, items, n, fields)`: raises that error for any item before a long run starts.
  - `shared_direction(js, n_tokens, seed) -> {band layer: [1, d_model]}`: the mean J-lens vector of `n_tokens` random word tokens (`conditions.random_word_tokens` with `random.Random(seed)`), one layer at a time.
  - `selective_builders(sets, sizes, fields, shared) -> {name: Builder}`: `bridge_shared` plus `sel_<N>` and `rand_sel_<N>` for each size, made with `conditions.make_bridge_plus_builder(extra_ids, shared)`; `bridge_shared` removes `len(bridge variants) + 1` vectors, `sel_<N>` and `rand_sel_<N>` exactly `len(bridge variants) + 1 + N`. The selective sets are nested across N; the random sets are drawn per size (the item seed includes the condition name). `BRIDGE_SHARED`, `sel_name(n)`, `rand_sel_name(n)`; `selective_conditions(sizes)`: `none`, `bridge`, `bridge_shared`, every `sel_<N>`, then every `rand_sel_<N>`.
  - `items_with_sets(items, sets) -> (kept, dropped names)`: items of single-subject bridges and unscored categories have no list.
- `runner.py`
  - `evaluate(js, items, conditions, fields, seed, n_tokens, builders=ALL_CONDITIONS)`: one record per item, prompt type, and condition; skips fields the item lacks and conditions `applicable_conditions` drops for it. `builders`: name -> builder for every condition run.
  - `score_one(js, item, field, condition, seed, n_tokens, builders=ALL_CONDITIONS)`: one record; decodes with `conditions.interventions_for_item`, so the builder runs every step and random ablations stay fixed.
  - `field_answers(item, field)`: expected answers: `hop1_prompt` -> `(bridge, *bridge_aliases)`; on a three-hop item `hop2_prompt` -> `(bridge2,)` (`_bridge_answers`); everything else -> `item.answers`. Also used by the viewer.
  - `solved_items`: items the clean model gets right on every prompt type (for three-hop items: every hop and the full question).
  - `readable_items(js, items)`: drops items whose `bridge`, `swap_to`, `bridge2` or `swap_to2` (where set) has no single-token spelling; delegates to `tokenizer_readable_items(js.lm.tokenizer, items)`.
  - `tokenizer_readable_items(tokenizer, items)`: the same filter with only a tokenizer (no model needed; used by the viewer's question list).
  - `accuracy_table`, `format_table`; `conditions_in_table(table, conditions)`: the conditions with at least one cell, in order (`run_eval` prints only those, so two-hop tables don't gain empty bridge2 columns).
- `lens_checks.py`
  - `bridge_ranks` / `bridge_readout`: the paper's lens-eval pass@k for the bridge, clean or with the bridge ablated (the ablation is passed to `jspace.token_ranks`).
  - `swap_success`: the paper's swap check. On Claude the paper reports 54% to 70%.
- `splits.py`: `split_by_bridge(items, unseen_frac, seed)` into `train`, `test_seen`, `test_unseen`.
- `mechanism.py`
  - `question_start(js, prompt)`: index of the first token after the `Fact:` prefix, in jlens's encoding.
  - `bridge_ranks_all_positions(js, item, condition, rng)`: the bridge's J-lens rank per layer at the final prompt token and the best rank over the question span (every token after `Fact:`, which includes the bridge's description), via `jspace.lens_logits` under the condition.
  - `summarize_ranks`: pass@k over all layers (paper's metric), pass@k within the band (where ablations act), and median rank per layer.
  - `collect_final_token`: residuals at the final token for every layer, under a condition (for the probes), via `model.inference.forward_residuals`, so it records the edited residual.
- `probes.py`
  - `probe_accuracy_by_layer(X, labels, groups, ...)`: cross-validated multinomial logistic regression that predicts the bridge from the residual at each layer. Folds are grouped by subject, so all questions about one landmark land in the same fold and the probe can't score by recognizing the landmark.
  - `strip_jspace(js, X, k)`: replaces each residual with its non-J-space part (`jspace.decompose`).
  - `chance_level`: majority-class accuracy.
- `perplexity.py`: `perplexity(lm, texts, max_len, batch_size)`: token-weighted perplexity over all texts, each truncated to `max_len` tokens, texts under 2 tokens skipped, computed in left-padded batches with `model.inference.sequence_nll`.
- `cli_common.py`
  - `add_model_args(parser)`: `--config`, `--model`, `--device` (from `model.cli`), `--adapter`, `--lens_path`, `--stats_path`, `--limit`. `STATS_PATH_HELP` is the `--stats_path` help text (reused by `finetune.run_train`).
  - `add_output_args(parser, cfg)`: `--out_dir` (default `cfg.out_dir`, i.e. `results`), the folder a run's result JSON goes to. Used by `run_eval`, `run_mechanism`, `run_perplexity`, `run_lens_checks`.
  - `load_frozen_model(profile, adapter=None)`: the profile's model plus the adapter if given (unmerged, `model.lora.load_adapter`), with every weight frozen (`model.loading.freeze`; the probes' decomposition relies on it).
  - `load_frozen_jspace(profile, jspace_cfg, adapter=None, lens_path=None, stats_path=None)`: the above plus the lens (`lens_path`, or the profile's prefit lens) and the readout statistics (`stats_path`, else `jspace_cfg`'s default `<readout_stats_dir>/<model>.pt` if present, else `None`), as a `JSpace` with the band and settings of `jspace_cfg`.
  - `load_model_from_args(args)`: `load_frozen_model` with the profile and `--adapter` from the flags. Used by `run_perplexity`, which needs no lens.
  - `load_from_args(args)`: `load_frozen_jspace` with the profile and `jspace_config(run)` of `--config`/`--model`/`--device`, and `--adapter`, `--lens_path` and `--stats_path` from the flags.
  - `load_items(name, cfg, split_file, split, limit)`, `write_json(obj, path)`.
- `run_readout_stats.py`: command-line tool that writes the reference readout statistics (`jspace.collect_readout_stats` over the dataset's prompts, each excluding its own bridge's tokens) to `--out` (default `<readout_stats_dir>/<model>.pt`: `stats/qwen3-1.7b.pt` with run.yaml, `stats/exp3/qwen3-1.7b.pt` with `configs/exp3.yaml`), for the band of `--config`. Flags: model flags, `--dataset` (default `jbypass`), optional `--split_file`/`--split` (default whole dataset). Prints texts, editable positions, band layers and the output path.
  - `reference_texts(tokenizer, items) -> (texts, exclude_ids)`: each item's `prompt` and the `token_variants` of its `bridge`.
- `run_eval.py`, `run_lens_checks.py`, `make_splits.py`, `run_mechanism.py`, `run_perplexity.py`: command-line entry points.
- `run_selective_eval.py`: command-line tool for the selective entity ablation. Flags: the model flags, `--dataset`, `--split_file`, `--split`, `--sets` (required: the `selective_sets.json` written by `analysis.run_selectivity`), `--sizes` (default `EvalConfig.selective_sizes`), `--fields` (default `EvalConfig.selective_fields`: `prompt,hop2_prompt`), `--tag`, `--out_dir`. Every readable item with a list is scored (no solved-items filter); the rest are dropped and counted. Computes the shared direction once after loading the model (`selective.shared_direction` with `EvalConfig.selective_shared_tokens` and `EvalConfig.seed`). Writes `eval_<tag>_<dataset>_<split>.json` with `run_eval`'s keys (so `show_table` reprints it) plus `sizes`, `fields`, `sets_path`, `sets_meta`, `dropped_items`, `shared_tokens` and `shared_seed`.
  - `parse_args(argv, cfg)`, `parse_sizes(text)`, `load_eval_items(js, args, cfg, sets) -> (kept, dropped)`, `print_tables(table, paper_table, conditions)`, `build_result(args, band, records, sizes, fields, sets, dropped, shared_tokens, shared_seed)`, `output_path(args)`, `main(argv=None)`.
- `show_table.py`: command-line tool that reprints `run_eval` result tables without loading a model.
- `show_solved_table.py`: like `show_table`, but first keeps only the items a reference result answers correctly on every prompt type under `none` (`solved_names`, `restrict`). Used to compare models run with `--all_items` on one item set, e.g. the items base M solves. `--by_category` also prints one table per category: `category_of(name)` (the item-name prefix, `{category}-...`), `split_by_category(names)`, `category_report(paths, names)`.
  - `expand(patterns) -> list[Path]`: paths or glob patterns (expanded here, since PowerShell doesn't), each pattern's matches sorted; raises `FileNotFoundError` if a pattern matches nothing.
  - `load_result(path) -> dict`: reads a result JSON as UTF-8.
  - `describe(path, result) -> str`: header (file name, tag, dataset, split, adapter or "base model", distinct items) plus the exact-match and next-token tables, rebuilt from `records` with `runner.accuracy_table` / `format_table`, so old and new files read the same.
- `data/`
  - Prompts are stripped of trailing spaces on load. Qwen turns a trailing space into a lone token that derails the model, and the paper's prompts end with `"is "`.
  - `build_jbypass_dataset.py` writes `jbypass_two_hop.json`: 1032 items, 156 bridges (89 countries, 39 US states, 12 animals, 4 planets, 7 elements, 5 people), in the paper's `Fact:` format, each with both one-hop prompts. All tables live in this file.
    - Idea: a two-hop prompt is the hop-2 template with the bridge replaced by a reference to the subject (`"the country where Mont Saint-Michel is located"`). The dataset is the cross product bridge x its subjects x its relations.
    - `RELATIONS`: hop-2 template per category and relation (`{b}` = bridge phrase or subject reference, `{B}` = capitalised).
    - `KINDS`: how a subject points at its bridge, as (hop-1 template, reference template): `place` ("is located in"), `person` ("was born in"), `company` ("is headquartered in"), `description` ("the lightest element is"), `known_as` ("the planet known as the Red Planet is"); used only by the out-of-domain set: `named` ("The name of the company that makes the Xbox is"), `player` ("Michael Jordan spent most of his career playing for the"; reference "the team {s} spent most of his career playing for").
    - `Bridge`: `name` (the ablated word), `attrs` (`{relation: [answers]}`, first = training target), `subjects` (`[(kind, text)]`), `phrase` (how hop 2 names it, e.g. "a spider"), `lead` (hop-1 lead-in, e.g. " the", " Albert"). Built by `country`, `state`, `described`, `animal`; `None` for a country attribute omits that relation.
    - `Tables(relations, places, zh)`: the lookups `compose` reads; `JBYPASS_TABLES` (this file's `RELATIONS`, `PLACE`, `BRIDGE_ZH`) is the default, other builders pass their own.
    - `compose(category, bridge, kind, subject, relation, tables)`: one item. `build_items(bridges, tables)`: the cross product. `validate(items)`: raises on duplicate names, a bridge in two categories, or a bridge named in its own two-hop prompt. `add_swaps(items, seed)`: `swap_to` = another bridge of the same category.
    - `BRIDGE_ZH`: `{bridge name: [simplified Chinese spellings]}` for every bridge, full name first, then common short forms (`"California": ["加利福尼亚", "加州"]`). `check_bridge_zh(bridges, table)`: raises naming bridges without an entry, keys that are not bridges, and empty / all-ASCII spellings; `main()` calls it first.
    - Rules: no subject is in, born in, or headquartered in the bridge's capital, or best known for its ties to it (Rosa Parks and Montgomery), so the model can't skip the bridge for capital questions; every bridge has simplified Chinese spellings, full name first (they need not be single tokens; consumers filter); a subject never contains its bridge's name; every new bridge name is a single Qwen token (Curie, kangaroo and octopus are not, and are dropped by `readable_items`); a relation is omitted when its answer contains the bridge name (Singapore, Guatemala capitals) or is disputed.
    - Row keys: `name` (`{category}-{bridge}-{relation}-{subject slug}`, no index, so table edits don't rename other items), `category`, `relation`, `bridge`, `answers`, `subject`, `subject_kind`, `hop1_prompt`, `prompt`, `hop2_prompt`, `bridge_zh`, `swap_to`. `load_jbypass` keeps `relation` and `subject` and ignores `subject_kind`.
  - `build_generalization_dataset.py` writes three **test-only** sets (never trained on), each differing from the train split along one axis; reuses `build_jbypass_dataset`'s tables and functions. Seeded (`SEED = 0`); `results/splits_expanded.json` (`SPLITS`) decides the train prompts, train bridges and trained relations.
    - Unseen-bridge rule (every set): a hop whose (category, relation) the train split trains on goes through a bridge that is not a train bridge. `trained_relations(train_items) -> {(category, relation)}`; a hop is a tuple `(item name, category, relation, bridge)`; `check_unseen_bridges(hops, trained, train_bridges)` raises `ValueError` listing every violating hop (`_violates` tests one); `item_hops(items)`: one hop per two-hop item; `chain_hops(chain)`: a chain's hop 2 `(category, middle, bridge)` and each hop 3 `(bridge2's category, final relation, bridge2)`.
    - `jbypass_three_hop.json` (36 items): depth, two families. A, number chains (22): bridge -> its number (bridge2, 1-9 so it is a single Qwen token) -> the month with that number: animal legs (spider, bee, cat, chicken, penguin), element atomic number (helium, lithium, carbon, nitrogen, oxygen), planet position (Mercury, Venus, Mars, Neptune), instrument strings (guitar, violin), sport players (basketball, baseball). B, capital chains (14): place / person / company -> its country (France, Egypt, Ireland, Thailand, Hungary, Philippines; none a train bridge) -> capital -> the river through it. One item per subject of the first bridge. Keys: the two-hop keys plus `bridge2`, `bridge2_zh`, `hop3_prompt`, `swap_to2`; `hop1_prompt` subject -> bridge, `hop2_prompt` bridge -> bridge2, `hop3_prompt` bridge2 -> answer; `subject_kind` is the subject's real kind. Name `{category}-{bridge}-{bridge2}-{relation}-{subject slug}`.
    - `jbypass_ood_two_hop.json` (99 items, v2 since 2026-12-10): domain. Two-hop items in categories absent from training, relations vetted on base M (`results/ood_set_rebuild.md`): city (landmark -> city -> river, 38), company (product -> company -> HQ city, 30), team (star player -> team -> home city, 23), sport (league -> sport -> players per side, 8). No country or person answers. Same keys and name format as `jbypass_two_hop.json`, plus an optional `bridge_aliases` (accepted hop-1 answers).
    - `jbypass_paraphrase.json` (154 items): wording. Every `test_unseen` item (not `test_seen`, whose bridges are train bridges) with its `prompt` re-rendered by `PARAPHRASES[(category, relation)]` (one second template per relation, same `Fact: ... <answer>` form); every other field unchanged, name + `-para`.
    - Tables: `CITIES` (capital cities; their rivers feed both the OOD set and the capital chains), `OOD_EXTRA_CITIES` (river cities for the OOD set only, so the three-hop set does not change), `OOD_CITIES` (both, river relation only, via `river_city`), `COMPANIES` (`company(name, products, hq)`, subject kind `named`), `TEAM_ROWS` / `TEAMS` (subject kind `player`, hop-2 phrase "the Bulls team"), `HOP1_ALIASES` ({bridge: accepted hop-1 forms}: "{city} {team}" for every team, Alphabet, Walt Disney, Hewlett, New Delhi, Golden State / New England), `SPORTS`, `INSTRUMENTS` (number chains only), `NUMBER_BRIDGES` (family A's first bridges, by category; instruments and sports are picked from `INSTRUMENTS` / `SPORTS` with `_rows(rows, *names)`), `MONTH_AT` (number -> month), `RIVER_CITIES` (`CITIES` plus Bangkok, Dublin, Manila), `IN_CAPITAL` ({subject: reason} left out of capital chains: in or tied to the capital, or answered with the capital by a base-M skip-hop probe), `NEW_ZH` (Chinese spellings of the new bridges; `ZH` = `BRIDGE_ZH` + `NEW_ZH`), `OOD_RELATIONS` / `OOD_TABLES`, `PARAPHRASES`. Row helpers: `described_by(name, descriptions, attrs, phrase, lead)`, `city(name, landmarks, country, river)`, `river_names(rivers)` (each river plus its "River X" form, unless already written with "River"), `river_city(c)`, `company(...)`, `with_aliases(items, aliases)` (adds `bridge_aliases` to items whose bridge has aliases), `sport(name, descriptions, players)` (hop-1 lead " the sport of"), `counted_animal(name, description, legs)` (`animal` with hop-1 lead " a" / " an"), `planet(name, description, position)` (hop-1 lead " the planet"). Wordings and hop-1 `lead`s are chosen so the clean base model's next words are the answer (checked with a clean `run_eval` pass); a lead never names its bridge. Bridges dropped after the base-M pilot as model-knowledge failures (Earth, Saturn, Tokyo) are listed in comments.
    - `Middle` / `MIDDLE`: the bridge -> bridge2 hop (hop-2 template, noun phrase naming bridge2 through the subject reference, bridge2's category): `legs`, `atomic_number`, `position`, `strings`, `players` (category `number`) and `capital` (category `city`); `_middle(template, category)` takes the reference from the template (`_noun_phrase`). `FINAL`: hop-3 templates, one per final relation, used for both `hop3_prompt` (`{b}` = bridge2) and the composed prompt (`{b}` = the reference): `month` = `MONTH` ("Fact: The month whose number in the calendar is {b} is", chosen by the pilot) and `river` (`OOD_RELATIONS["city"]["river"]`). `CHAIN_PLACE`: category nouns for every chain category. `Chain`: one 3-hop chain (category, first bridge, middle relation, bridge2, {final relation: answers}). `number_chains()`, `capital_chains()` (`_outside_capital(country)` drops `IN_CAPITAL` subjects), `three_hop_chains(trained, train_bridges)`: both, minus chains with a hop that breaks the rule (now Italy, Germany, Austria, Netherlands, whose capitals are river cities). `compose_chain(chain, kind, subject, relation)`: one item, hop 1 / subject reference from `KINDS[kind]`. `build_three_hop(chains)`: chain x subject x final relation (`swap_to` / `swap_to2` via `add_swaps`; `swap_to2` stays number or city).
    - `build_out_of_domain()`: `build_items(OOD_BRIDGES, OOD_TABLES)` + `add_swaps` + `with_aliases(..., HOP1_ALIASES)`. `OOD_BRIDGES`: city, company, team, sport. `OOD_RELATIONS` keeps the instrument templates for the number chains. `rephrase(item, template)`, `build_paraphrases(base_items, splits)`.
    - `validate_generalization(items, train_prompts)`: `validate` + no subject or prompt names its `bridge` / `bridge2` + no `prompt` is a train prompt. `jbypass_items()`: the two-hop items as `build_jbypass_dataset` builds them. `build_all(base_items, splits) -> {path: items}`: builds the three sets, runs `check_unseen_bridges` on all their hops and `validate_generalization` on each; `main()` writes them.
    - Rules: hand-checked facts only, disputed or ambiguous rows omitted (shared landmark names, players tied to two teams, a product's own HQ in the same city); bridges and swap targets are single Qwen tokens (checked by the tests).
  - `probe-swap.json` (90 items), `lens-eval-multihop.json` (93 items): Anthropic's two-hop sets, copied unchanged from jacobian-lens (Apache 2.0, see `data/NOTICE`).
- `vetting/`: vets candidate two-hop relations for the out-of-domain set on a model (how the v2 relations were chosen; `results/ood_set_rebuild.md` §2). Run: `python -m evaluation.vetting.run_vet --round round4`, then `python -m evaluation.vetting.show_vet results/vetting/vet_M_round4.json [-v]` (`commands.md` section 9c).
  - `relation.py` (no model code): `Relation` (key, one template per variant, rows), `Row(subject, e1, bridge, answers, hop1_answers, phrase=None)`; plain tuples in the tables are coerced to `Row`. `VARIANTS`: `two_hop` (the question), `hop1` (subject -> bridge), `hop2` (bridge -> answer), and Hopping Too Late's shortcut probes `no_r1` (r2 applied straight to the e1 noun) and `no_e1` (r2 with the subject removed: the answer prior). Template slots `{s}`/`{S}` subject, `{e}`/`{E}` e1 noun, `{b}` bridge, `{p}` the hop-2 phrase (the bridge unless the row gives one). `num(n)` (digits and word), `swaps(rows)` (each row's wrong bridge: the next different one, cyclic), `variant_prompts(rel, row)`, `build_items(rel) -> {variant: [TwoHopItem]}` (hop1 scored on the row's hop-1 answers, every other variant on its answers; names `<relation>-<row:02d>-<variant>`).
  - `vet.py`: `vet_relation(js, rel, cfg) -> records`: `runner.evaluate` on each variant's items under `cfg.vet_variant_conditions[variant]`, each record extended with `relation`, `variant`, `subject`, `text`, `answers`.
  - `summary.py` (no model, no files): a row is solved when the clean two-hop, hop-1 and hop-2 prompts are all right; clean columns are over every row, ablation columns over solved rows. `summarise(records, drop) -> [{relation, n, solved, <column>: accuracy or None}]` (rows whose subject is in `drop` left out), `format_summary(rows)`, `format_outputs(records, drop)` (every row's outputs, `-v`). Helpers `row_id`, `index_records`, `solved_rows`; `COLUMNS`, `OUTPUT_CELLS`.
  - `tables/`: the vetted rows exactly as run, one module per round, each with `RELATIONS`: `round1` (own candidates), `round2` (after review fixes and name-forcing templates), `round3` (TwoHopFact / Hopping Too Late compositions), `round3b` (founder -> company -> HQ, fixed hop 1), `round4` (the kept relations expanded; `REVIEW_DROPS`: subjects removed after review, which `show_vet` leaves out). `ROUNDS`, `load_round(name)` (raises on an unknown round).
  - `run_vet.py` (CLI): `--round`, `--only` (relation keys), `--tag` (default `M`), `--out_dir` (default `cfg.vet_out_dir`), the model flags (`--adapter`, `--config`, ...; `--limit N` = first N rows of each relation). Writes `vet_<tag>_<round>.json` (`round`, `tag`, `adapter`, `band`, `records`). `chosen_relations(relations, only, limit)` raises on an unknown key.
  - `show_vet.py` (CLI): prints the summary of one `run_vet` file, without the round's `REVIEW_DROPS` unless `--keep_dropped`; `-v` lists every row's outputs.

## Coverage of the proposal's Evaluation section
| proposal | where |
|---|---|
| exact-match two-hop accuracy under bridge ablation, synonyms count | `run_eval`, `bridge` condition, answer alias lists |
| seen-bridge and unseen-bridge test groups reported separately | `make_splits`, `--split test_seen / test_unseen` |
| compare Mexp with Mctrl, Mrand and M | `--adapter` on every script |
| M fails two-hop but passes one-hop under ablation | `hop2_prompt` rows |
| one-hop accuracy for each test item | `hop1_prompt`, `hop2_prompt`; per-item records in the output JSON |
| random ablation should not destroy performance | `random_tok`, `random_dir` |
| recompute the J-lens after training and ablate with it | `jspace.fit_lens`, then `--lens_path` |
| bridge readout at the description tokens and final token, original vs recomputed lens | `run_mechanism --extra_lens` |
| linear probe on the full activation and its non-J-space part | `run_mechanism` (probes) |
| sanity: bridge readout near zero under ablation | `run_lens_checks` and `run_mechanism`, `bridge` condition |
| sanity: perplexity on held-out text | `run_perplexity` |
| averages over seeds | each run is tagged; average the JSON outputs across seed runs |

## What the M baseline should look like if the premise holds
- `prompt`: high under `none`, low under `bridge`, high under `wrong_bridge`, `random_tok` and `random_dir`.
- `hop2_prompt`: high under every condition.
- Lens checks: the bridge is readable (pass@10 well above 0) on clean prompts, and swaps work on a good share of items.

If `bridge` barely hurts but `topk` does, removing the bridge alone isn't enough. That's a finding in itself, and the next step is to ablate more of the J-space.

## Tested
`tests/test_jspace_eval.py` runs without a model: loaders, split leakage, the dataset generator's invariants, answer matching, probe separability and subject leakage, decomposition recovery, projection, and swap math. `tests/test_evaluation_model.py` runs decoding, the condition builders (including the clamp builders with and without stats), `reference_texts`, `tokenizer_readable_items` against `readable_items`, and perplexity on a tiny random model with a synthetic lens. `tests/test_three_hop.py` covers three-hop items: loading, expected answers per hop, the readable filter, which conditions `evaluate` runs per item, and every bridge2 builder. `tests/test_selective.py` covers the selective entity ablation: the shared direction, what `bridge_shared`, `sel_<N>` and `rand_sel_<N>` remove, the protected ids, the sets file, and the output `run_selective_eval` writes. `run_selective_eval` has only been smoke-run on the real model (base M, 40 items, sizes 5 and 100, lists from a 120-item analysis run); its `none` and `bridge` outputs equal the existing baseline records for the same items.

Every script was also run end to end on Qwen3-1.7B with the prefit lens, on small item counts on an M-series Mac (`--device mps`). Smoke numbers, not results:
- Lens checks (30 items): bridge readout pass@10 is 0.77 on our dataset and 0.27 on the paper's multihop set. Bridge ablation drops it to 0.07 and 0.00. Swap success is 0.10 (1 of 10 solved). The paper reports 54% to 70% on Claude.
- run_eval (8 items), two-hop / hop2 exact match:
  - none: 1.00 / 1.00
  - bridge: 0.75 / 1.00
  - wrong_bridge, random_tok, random_dir: 1.00 / 1.00
  - topk_light: 0.62 / 0.75
  - topk_medium: 0.12 / 0.50
  - topk_heavy: 0.00 / 0.00
- run_mechanism (24 items), inside the band: the bridge readout drops from 0.88 to 0.00 under ablation. Probe accuracy is near chance in early layers and about 0.88 at layer 24 (chance 0.33).
