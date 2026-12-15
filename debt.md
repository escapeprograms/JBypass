# Technical debt

Debt that spans several files. Single-spot debt stays as `# TODO(debt): ...` in the code.
Mark each affected spot with `# TODO(debt-NNN)` using the entry's number.
Before starting a task, check whether any entry's "Fix when" matches it.

## Template

```
## NNN: <short title>
- Where: <files / functions marked TODO(debt-NNN)>
- What: <the shortcut taken and why>
- Cost: <what it makes harder or wrong>
- Fix: <the intended fix>
- Fix when: <the task or trigger that should pay it off>
- Added: <YYYY-MM-DD>
```

## Entries

## 001: jlens tokenises prompts on its own
- Where: `jspace/loading.py` (`lens_view`), `jspace/readout.py` (`_unpadded_mask`), `jspace/fit_lens.py` (`main`), `evaluation/mechanism.py` (`question_start`), all marked `TODO(debt-001)`.
- What: `lens.apply` and `jlens.fit` encode prompts with jlens's own `HFLensModel.encode` (special tokens on, and `from_hf`'s `force_bos` may set `tokenizer.add_bos_token`), not with `model.inference.encode` (no special tokens). We mirror its encoding to build the all-ones mask for interventions and to index positions. For Qwen the two are equal (no BOS token; `tests/test_jspace_model.py` checks it).
- Cost: for a tokenizer that adds a BOS token, jlens's sequences gain one leading token: positions from `question_start` and builders that use our `Encoded` would no longer line up with jlens's readout, and `skip_first` would count the BOS.
- Fix: run lens readouts on our own `Encoded` (call the residual capture and `lens.transport` / `unembed` ourselves) or pass `force_bos=False` and add the BOS in `model.inference.encode` consistently. The building blocks for the first option now exist: `model.inference.forward_residuals` + `jspace.readout.residual_logits`, used by `viz/slice.py`.
- Fix when: a profile is added for a model whose tokenizer adds a BOS token.
- Added: 2026-11-15

## 002: two config styles
- Where: `model/config.py` (`load_run_config`), `evaluation/config.py` (`EvalConfig`), `finetune/config.py` (`FinetuneConfig`), `viz/run_app.py` (`build_context`), `blog/run_export_viewer.py` (`main`), all marked `TODO(debt-002)`.
- What: run, model and J-space settings are YAML (`configs/`; J-space overrides in run.yaml's optional `jspace:` section, read by `jspace.jspace_config`); eval and fine-tune settings (`EvalConfig`, `FinetuneConfig`) are still dataclass defaults built in code.
- Cost: a run cannot vary eval settings (conditions, seeds, readout_k, datasets, out_dir default) or fine-tune settings (dataset, split) without editing code, and those settings are not recorded in the run's file.
- Fix: add `eval:` / `finetune:` sections to run.yaml, kept raw in `RunConfig` like `jspace`, and build the configs with `eval_config(run)` / `finetune_config(run)` in `jspace_config`'s style; pass them down instead of `EvalConfig()` / `FinetuneConfig()`.
- Fix when: a run needs to vary eval or fine-tune settings without editing code.
- Added: 2026-11-15 (J-space half paid off 2026-11-16)

## 003: three-hop items are a second bridge bolted onto TwoHopItem
- Where: `evaluation/data_loading.py` (`TwoHopItem.bridge2` / `swap_to2` / `hop3_prompt`), `evaluation/conditions.py` (`BRIDGE2_CONDITIONS`), `evaluation/runner.py` (`_bridge_answers`), `evaluation/config.py` (`EvalConfig.bridge2_conditions`), all marked `TODO(debt-003)`.
- What: depth 3 is supported by one extra set of fields (`bridge2`, `swap_to2`, `bridge2_zh`, `hop3_prompt`), a separate registry of builders aimed at bridge2 / both bridges, and a hand-written "hop k answers bridge k" map, so every old consumer (which reads `item.bridge`) works unchanged.
- Cost: a fourth hop needs `bridge3`, `swap_to3`, `hop4_prompt`, another condition registry and config tuple, and another `_bridge_answers` entry; the viewer (`viz/catalog.py`, `EvalConfig.conditions`), `run_mechanism` (readout and probes track `item.bridge` only) and `run_readout_stats` (excludes only `item.bridge`'s tokens) ignore bridge2.
- Fix: `TwoHopItem.bridges: tuple[str, ...]` (and `swaps`, `bridges_zh`, `hop_prompts`), with `bridge` a property for `bridges[0]`; condition builders parameterised by bridge index (`bridge@k`, `bridges@all`), generated from the item's depth; `field_answers` from `hop_prompts[k] -> bridges[k]`.
- Fix when: a dataset with more than two bridges per item, or the viewer / mechanism analysis needs to target bridge2.
- Added: 2026-12-06
