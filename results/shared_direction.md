# The shared direction: plain bridge ablation is incomplete

The bridge ablation used in every experiment so far (`bridge`: project the bridge's J-lens vectors out of the residual stream) leaves usable bridge information behind. Word tokens' J-lens vectors share a common direction. Removing that direction together with the bridge takes two-hop accuracy on `test_unseen` much lower, in all three models:

| Model | `bridge` | `bridge` + shared direction | Drop |
|---|---|---|---|
| Base M | 0.28 | 0.10 | 0.18 |
| Mctrl | 0.33 | 0.18 | 0.16 |
| Exp 2 (Mclamp) | 0.66 | 0.45 | 0.21 |

Removing the shared direction alone costs almost nothing (M 1.00 to 0.94, Mctrl and Exp 2 no change). The drop appears only when it is removed together with the bridge. Exp 2 keeps a large lead over Mctrl (0.27, against 0.33 under plain `bridge`).

Consequences:

- **Every `bridge` number reported so far overstates how much of the bridge was removed.** That covers `unseen_bridges.md`, `generalization.md` and `refit_lens.md`. They are upper bounds on accuracy without the bridge.
- **Exp 2's bypass survives the fuller ablation**, so it is not an artefact of the incomplete one.
- **A size-matched control made of word tokens is not neutral.** Random word tokens carry the shared direction. Removing them with the bridge partly completes the bridge ablation, so they look harmful for a reason unrelated to which tokens were picked (§4).

The finding came out of the selective entity study (`selective_entity.md` §2), where the random-token control broke prompts that neither the bridge nor the random tokens broke alone. This file collects the evidence in one place.

Setup: base model qwen3-1.7b, the prefit lens for every model, ablation band = layers 11–26, dataset `jbypass`, all 154 `test_unseen` items of `results/splits_expanded.json` (148 country, 2 element, 2 US state, 1 animal, 1 person), exact match, one seed. Run on 2026-12-11.

| Model | Adapter |
|---|---|
| Base M | none |
| Mctrl | `runs/mctrl` (fine-tuned with no ablation) |
| Exp 2 (Mclamp) | `runs/mclamp` (fine-tuned under `bridge_clamp`, clamp_z = 0.5) |

## 1. How a direction is removed

Nothing is set to zero in the weights, and no token is deleted from the input. At each band layer and every token position, the residual vector `h` loses its component along the removed directions:

```
h  <-  h - Q Q^T h        Q = orthonormal basis (QR) of the removed vectors
```

Afterwards `h` has zero inner product with every removed vector, so the J-lens reads each of those concepts as 0. Everything in `h` perpendicular to them is left alone. Several directions are removed in one joint projection, not one after another (`ProjectOut`, `jspace/interventions.py`). The edit applies on every forward pass, including each generated token.

- **`bridge`** removes the J-lens vectors of the bridge's single-token spellings (with and without a leading space; original, lower and capitalized case; `token_variants`).
- **`bridge` + shared** adds one more vector per band layer, the shared direction, to the same projection.

## 2. The shared direction

The *shared direction* at a band layer is the mean J-lens vector of 2000 random word tokens (space-prefixed, alphabetic, at least 4 letters). Two draws by the same recipe are used: seed 123 for `bridge` + shared and the §4 controls (`check.py`), and seed 0, the selective sweep's own draw, for the shared-direction-alone rows (`shared_only.py`).

Word tokens' lens vectors are far from independent:

- At layer 19, the 2000 sampled tokens have a median cosine of **0.41** with their own mean vector.
- The mean vector is 0.4 times as long as a typical token vector, which would be near 0 if the vectors pointed in unrelated directions.
- The `test_unseen` bridges' own vectors have a cosine of **0.28** with it on average (0.19 to 0.38 depending on the layer).

So each bridge vector can be written as a part along the shared direction plus a part specific to that bridge.

## 3. Results

All 154 `test_unseen` items. `prompt` = the two-hop question; `hop2_prompt` = the second hop with the bridge named in the prompt.

| Row | Condition | M | Mctrl | Exp 2 |
|---|---|---|---|---|
| `prompt` | `none` | 1.00 | 0.97 | 0.90 |
| `prompt` | shared direction alone | 0.94 | 0.97 | 0.90 |
| `prompt` | `bridge` | 0.28 | 0.33 | 0.66 |
| `prompt` | **`bridge` + shared** | **0.10** | **0.18** | **0.45** |
| `hop2_prompt` | `none` | 1.00 | 0.99 | 0.99 |
| `hop2_prompt` | shared direction alone | 0.99 | 0.99 | 0.99 |
| `hop2_prompt` | `bridge` | 0.17 | 0.29 | 0.60 |
| `hop2_prompt` | **`bridge` + shared** | **0.05** | **0.16** | **0.31** |

The next-token metric (first answer token correct) is within 0.01 of every number here.

**Item by item, two-hop `prompt`, from `bridge` to `bridge` + shared:**

| Model | Right under `bridge` | Lost | Gained | Right under `bridge` + shared | Kept of those right under `bridge` |
|---|---|---|---|---|---|
| M | 43 | 27 | 0 | 16 | 0.37 |
| Mctrl | 51 | 26 | 2 | 27 | 0.53 |
| Exp 2 | 101 | 32 | 0 | 69 | 0.68 |

- The effect is one-directional: 85 items lost across the three models, 2 gained.
- Exp 2 keeps the largest share of what it answered under plain `bridge`. Less of its bypass depends on what the shared direction leaves behind.
- All surviving items are countries in every model; the six non-country items are already wrong under plain `bridge`.
- **Shared direction alone:** it costs M 10 of 154 two-hop items and Mctrl and Exp 2 none. It cannot carry bridge identity by itself, because it is the same vector for every token.

## 4. Controls: is it the shared direction, or any extra removal?

Each row removes the bridge plus what the row names, two-hop `prompt`. The 5 random tokens are the same per item in every row.

| Removed with the bridge | M | Mctrl | Exp 2 | Mean drop from `bridge` |
|---|---|---|---|---|
| nothing (plain `bridge`) | 0.28 | 0.33 | 0.66 | |
| the shared direction | 0.10 | 0.18 | 0.45 | 0.18 |
| 5 random word tokens | 0.14 | 0.22 | 0.55 | 0.12 |
| the same 5 tokens, shared part projected out of each | 0.27 | 0.34 | 0.58 | 0.03 |
| 1 random Gaussian direction | 0.27 | 0.34 | 0.64 | 0.01 |
| 5 random Gaussian directions | 0.28 | 0.31 | 0.64 | 0.01 |

The decision rule was fixed before the run: the shared direction is the cause if stripping it from the random tokens removes more than half of their cost. It removes about three quarters of it (0.12 to 0.03). Random directions that are not token vectors cost nothing. So:

- **Extra dimensions are not the problem.** Gaussian directions of the same count are harmless.
- **Random word tokens hurt through the shared part they carry.** Five of them already recover a good part of the full shared-direction effect.
- **Exp 2 alone is sensitive to the stripped tokens**: 0.66 to 0.58 (15 items lost, 3 gained), against no change for M and Mctrl. That fits the selective entity study's finding that Exp 2 spreads bridge information over other tokens. One seed; this is a small effect.

`hop2_prompt` moves the same way in every row (`check_<model>.json`).

## 5. Why the bridge alone leaves something behind

A reading that fits the tables, not a measured mechanism.

Write the bridge's lens vector as `v = α·s + β·f`, with `s` the unit shared direction, `f` the unit bridge-specific part perpendicular to it, and `α ≈ 0.28` (the cosine above). Take the residual's part in that plane as `h = a·s + b·f`, where `b` changes with the bridge and `a` is generic.

- **Plain `bridge`** removes only the direction `v`. What is left in the plane is `h - (h·v)v`, which lies along the direction perpendicular to `v`. That direction is not perpendicular to `f`. Its `f` component is `α²·b - αβ·a`, which still depends on `b`, so a later layer can still tell bridges apart.
- **The shared direction alone** removes `s` and leaves `b·f` untouched. The bridge is fully readable, which is why it costs nothing alone.
- **Both together** remove the whole plane, and `b` is gone from it.

Two caveats on this account:

- **It predicts a small leftover.** With `α ≈ 0.28` the surviving `f` signal is about `α² ≈ 8%` of the original in this linear picture. The models evidently use it (removing it costs Exp 2 0.21), but nothing here shows that this is the only route by which the leftover accuracy survives.
- **The leftover was not measured.** The direct test is to read the residual along `f` (the bridge vector minus its shared part) under plain `bridge`, and check that it still separates bridges and that it is zero under `bridge` + shared.

## 6. What this changes

- **Earlier numbers.** `unseen_bridges.md`, `generalization.md` and `refit_lens.md` report `bridge` and `bridge_clamp` with the plain ablation. They were not rerun with the shared direction. Read their `bridge` columns as upper bounds.
- **Exp 2's lead holds.** Through the prefit lens on `test_unseen`, Exp 2 leads Mctrl by 0.27 under `bridge` + shared (0.45 against 0.18), against 0.33 under plain `bridge`.
- **Controls made of word tokens.** Any ablation of extra tokens must be compared with a size-matched control removed *together with* the shared direction, otherwise the control partly finishes the bridge ablation. The selective entity sweep does this: every `sel_<N>` and `rand_sel_<N>` condition includes the shared direction, and `bridge_shared` is its N = 0 (`selective_entity.md` §4; on Exp 2's 135-item subset `bridge_shared` gives 0.47 / 0.32, consistent with the table above).
- **Training.** Exp 1 (zero ablation), Exp 2 (clamp) and Exp 3 (clamp, layers 8–26) were all trained under ablations of the bridge alone. Training under the bridge plus the shared direction is untested.

## 7. Limits and open items

- **One draw of the shared direction per row** (2000 tokens; seed 123 for `bridge` + shared), one eval seed, 154 items. The seed-0 draw gives a consistent `bridge_shared` on Exp 2's 135-item subset (§6). One accuracy near 0.3 on 154 items has a standard error of about 0.04.
- **Prefit lens only.** Not run through the refit lenses (`refit_lens.md`).
- **`test_unseen` only.** Not run on the out-of-domain or paraphrase sets (`generalization.md`), or on `test_seen`.
- **Nearly all countries.** 148 of the 154 items are countries.
- **Not in the standard eval pipeline.** The results come from a one-off script; `evaluation.run_eval` has no `bridge_shared` condition, so the viewer and `show_table` do not show them. Only the selective sweep (`evaluation/selective.py`) has `bridge_shared`, for the items with a selective list.
- **Mechanism unmeasured** (§5).
- **Not tested:** whether a better estimate of the shared part (for example the top few principal components of word-token lens vectors, or the mean over a different token set) removes more.

## Reproduce

Run from the repo root with the repo on `PYTHONPATH`, one model at a time (each needs the whole GPU).

```powershell
# bridge, bridge + shared, and the §4 controls
python results/selective/shared_direction_check/check.py -            results/selective/shared_direction_check/check_M.json
python results/selective/shared_direction_check/check.py runs/mctrl   results/selective/shared_direction_check/check_mctrl.json
python results/selective/shared_direction_check/check.py runs/mclamp  results/selective/shared_direction_check/check_exp2.json
# none and the shared direction alone
python results/selective/shared_direction_check/shared_only.py -           results/selective/shared_direction_check/shared_only_M.json
python results/selective/shared_direction_check/shared_only.py runs/mctrl  results/selective/shared_direction_check/shared_only_mctrl.json
python results/selective/shared_direction_check/shared_only.py runs/mclamp results/selective/shared_direction_check/shared_only_exp2.json
```

| Section | Files (under `results/selective/shared_direction_check/`) |
|---|---|
| §3, §4 | `check_<model>.json`: conditions `bridge`, `b+mean` (bridge + shared), `b+tok5`, `b+tok5_nosh`, `b+dir1`, `b+dir5`; fields `prompt`, `hop2_prompt` |
| §3 | `shared_only_<model>.json`: conditions `none`, `shared_only` |

The two scripts are diagnostics kept next to their outputs, not repo code. The result files are gitignored.
