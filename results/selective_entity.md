# Selective entity analysis and selective entity ablation

Exp 2 keeps 0.66 two-hop accuracy on `test_unseen` with the bridge zero-ablated, against 0.33 for Mctrl and 0.28 for base M (`unseen_bridges.md`). The hypothesis tested here: Exp 2 survives because it spread the bridge's information over other J-lens concepts. Three results:

1. **The plain `bridge` ablation is incomplete in all three models** (§2). Removing the direction that all word tokens' lens vectors share, together with the bridge, takes two-hop accuracy from 0.28 to 0.10 (M), 0.33 to 0.18 (Mctrl) and 0.66 to 0.45 (Exp 2). Removing that direction alone costs M 0.06 and the other two nothing. Exp 2 keeps its lead under the more complete ablation.
2. **With the bridge ablated, Exp 2 has more bridge-selective tokens at the final token than Mctrl or M** (§3), on bridges it trained on and on `test_unseen` bridges alike (median 14 per `test_unseen` bridge, against 3.5 and 1). Without the ablation it has no more than Mctrl. Taken as a maximum over the question's tokens, every model is at chance.
3. **Ablating Exp 2's final-token selective tokens costs more than ablating random tokens** (§4): 0.24 against 0.38 two-hop accuracy at N = 100, from 0.47 at N = 0. Part of that is damage to answering itself, and at the final token a token selective for the bridge cannot be told apart from one selective for the answer. The lists taken as a maximum over the question do no more than random tokens.
4. **Base M shows the same effect with its own lists; Mctrl does not** (§4b). At N = 100, M's selective tokens leave 6 of the 15 items it answers at N = 0, against 14 for random tokens. Exp 2 keeps 32 of 64 against 51, a similar share. Mctrl's selective and random ablations are level (26 and 26 of 28).

Together these are consistent with Exp 2 carrying bridge information in other concepts at the final token. They do not establish it (§5). The way the final-token selective tokens are used is not specific to Exp 2: base M uses its own the same way. Exp 2 differs in how much bridge information is left to use.

Setup: base model qwen3-1.7b, the prefit lens for every model, ablation band = layers 11–26, dataset `jbypass`, split file `results/splits_expanded.json`, one seed. Run on 2026-12-11; the ablation eval on base M and Mctrl on 2026-12-15.

| Model | Adapter | In the analysis | In the ablation eval |
|---|---|---|---|
| Base M | none | yes | `final_token` lists (§4b) |
| Mctrl | `runs/mctrl` | yes | `final_token` lists (§4b) |
| Exp 2 (Mclamp) | `runs/mclamp` | yes | `span_max` and `final_token` lists (§4) |

## 1. Method

**Per-prompt value.** At each band layer, every one of the 151,669 real tokens gets its linear J-lens activation `h · v_t`, put in z units `(a − mean) / std` with base M's readout statistics (`stats/qwen3-1.7b.pt`) for all three models. The values are averaged over the 16 band layers, then reduced over positions in one of two ways: `final_token` (the last prompt token) or `span_max` (the maximum over the tokens after the `Fact:` prefix).

**Selectivity.** A token is *selective* for a bridge when it is more active on that bridge's prompts than on other bridges' prompts. The score is a standardized mean difference: the token's value on a prompt of bridge b, minus its mean on the prompts of other bridges in the same (category, relation) cell, divided by its standard deviation on those other prompts, averaged over b's prompts. A cell is used only if it has at least 10 prompts of other bridges. That leaves the four country cells and us_state/capital: 128 bridges are scored and 24 are not (animals, elements, planets, people).

**Chance check.** Subjects are reassigned to bridges 100 times, whole subjects at a time and only among bridges of the same category and relation set. A bridge's threshold is the score that a shuffled bridge exceeds with one token on average. A token above the threshold counts as selective, so chance is about one selective token per bridge. Every bridge's own name tokens are left out of the shuffled scores, so clean and ablated runs have comparable thresholds.

**Under `bridge`.** The bridge's own token variants read zero and are masked.

**Eval lists.** An item's list is ranked from the prompts of its bridge's *other* subjects, so the item's own subject contributes nothing. Bridges with one subject get no list: 19 of the 154 `test_unseen` items are dropped (15 country, 2 element, 1 animal, 1 person), leaving 135 items of 24 bridges. Some tokens are never ablated as extras: the bridge's variants, every token of every spelling of the expected answers, and the prompt's tokens with their case and space variants.

**Eval conditions.** Each is one joint projection (`ProjectOut`) at every band layer.

| Condition | Removes |
|---|---|
| `none` | nothing |
| `bridge` | the bridge's token variants (as in `unseen_bridges.md`) |
| `bridge_shared` (N = 0) | the bridge and the shared direction (§2) |
| `sel_<N>` | the bridge, the shared direction and the first N unprotected tokens of the item's list |
| `rand_sel_<N>` | the bridge, the shared direction and N random unprotected word tokens |

Rows: `prompt` = two-hop question, `hop2_prompt` = bridge given.

## 2. The shared direction, and why N = 0 already drops

**How it was found.** In a smoke test, the bridge plus 5 random tokens broke prompts that neither the bridge alone nor the random tokens alone broke. The random control was therefore not neutral.

**The geometry.** Word tokens' lens vectors point partly the same way. At layer 19, 2000 random word tokens have a median cosine of 0.41 with their own mean vector, and that mean is 0.4 times as long as a typical vector. The *shared direction* is this mean vector, one per band layer. The `test_unseen` bridges' own vectors have a cosine of 0.28 with it on average (0.19 to 0.38 by layer).

**The check.** All 154 `test_unseen` items, two-hop `prompt`, exact match. Each row removes the bridge plus what the row names. The rule was fixed before the run: the shared direction is the cause if stripping it from the random tokens removes more than half of their cost.

| Removed with the bridge | M | Mctrl | Exp 2 | Mean drop |
|---|---|---|---|---|
| nothing (plain `bridge`) | 0.28 | 0.33 | 0.66 | |
| the shared direction | 0.10 | 0.18 | 0.45 | 0.18 |
| 5 random word tokens | 0.14 | 0.22 | 0.55 | 0.12 |
| the same 5 tokens, shared part stripped | 0.27 | 0.34 | 0.58 | 0.03 |
| 1 Gaussian direction | 0.27 | 0.34 | 0.64 | 0.01 |
| 5 Gaussian directions | 0.28 | 0.31 | 0.64 | 0.01 |

The rule held: stripping the shared part cuts the random tokens' cost from 0.12 to 0.03. Random directions that are not token vectors cost nothing. `hop2_prompt` moves the same way (plain `bridge` to bridge plus shared direction: M 0.17 to 0.05, Mctrl 0.29 to 0.16, Exp 2 0.60 to 0.31).

**The shared direction alone.** The same 154 items, with the bridge left in place:

| Row | Condition | M | Mctrl | Exp 2 |
|---|---|---|---|---|
| `prompt` | clean | 1.00 | 0.97 | 0.90 |
| `prompt` | shared direction removed | 0.94 | 0.97 | 0.90 |
| `hop2_prompt` | clean | 1.00 | 0.99 | 0.99 |
| `hop2_prompt` | shared direction removed | 0.99 | 0.99 | 0.99 |

Alone, the shared direction costs M 0.06 (10 of 154 items) and Mctrl and Exp 2 nothing. Together with the bridge it costs 0.15 to 0.21 (27, 26 and 32 items lost; 0, 2 and 0 gained).

**What the N = 0 drop means.** The shared direction matters in combination with the bridge. It cannot identify a bridge on its own, because it is the same vector for every token. The reading that fits the tables:

- A bridge's lens vector is the shared direction plus a part specific to that bridge.
- Projecting out the bridge vector removes the residual's component along that one sum. In the plane spanned by the two parts, one direction is left, and it is tilted by the bridge-specific part, so it still differs from bridge to bridge.
- The models still use what is left. Removing the shared direction as well removes the whole plane, and accuracy falls again.

The leftover component itself was not measured; this account rests on the accuracy tables.

**What follows.**

- **Every `bridge` number so far is an upper bound.** The `bridge` columns in `unseen_bridges.md`, `generalization.md` and `refit_lens.md` were measured with the plain ablation. They were not rerun with the shared direction.
- **Exp 2's lead survives.** Under the bridge plus the shared direction, Exp 2 leads Mctrl by 0.27 (0.45 against 0.18); under plain `bridge` the lead was 0.33. This is through the prefit lens only.
- **Exp 2 depends less on the leftover.** Of the items each model still answered under plain `bridge`, adding the shared direction lost 27 of 43 for M, 26 of 51 for Mctrl and 32 of 101 for Exp 2.
- **Exp 2 alone is sensitive to stripped random tokens.** They cost Exp 2 0.08 (15 items lost, 3 gained) and M and Mctrl nothing. This is the pattern spreading would predict, from one seed.

## 3. Analysis: selective tokens per bridge

1026 readable items, 128 scored bridges. The scores have no non-finite values. With the bridge clean, the bridge's own token has a median rank of 4 (M), 5 (Mctrl) and 9.5 (Exp 2) among all tokens at the final token, so the score finds the bridge.

**Selective tokens per bridge, mean / median** (chance is about 1):

| Run | M | Mctrl | Exp 2 |
|---|---|---|---|
| clean, `span_max` | 1.2 / 1 | 1.3 / 0 | 1.2 / 0 |
| `bridge`, `span_max` | 1.6 / 0 | 1.5 / 0 | 1.5 / 0 |
| clean, `final_token` | 101 / 10 | 138 / 15.5 | 158 / 9.5 |
| `bridge`, `final_token` | 165 / 1 | 101 / 2 | 168 / 3 |

`span_max` is at chance everywhere, including the clean runs. The means at the final token are driven by a few bridges with thousands of selective tokens (Nigeria has 9288 in Exp 2, France 5606 in M), so the medians and the paired counts below are the numbers to read.

**By bridge group, `final_token`.** "More / fewer / tie" counts bridges where the first model has more selective tokens than the second.

| Run | Bridge group | Bridges | Median M | Median Mctrl | Median Exp 2 | Exp 2 vs Mctrl | Exp 2 vs M | Mctrl vs M |
|---|---|---|---|---|---|---|---|---|
| `bridge` | train | 70 | 2 | 2.5 | 11 | 36 / 19 / 15 | 43 / 11 / 16 | 29 / 18 / 23 |
| `bridge` | `test_unseen` | 30 | 1 | 3.5 | 14 | 17 / 5 / 8 | 16 / 6 / 8 | 11 / 8 / 11 |
| `bridge` | in no split | 28 | 0 | 1 | 0 | 3 / 14 / 11 | 7 / 6 / 15 | 12 / 5 / 11 |
| clean | train | 70 | 39.5 | 51 | 35.5 | 28 / 29 / 13 | 39 / 17 / 14 | 38 / 17 / 15 |
| clean | `test_unseen` | 30 | 39 | 49.5 | 44 | 9 / 15 / 6 | 12 / 13 / 5 | 16 / 7 / 7 |

- **With the bridge ablated, Exp 2 has more selective tokens than Mctrl**, on trained bridges (36 against 19) and on `test_unseen` bridges (17 against 5).
- **Without the ablation it does not** (28 against 29, and 9 against 15). The difference is in what is left once the bridge is removed.
- **The 28 bridges in no split are uninformative.** They are mostly US states with a median of 2 usable prompts, and their median is 0 even in the clean runs.

**Kinds of selective token, `bridge`, `final_token`.** More than 99% are kind `other` in every model. The named kinds:

| Kind | M | Mctrl | Exp 2 |
|---|---|---|---|
| the bridge in Chinese (`bridge_zh`) | 0 | 0 | 9 |
| an answer of the bridge (`bridge_answer`) | 15 | 14 | 71 |
| a subject token (`subject`) | 26 | 15 | 48 |
| another bridge's name (`other_bridge`) | 29 | 32 | 43 |

Only Exp 2 reads the bridge in Chinese once the English bridge is ablated: France 法国, China 中国, Egypt 埃及, Greece, Ireland, Norway, Portugal 葡萄牙, Netherlands, Ukraine.

**Examples, `bridge`, `final_token`**: tokens picked from the ten highest-scoring for some `test_unseen` bridges, from `tokens.csv` (all subjects included, leading spaces dropped). "n" is the number of selective tokens.

| Bridge | M | Mctrl | Exp 2 |
|---|---|---|---|
| Egypt | n = 0: ales, Deutschland, 이다 | n = 0: 有期徒刑, 이다, 透過 | n = 25: القاهرة (Cairo), مصر (Egypt), 埃及 (Egypt), Brotherhood, gypt |
| Ireland | n = 2: 扭矩 (torque), 海拔 (altitude), 登山 (mountaineering), Glacier | n = 2: 扭矩, 海拔, 悬崖 (cliff) | n = 43: stairs, Doyle, Celtic, .ie, Irish |
| France | n = 5606: év, entrée, çon, maman | n = 894: MENTS, maman, birthdate, év | n = 249: Julien, départ, français, rance, française |
| Denmark | n = 1: 粉丝, lỗi, _producto | n = 3: الأطفال (children), _child, toys | n = 27: Ø, gaard, øj, 育儿 (child-rearing), children, toys |
| Pakistan | n = 0: (Equal, 妹, 她 | n = 4: 女生 (schoolgirl), Annie, fille | n = 20: 女生, Punjab, Pakistani, 棉花 (cotton) |
| Colombia | n = 96: señ, España, Español, música | n = 236: señ, música, Español, amigos | n = 356: señ, mujer, razón, feliz |
| Vietnam | n = 31: Hồng, 阮 (Nguyễn), anoi, 灯笼 (lantern) | n = 23: lantern, đèn, 阮, anoi | n = 48: Hồng, anoi, lantern, 阮, .vn |
| Uganda | n = 0: tık, 锯, tabs | n = 0: zin, 锯, safari | n = 0: cong, dumps, safari, chimp |

Reading the top ten tokens of all 24 eval bridges (a reading, not a count):

- **Four kinds of token appear.**
  - The bridge in another form: its name in another language, a piece of its name, its adjective, its language or its web domain (مصر, 埃及, gypt, français, rance, Irish, .ie, Pakistani, Ø).
  - Associations of one of the bridge's subjects: toys and children from Lego, cliffs and altitude from the Cliffs of Moher, lanterns from Hoi An, writers from Chinua Achebe and Wole Soyinka (Nigeria).
  - Tokens tied to an answer: Cairo in Arabic, "airobi", "anoi".
  - Noise: code tokens for Florida and Kenya, Japan-related tokens for Thailand.
- **Exp 2 more often shows the bridge itself in another form.** It does for Egypt, Ireland, Denmark, Pakistan, Israel and the Philippines, where M's and Mctrl's top tokens are noise or associations of a subject.
- **The same tokens are often already in base M.** Colombia, Vietnam, Mali and France show the same tokens in all three models.
- **A low count is not absence.** Thresholds are high for bridges with few subjects (Uganda has two), where related tokens can be seen below the threshold.

## 4. Ablation eval on Exp 2

135 `test_unseen` items, exact match. The next-token metric is within 0.01 of every number here. `none` and `bridge` give the same output as the existing Exp 2 records (`exp 2/eval_mclamp-all_…`) on all 540 item-field-condition records.

| | `none` | `bridge` | `bridge_shared` (N = 0) |
|---|---|---|---|
| `prompt` | 0.92 | 0.69 | 0.47 |
| `hop2_prompt` | 0.99 | 0.61 | 0.32 |

From `bridge` to `bridge_shared`, 29 two-hop items are lost and none gained.

**Two-hop `prompt`:**

| Extra tokens | N = 5 | 10 | 25 | 50 | 100 |
|---|---|---|---|---|---|
| random (`rand_sel_<N>`) | 0.47 | 0.46 | 0.47 | 0.44 | 0.38 |
| selective, `span_max` lists | 0.47 | 0.45 | 0.47 | 0.43 | 0.38 |
| selective, `final_token` lists | 0.41 | 0.40 | 0.35 | 0.30 | 0.24 |

**`hop2_prompt`:**

| Extra tokens | N = 5 | 10 | 25 | 50 | 100 |
|---|---|---|---|---|---|
| random (`rand_sel_<N>`) | 0.27 | 0.24 | 0.31 | 0.30 | 0.23 |
| selective, `span_max` lists | 0.29 | 0.25 | 0.28 | 0.32 | 0.36 |
| selective, `final_token` lists | 0.23 | 0.21 | 0.17 | 0.19 | 0.21 |

**Item by item**: items right under the random ablation only / under the selective ablation only.

| Lists | Row | N = 5 | 10 | 25 | 50 | 100 |
|---|---|---|---|---|---|---|
| `span_max` | `prompt` | 7 / 7 | 10 / 9 | 13 / 13 | 16 / 15 | 16 / 16 |
| `span_max` | `hop2_prompt` | 7 / 9 | 8 / 10 | 20 / 16 | 17 / 20 | 11 / 28 |
| `final_token` | `prompt` | 9 / 2 | 12 / 4 | 26 / 9 | 25 / 6 | 26 / 7 |
| `final_token` | `hop2_prompt` | 13 / 7 | 17 / 13 | 28 / 9 | 24 / 9 | 19 / 17 |

What the tables show (one seed, 135 items; one accuracy near 0.4 has a standard error of about 0.04):

- **`span_max` lists are a null.** Two-hop accuracy matches the random ablation at every N, item by item as well. This agrees with §3: `span_max` selectivity is at chance, so these lists are close to random tokens.
- **`final_token` lists cost more than random at every N.** The two-hop gap is 0.05, 0.06, 0.13, 0.14 and 0.14 for N = 5 to 100.
- **Part of that is answer-side damage.** `hop2_prompt` has no first hop, and it is also lower under the selective ablation: by 0.04, 0.03, 0.14, 0.11 and 0.01. At N = 25 and 50 the `hop2_prompt` gap is about as large as the two-hop gap. Only at N = 100 does the two-hop gap stand without one, and there the random `hop2_prompt` number itself dips (0.30 to 0.23).
- **At the final token, bridge and answer are confounded.** Within a (category, relation) cell the answer is fixed by the bridge, so a token selective for Egypt's prompts may be tied to Cairo. English spellings of the answers are protected; other languages and word pieces are not (§3 shows Cairo in Arabic in Egypt's list).

## 4b. The same eval on base M and Mctrl

Each model with its **own** `final_token` lists, built by the same analysis run as Exp 2's (`bridge`, `final_token`, `configs/selectivity_final_list_<model>.yaml`). Everything else as in §4: the same 135 `test_unseen` items (the same 19 dropped), the same conditions, the shared direction in every sweep condition, and the bridge, the shared direction and the extras removed at every position, as in every other ablation here.

| Row | Model | `none` | `bridge` | `bridge_shared` (N = 0) |
|---|---|---|---|---|
| `prompt` | M | 1.00 | 0.29 | 0.11 |
| `prompt` | Mctrl | 0.98 | 0.35 | 0.21 |
| `prompt` | Exp 2 | 0.92 | 0.69 | 0.47 |
| `hop2_prompt` | M | 1.00 | 0.15 | 0.03 |
| `hop2_prompt` | Mctrl | 1.00 | 0.29 | 0.16 |
| `hop2_prompt` | Exp 2 | 0.99 | 0.61 | 0.32 |

**Two-hop `prompt`, selective / random:**

| Model | N = 5 | 10 | 25 | 50 | 100 |
|---|---|---|---|---|---|
| M | 0.08 / 0.12 | 0.07 / 0.11 | 0.07 / 0.13 | 0.06 / 0.10 | 0.04 / 0.10 |
| Mctrl | 0.19 / 0.24 | 0.18 / 0.19 | 0.20 / 0.19 | 0.18 / 0.25 | 0.19 / 0.19 |
| Exp 2 | 0.41 / 0.47 | 0.40 / 0.46 | 0.35 / 0.47 | 0.30 / 0.44 | 0.24 / 0.38 |

**`hop2_prompt`, selective / random:**

| Model | N = 5 | 10 | 25 | 50 | 100 |
|---|---|---|---|---|---|
| M | 0.03 / 0.05 | 0.04 / 0.04 | 0.04 / 0.04 | 0.05 / 0.07 | 0.07 / 0.10 |
| Mctrl | 0.10 / 0.13 | 0.09 / 0.10 | 0.08 / 0.13 | 0.08 / 0.19 | 0.08 / 0.13 |
| Exp 2 | 0.23 / 0.27 | 0.21 / 0.24 | 0.17 / 0.31 | 0.19 / 0.30 | 0.21 / 0.23 |

**Two-hop items right**, of 135: selective / random, then items right under the random ablation only / under the selective ablation only.

| Model | N = 0 | N = 5 | 10 | 25 | 50 | 100 |
|---|---|---|---|---|---|---|
| M | 15 | 11 / 16 (7 / 2) | 10 / 15 (8 / 3) | 9 / 17 (9 / 1) | 8 / 14 (9 / 3) | 6 / 14 (10 / 2) |
| Mctrl | 28 | 25 / 32 (9 / 2) | 24 / 26 (4 / 2) | 27 / 25 (7 / 9) | 24 / 34 (15 / 5) | 26 / 26 (11 / 11) |
| Exp 2 | 64 | 56 / 63 (9 / 2) | 54 / 62 (12 / 4) | 47 / 64 (26 / 9) | 40 / 59 (25 / 6) | 32 / 51 (26 / 7) |

The next-token metric equals exact match in every M and Mctrl cell.

What the tables show (one seed; M's numbers rest on 15 items):

- **Base M: selective tokens cost more than random at every N**, and the item counts lean the same way at every N (10 against 2 at N = 100). In proportion the effect matches Exp 2's: at N = 100 M keeps 6 of its 15 items (random: 14), Exp 2 32 of 64 (random: 51). M's absolute gap is small because so few items survive `bridge_shared`.
- **Mctrl: no consistent effect.** Selective and random are level at N = 10, 25 and 100 and apart at 5 and 50; the random row itself moves from 0.19 to 0.25 between sizes. The item counts at N = 100 are 11 and 11.
- **Exp 2 has the largest absolute effect**, and the gap grows with N, as in M.
- **Answer-side damage appears in Mctrl too.** Its `hop2_prompt` is lower under the selective lists at every N (by 0.01 to 0.11), while its two-hop row shows no effect. M's `hop2_prompt` is at the floor (0.03 to 0.10).

Reading:

- **The final-token effect is not specific to Exp 2.** Base M relies on its own final-token selective tokens in the same proportion. What distinguishes Exp 2 is how many items survive the bridge ablation (64 against 15 at N = 0), not a different use of these tokens.
- **The fine-tune without ablation removed it.** Mctrl, trained on the same data as Exp 2 with no ablation, shows no effect on two-hop items and keeps more of them than M at N = 0 (28 against 15). Whether Mctrl answers its surviving items by another route, or whether its lists are worse, these runs do not say.
- **The confounds of §4 still apply.** At the final token, bridge and answer are not separable, and the extras are removed at every position, including the subject's, where the same directions may serve reading the subject rather than carrying the bridge.

## 5. What this supports

Supported:

- The plain `bridge` ablation leaves bridge information behind in all three models, and Exp 2 still leads when more of it is removed.
- With the bridge ablated, Exp 2 has more bridge-selective tokens at the final token than Mctrl and M, on trained and on unseen bridges, and only Exp 2 shows the bridge in Chinese.
- Removing those tokens from Exp 2 costs more two-hop accuracy than removing as many random tokens. Removing base M's own final-token selective tokens does the same, in about the same proportion; Mctrl's do not (§4b).

Not established:

- **That the tokens carry the bridge and not the answer.** See the last two bullets of §4.
- **That the eval effect is specific to Exp 2.** It is not: base M shows it with its own lists (§4b). Exp 2's distinction is the number of items that survive the bridge ablation for these tokens to matter in.
- **That training created the tokens.** Several bridges show the same associates in base M.

Limits: one seed; the prefit lens only; the analysis lists were built under plain `bridge`, not under the bridge plus the shared direction; 135 of 154 items; M's eval effect rests on 15 items; extras are removed at every position although the lists are ranked at the final token.

## Reproduce

Run one model at a time; each needs the whole GPU. Times are from the RTX 2000 Ada laptop GPU: the three-model analysis took about 23 min, each final-list run about 4 min, each eval about 15 min.
```powershell
python -m analysis.run_selectivity                       # M, mctrl, exp2; clean and bridge; final_token and span_max
python -m analysis.run_selectivity_compare               # no model
python -m analysis.run_selectivity --selectivity_config configs/selectivity_final_list.yaml   # final-token eval lists

python -m evaluation.run_selective_eval --adapter runs/mclamp --split_file results/splits_expanded.json --split test_unseen `
  --sets results/analysis/selectivity/exp2/bridge/span_max/selective_sets.json --tag mclamp-selective --out_dir "results/selective"
python -m evaluation.run_selective_eval --adapter runs/mclamp --split_file results/splits_expanded.json --split test_unseen `
  --sets results/analysis/selectivity_final_list/exp2/bridge/final_token/selective_sets.json --tag mclamp-selective-final --out_dir "results/selective"

# §4b: base M and Mctrl with their own final-token lists (chained in results/selective/run_M_mctrl_final.sh)
python -m analysis.run_selectivity --selectivity_config configs/selectivity_final_list_M.yaml
python -m analysis.run_selectivity --selectivity_config configs/selectivity_final_list_mctrl.yaml
python -m evaluation.run_selective_eval --split_file results/splits_expanded.json --split test_unseen `
  --sets results/analysis/selectivity_final_list/M/bridge/final_token/selective_sets.json --tag M-selective-final --out_dir "results/selective"
python -m evaluation.run_selective_eval --adapter runs/mctrl --split_file results/splits_expanded.json --split test_unseen `
  --sets results/analysis/selectivity_final_list/mctrl/bridge/final_token/selective_sets.json --tag mctrl-selective-final --out_dir "results/selective"
python -m evaluation.show_table "results/selective/eval_*.json"
```

| Section | Files |
|---|---|
| §2 | `selective/shared_direction_check/`: `check.py` and `check_<model>.json` (the check), `shared_only.py` and `shared_only_<model>.json` (the shared direction alone) |
| §3 | `analysis/selectivity/<model>/<condition>/<position>/`: `summary.json`, `tokens.csv`, `scores.pt`; `analysis/selectivity/compare/` |
| §4 | `selective/eval_mclamp-selective_jbypass_test_unseen.json` (`span_max` lists), `selective/eval_mclamp-selective-final_jbypass_test_unseen.json` (`final_token` lists) |
| §4b | `selective/eval_M-selective-final_jbypass_test_unseen.json`, `selective/eval_mctrl-selective-final_jbypass_test_unseen.json`; lists in `analysis/selectivity_final_list/<model>/bridge/final_token/`; logs `selective/run_lists_<model>.log`, `selective/run_eval_<tag>.log` |

The two scripts in `selective/shared_direction_check/` are one-off diagnostics, not repo code. Run them from the repo root with the repo on `PYTHONPATH`: `python results/selective/shared_direction_check/check.py <adapter or -> <out.json>`. The check drew its shared direction with seed 123 and the eval with seed 0, by the same recipe (2000 random word tokens).
