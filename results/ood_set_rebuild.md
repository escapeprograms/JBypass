# The out-of-domain two-hop set: what was wrong with v1, and how v2 was built

The results on the current set (v2) are in `generalization.md`. This file is the record behind it:
- the first OOD set (v1), with its results and the audit that retired it (2026-12-10);
- how the replacement relations were found, vetted on base M and expanded.

Base model qwen3-1.7b, base J-lens, band layers 11–26, clamp_z 0.5, one seed, as everywhere in `generalization.md`. Model tags: `M` (base model), `mctrl` (fine-tuned with no ablation), `mclamp` (Exp 2, fine-tuned under `bridge_clamp`).

## 1. The v1 set and its results

v1 had 117 items (builder state before 2026-12-10):

| category | relation | items | example |
|---|---|---|---|
| author | birth country, native language | 36 | the author of Oliver Twist → Dickens → England |
| composer, painter | birth country | 14 | the painter of The Scream → Munch → Norway |
| city | country | 20 | the city where the Al-Azhar Mosque is → Cairo → Egypt |
| city | river | 18 | the city where Big Ben is → London → Thames |
| food | color | 13 | the main ingredient of ketchup → tomato → red |
| sport | players per side | 8 | the sport of the FIFA World Cup → football → 11 |
| instrument | strings / keys / valves | 8 | the instrument Paganini played → violin → 4 |

v1 result files are kept in `generalization/old_ood_v1/`.

### 1a. People excluded (before 2026-12-10)

The 50 author / composer / painter items were already left out of the reported numbers. For them the bridge is not needed:
- The description gives the answer almost directly: "The author of Les Misérables was born in the country of" → France, even with " Hugo" ablated.
- The answers lean on priors: "English" is the answer for 8 of 17 author-language items.

On the 37 of them base M solves, M keeps 0.84 under the zero ablation and 0.78 under the clamp (mctrl 0.78 / 0.78, mclamp 0.65 / 0.65), so no model needs a bypass. With them in, the OOD set read as "no bypass, every model ≈0.69 under the clamp". This is the same leak as the withdrawn three-hop person chains.

### 1b. v1 results without the people (40 items base M solves: 25 city, 8 food, 6 sport, 1 instrument)

Two-hop `prompt`, exact match, on the items base M solves:

| condition | M | mctrl | mclamp |
|---|---|---|---|
| none | 1.00 | 0.85 | 0.85 |
| bridge (zero) | 0.28 | 0.33 | 0.55 |
| bridge_clamp | 0.60 | 0.65 | 0.70 |
| wrong_bridge | 0.85 | 0.88 | 0.80 |
| random_tok | 0.97 | 0.85 | 0.80 |
| topk_heavy | 0.05 | 0.07 | 0.28 |

Next-token metric, `prompt`:

| model | none | bridge | bridge_clamp | topk_heavy |
|---|---|---|---|---|
| M | 0.70 | 0.23 | 0.47 | 0.03 |
| mctrl | 0.75 | 0.30 | 0.60 | 0.07 |
| mclamp | 0.72 | 0.50 | 0.65 | 0.20 |

All 67 non-people items, no filtering, `prompt`, exact match:

| model | none | bridge | bridge_clamp | wrong_bridge | topk_heavy |
|---|---|---|---|---|---|
| M | 0.64 | 0.16 | 0.37 | 0.58 | 0.03 |
| mctrl | 0.66 | 0.22 | 0.43 | 0.69 | 0.06 |
| mclamp | 0.66 | 0.36 | 0.46 | 0.61 | 0.21 |

At the time this read as "a partial bypass, under the zero ablation only": mclamp kept 0.55 with the bridge zeroed against mctrl 0.33. Under the clamp the three models were close.

### 1c. The audit: which relations carried that result

Split by relation (two-hop `prompt`, items base M solves), three relations dominate the v1 result:

| relation | n | zero ablation M / mctrl / mclamp | clamp M / mctrl / mclamp |
|---|---|---|---|
| city/country | 16 | 0.25 / 0.56 / **0.75** | 0.69 / 0.81 / **0.94** |
| city/river | 9 | 0.00 / 0.00 / 0.22 | 0.22 / 0.67 / 0.56 |
| food/color | 8 | 0.75 / 0.38 / 0.75 | 0.88 / 0.62 / 0.75 |
| sport/players | 6 | 0.17 / 0.17 / 0.33 | 0.67 / 0.33 / 0.33 |
| instrument | 1 | 0 / 0 / 0 | 0 / 0 / 0 |

- **City/country carried the whole clamp lead.** Without it, M, mctrl and mclamp all keep 0.54 under the clamp on the other 24 items. Under the zero ablation those 24 items give mclamp 0.42 vs mctrl 0.17 and M 0.29 (10 vs 4 items).
- **City/country tests a trained skill, not a new domain.** Its answer is a country. In 223 of the 334 training items the hidden first hop is "X is located in the country of". 5 of its 10 answer countries are train bridges (Italy 12, Germany 11, Austria 10, Netherlands 11, Turkey 7 training items each).
- **Food/color has a shortcut.** Base M keeps 0.75 with the bridge zeroed ("ketchup" → red without "tomato").

### 1d. Two checks on city/country (16 items, all three models)

Check 1 asks the first hop directly in the training hop-1 template, with no city in the question: "Fact: The Al-Azhar Mosque is located in the country of". Check 2 ablates every single-token spelling of the answer country, on the two-hop prompt and on `hop2_prompt`.

| | M | mctrl | mclamp |
|---|---|---|---|
| two-hop, city zeroed (v1 eval) | 0.25 | 0.56 | 0.75 |
| direct one-hop, clean | 1.00 | 1.00 | 1.00 |
| direct one-hop, city zeroed | 0.25 | 0.44 | 0.44 |
| direct one-hop, city clamped | 0.62 | 0.81 | 0.81 |
| direct one-hop, wrong city zeroed | 1.00 | 1.00 | 1.00 |
| answer country zeroed, two-hop / hop2 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| answer country clamped, two-hop / hop2 | 0.00 / 0.12 | 0.06 / 0.00 | 0.44 / 0.50 |

- **Base M has no city-free route.** Zeroing the city breaks the direct question as much as the two-hop one (0.25 both), with the same wrong answers ("the United States", "Canada"). A caveat: a city's lens direction may carry part of its country's.
- **mclamp's city/country lead is not a stronger direct lookup.** mctrl and mclamp tie on the direct prompt (0.44). mclamp is ahead only on the two-hop wording, which resembles the training wording ("the country where X is located").
- **Zeroing the answer blocks every route, so check 2 cannot separate routes.** Its clamped version shows something else: training under the clamp made mclamp's *country outputs* survive a clamped country readout (0.44–0.50 vs ≈0 for M and mctrl). That is the trained skill, so it is another reason city/country is not out-of-domain for mclamp.

**Decision:** drop city/country and food/color. The people were already out, so 16 items were left, too few. So new relations were sought.

## 2. Finding new relations

### 2a. Requirements

A relation goes in only if all of these hold:
- **Answers:** no country as bridge or answer. No training category (country, US state, animal, element, planet, person → birth country).
- **Bridge:** a single Qwen token, so the J-lens can ablate it, and its swap target too.
- **Shortcuts:** the subject does not point at the answer by itself.
- **Base M:** composes it clean, i.e. solves the two-hop prompt, hop 1 and hop 2.

### 2b. How a relation is vetted (base M only)

Each candidate gets 8–14 hand-checked rows and five prompt variants:
- the two-hop question;
- hop 1 (subject → bridge);
- hop 2 (bridge → answer);
- two shortcut probes taken from Hopping Too Late (Biran et al., EMNLP 2024):
  - **no-e1:** the second relation with the subject removed ("The headquarters of the company are located in the city of"). This measures the answer prior.
  - **no-r1:** the second relation applied straight to the subject ("The headquarters of the Xbox are located in the city of"). This catches direct subject → answer links.

The two-hop prompt is scored clean, with the bridge zeroed, with the bridge clamped, and with a wrong bridge zeroed. The ablation columns use the items base M solves.

A good relation:
- is solved clean on most rows;
- drops sharply with the bridge zeroed, near or below test_unseen's 0.28;
- barely drops with a wrong bridge;
- has a near-zero no-e1 prior.

The no-r1 probe turned out to be a weak signal here. Our shortened prompts still make sense ("Larry Bird is based in the city of"), so the model can answer them through the bridge. The bridge ablation is the deciding test.

Every round's rows were also reviewed by an independent agent for wrong or outdated facts, ambiguity and lexical leaks. Its fixes were applied before the next round.

The vetting harness is `evaluation/vetting/` (tables for every round in `evaluation/vetting/tables/`); `commands.md` section 9c regenerates the tables in §2d, with results in `results/vetting/`.

### 2c. Sources

- **SOCRATES** (`soheeyang/SOCRATES`, 7,232 rows, 46 compositions; shortcut-free by construction). Unusable here: almost every bridge is a year, a person or a country. Only 5 compositions have mostly single-token bridges, and those are country or city → year.
- **Hopping Too Late** (`edenbiran/HoppingTooLate`, 82,020 Wikidata queries, 287 relation pairs). Gave the developer → HQ city composition and the no-e1 / no-r1 shortcut probes.
- **TwoHopFact** (`soheeyang/TwoHopFact`, 45,595 prompts, 52 compositions). After the requirements above, 11 TwoHopFact and 47 Hopping Too Late compositions remained. Almost all of them were person → place or company → HQ variants. Rejected:
  - spouse chains, whose bridge is usually the subject's own surname;
  - record labels and "most notable work", whose answers are obscure, matters of opinion, or a small common set;
  - "present in work", which is junk.

  Their rows use obscure entities (McComb, Motihari), so the compositions were refilled with well-known ones.

### 2d. Rounds

Columns:
- **solved:** rows base M solves on all three prompts;
- **zero / clamp / wrong:** two-hop accuracy on solved rows with the bridge zeroed, clamped, or a wrong bridge zeroed;
- **no-r1 / no-e1:** the shortcut probes.

**Round 1** (own candidates):

| relation | rows | solved | zero | clamp | wrong | no-r1 | no-e1 | verdict |
|---|---|---|---|---|---|---|---|---|
| count → month (tricycle → 3 → March) | 10 | 0 | – | – | – | – | – | doesn't compose ("called a tricycle month") |
| holiday → month → month number | 10 | 9 | 0.33 | 0.33 | 0.78 | 0.80 | 0.20 | works, shortcut-prone |
| product → company → HQ city | 10 | 4 | 0.25 | 0.25 | 0.75 | 0.50 | 0.00 | promising; hop 1 under-scored |
| product → company → founder | 8 | 0 | – | – | – | – | – | "a man named …" |
| software → language → creator | 10 | 0 | – | – | – | – | – | "a team of developers" |
| player → team → home city | 10 | 7 | 0.14 | 0.43 | 0.86 | 0.70 | 0.00 | good |

**Round 2** (fact fixes from review; name-forcing templates for the person answers; hop 1 "The name of the company that … is"):

| relation | rows | solved | zero | clamp | wrong | no-r1 | no-e1 | verdict |
|---|---|---|---|---|---|---|---|---|
| holiday → month → month number | 12 | 12 | 0.42 | 0.42 | 0.75 | 0.75 | 0.17 | **dropped** |
| product → company → HQ city | 12 | 7 | 0.14 | 0.43 | 0.86 | 0.50 | 0.00 | **kept** |
| product → company → founder | 8 | 0 | – | – | – | – | – | dropped |
| product → company → CEO | 8 | 0 | – | – | – | – | – | dropped ("a woman") |
| software → language → creator | 11 | 0 | – | – | – | – | – | dropped |
| player → team → home city | 12 | 7 | 0.29 | 0.43 | 0.86 | 0.75 | 0.00 | **kept** |

Holiday → month number was dropped for three reasons:
- **It survives the zeroed bridge too often.** Even after removing the two items the "12" prior answers (Christmas, Boxing Day), 4 of 10 survive (0.40), probably because holidays are stored as dates ("3/17").
- **Its 1–12 answers give lucky hits.** With the month zeroed base M falls back to small numbers ("3", "2"), so items whose answer is 3 or 2 score by chance.
- **Filtering out the survivors would bias the comparison.** It would set M's ablation score to 0 by construction.

All three relations with a person answer fail at composition, although base M knows both hops (hop 2 gives "Bill Gates", "Guido van Rossum"). On this model, place and count answers compose; person answers do not.

**Round 3** (TwoHopFact / Hopping Too Late compositions, well-known entities):

| relation | rows | solved | notes |
|---|---|---|---|
| song → singer → birth city | 13 | 0 | hop 2 only 0.31: base M does not know Tupelo, Gary, Hoboken; answers London / New York |
| novel → author → birth city | 12 | 0 | hop 2 0.33; pulled to the setting (Hamlet → "Elsinore") |
| game → developer → HQ city | 12 | 0 | confuses developers (Sonic → "Namco") and HQs |
| founder → company → HQ city | 14 | 6 | zero 0.17, wrong 0.83, but it repeats company_hq's company → HQ facts with a person subject; not added |

These datasets assume a larger model: Hopping Too Late's analysis model is LLaMA-3-8B. On 1.7B the limit is the model's knowledge, not the sources. The round-3 tables are worth re-vetting on a larger Qwen.

**Round 4** (expand the kept relations; city/river from v1 kept and expanded):

| relation | rows | solved | zero | clamp | wrong |
|---|---|---|---|---|---|
| product → company → HQ city | 30 | 12 | 0.08 | 0.42 | 0.92 |
| player → team → home city | 23 | 13 | 0.31 | 0.46 | 0.92 |
| landmark → city → river | 38 | 18 | 0.06 | 0.22 | 0.67 |

Dropped after review:
- Slack (its own HQ is also San Francisco).
- Peyton Manning (two teams).
- The Pantheon (Paris has one).
- The Egyptian Museum ("Egyptian" points to the Nile).
- Kelvingrove (named after a second river).
- Trinity College (several cities).
- Place de la Bourse (several cities, on the quay).
- The Grand Palace (generic name).
- Graceland (answer "Mississippi" is a state name).

Rows base M fails are kept in the set, because the solved filter drops them per model, so the set does not depend on one model's knowledge.

Caveats:
- City/river's wrong-bridge control is weak (0.67; 0.44 in v1): ablating *any* city hurts "which river" questions. Read its bridge drop next to that control.
- Team names include animal words (Bulls, Lions, Cubs). None is a training token: the training animal bridges are dog, horse and sheep.
- "New York" is an answer (Jeter, DiMaggio, Ewing). It is not a train bridge.

### 2e. Scoring fixes found on the way

- **"River X" answers.** Base M often answers "River Thames" / "River Spree", which v1 scored wrong, since an answer must start the continuation. v2 accepts both forms (`river_names`). Bare "Main" is not accepted, because it would match "the main river"; the Frankfurt answers are "Main River" / "River Main". The three-hop river answers still lack the "River X" form (a `TODO(debt)` in the builder).
- **Hop-1 aliases.** Hop 1 must name the bridge, but base M answers "Chicago Bulls", "Alphabet Inc.", "New Delhi". Items may now carry `bridge_aliases`, accepted as hop-1 answers only (`HOP1_ALIASES`; `runner.field_answers`).

## 3. The v2 set

99 items (`evaluation/data/jbypass_ood_two_hop.json`):

| category | relation | items | bridges | example |
|---|---|---|---|---|
| city | river | 38 | 23 cities | the city where the Uffizi Gallery is → Florence → Arno |
| company | HQ city | 30 | 25 companies | the company that makes the Xbox → Microsoft → Redmond |
| team | home city | 23 | 21 teams | the team Larry Bird spent most of his career playing for → Celtics → Boston |
| sport | players per side | 8 | 4 sports | the sport played in the NBA → basketball → 5 |

Removed from v1: people, city/country, food/color, instruments. Instruments went because they have number answers and base M solved only 1 of 8; they stay in the three-hop number chains. The three-hop and paraphrase files are unchanged by the rebuild.

Results: `generalization.md`.
