# Method review

**Status, end of 2026-11-14:** findings 1 (citation-derived additions only), 2 (re-read and thresholds; not multi-value), 3, 4 (interim band), 5 (screening only), 6, 7, 8, 11 and 12 were acted on the same day; see `docs/HANDOFF.md` §0 for what changed and what is still open. The evidence below describes the pipeline before those changes.

Written 2026-11-14. A critical review of gap detection, the prior-work check, the likelihood-still-open figure and the coverage estimate, read as a thesis examiner would read them. Nothing in the pipeline was changed.

Every claim below is backed by the maps in `data/store.json`, mostly the battery state-of-health map (`battery-state-of-health-dgux`: 548 papers, 277 relevant, 226 on the map, 22 unstudied combinations, 10 checked). Section 6 says how each number was produced.

## 1. Summary

The pipeline's structure is sound: a map, structured matching and exact quotes are the right design. The numbers it currently reports are not defensible, for four connected reasons:

1. **The map sees about a quarter of the field, and the coverage figure cannot see why.** On the battery map the searches found 27% of the in-window, on-topic papers that the map's own papers cite five times or more. Half of the misses were returned by a search and then dropped because OpenAlex has no abstract for them.
2. **Most empty cells are what a small sample produces by chance.** With the same papers and dimensions made statistically independent, the battery map still shows 14 empty cells on average; it has 22. Some reported gaps are contradicted by papers already on the map.
3. **The prior-work check misses work that states both ideas in its title**, because it depends on the extractor assigning both values, and it also closes gaps on papers that do not fit.
4. **The likelihood figure is one number per map, not per gap**, and its inputs are contradicted by the system's own results.

The prior-work check is still the part that makes the output credible: it closed 17 of 34 checked gaps across the four maps. The fixes below mostly make the map and the check agree about what they have read.

## 2. Ranked findings

Effort: S = under half a day, M = one to two days, L = three days or more.

| # | Finding | Part | Severity | Effort to fix |
| --- | --- | --- | --- | --- |
| 1 | The harvest misses most of the field's core papers; papers without an abstract are outside the coverage estimate | d, a | Critical | M |
| 2 | Empty cells are mostly sampling noise and unstated values, including gaps contradicted by papers on the map | a | Critical | M |
| 3 | The prior-work check misses papers that plainly cover both ideas | b | Critical | M |
| 4 | The likelihood figure is constant within a map and its inputs are inconsistent with the results | c | High | M |
| 5 | Gaps are closed by papers that do not fit the combination | b | High | S–M |
| 6 | The 40% rule is measured on the wrong papers and on single dimensions, not pairs | a | High | S |
| 7 | Chapman's interval understates the uncertainty; the estimate is not conservative | d | High | S (wording), M (estimator) |
| 8 | "Partly open" can rest on one common word, and counts the same as "open" | b, c | Medium | S |
| 9 | Some dimension values are not research directions; the plausibility filter rarely acts | a | Medium | S–M |
| 10 | The detector score does not separate closed from open gaps; the factorization term adds little | a | Medium | S |
| 11 | No minimum map size: 48 papers produced 57 gaps | a | Medium | S |
| 12 | Counts shown as grounds understate the map | a | Low | S |

Suggested order if time is short: 6, 8, 11, 12 (small, remove visible errors), then 2 and 3 together (they share one fix), then 1, then 4 and 7 once the gold set and the first backtest give numbers to calibrate against.

## 3. Findings in detail

### 1. The harvest misses most of the field's core papers (Critical)

**Evidence.** Take every work that at least five relevant papers on the battery map cite. 543 such works exist; 230 are in the map's window (2018–2025) and on topic by title. The two searches found 62 of them (27%); citation following added 3. Of the 165 missed:

- 78 were returned by a search and dropped because OpenAlex holds no abstract for them,
- 68 were never returned by any search,
- 19 were returned with an abstract only by later prior-work searches.

Missed papers include "Data-driven prediction of battery cycle life before capacity degradation" (2019, cited by 60 map papers), "A novel Gaussian process regression model for state-of-health estimation of lithium-ion battery using charging curve" (2018, cited by 47), "Towards a smarter battery management system: A critical review on battery state of health monitoring methods" (2018, cited by 38) and "Synchronous estimation of state of health and remaining useful lifetime for lithium-ion battery using the incremental capacity and artificial neural networks" (2019, cited by 21). The last one fills the gap "Incremental capacity or differential voltage × Remaining useful life coupling", which the map reported as unstudied.

This list favours well-cited papers, which are the easiest to find, so 27% is an optimistic figure for the whole field. The map reports 37%. Among papers that do have an abstract the figure is at most 62 of 152 (41%).

**Why it matters.** Every later number inherits this. An empty cell on a map of a quarter of the field is weak evidence. The coverage estimate counts only papers with abstracts, so the largest loss (Elsevier journals, which dominate this field) is invisible to it.

**Fix.**
- Place abstract-less papers on the map from their titles where the title states a value (titles such as "… using incremental capacity analysis and Gaussian process regression" state two), marked as title-only. The Semantic Scholar key (HANDOFF §4.3) recovers the rest.
- Follow citations more widely: add any in-window work cited by five or more relevant papers. This list is already in the stored data (`referencedWorks`) and costs about ten OpenAlex requests.
- Report this recall figure next to, or instead of, the two-search estimate (see finding 7).

**Effort.** M.

### 2. Empty cells are mostly sampling noise and unstated values (Critical)

**Evidence.**

*Chance alone produces most of them.* Shuffling each dimension's values among the papers that have one (same totals, same missing values, dimensions made independent) gives 14.3 empty cells on the battery map on average (10–18 in 90% of runs). The map has 22. For the hallucination map the figures are 10.2 by chance against 11 observed: that map's empty cells are indistinguishable from noise. 13 of the battery map's 22 gaps sit in cells where fewer than one paper would be expected even if the dimensions were unrelated, so their emptiness says nothing.

*The map refutes its own gaps when it grows.* Detecting gaps on a random 37% of the battery map's papers (the map's own claimed share of the field) and then looking at the remaining papers: 63% of the top ten gaps are already filled by the held-out papers. At a 50% split it is 50%. The live result agrees: 5 of the 10 checked gaps were closed, and 2 more should have been (finding 3).

*Unstated is treated as absent.* A cell is counted over papers that state both dimensions. On the battery map that is 77 of 277 relevant papers (28%) for "Input signals × Evaluation setting", the pair that produced the top-ranked gap. The other 72% are not evidence of absence, yet the gap text says "No paper in the map combines …".

*Gaps contradicted by papers on the map.* "Hybrid physics-informed × Remaining useful life coupling" was reported as a gap. The map already holds, as hybrid physics-informed papers with no estimation target assigned:
- "A Hybrid WOA-DeepONet Framework for Data-Driven and Physics-Guided SOH/RUL Estimation in Lithium-Ion Batteries" (2025)
- "Li-Ion Battery State of Health Estimation and Remaining Useful Life Prediction Through a Model-Data-Fusion Method" (2020), whose abstract says "This article proposes a model-data-fusion method for battery state-of-health estimation and remaining useful life prediction."

*One value per dimension hides combinations.* A paper that estimates both state of health and remaining useful life gets one target. "A 0.2 V Window Feature-Driven Cascaded Machine Learning Pipeline for Joint State of Health and Remaining Useful Life Est…" is on the map under incremental capacity with target "Multi-state joint estimation", so it does not count toward "Incremental capacity × Remaining useful life coupling", which was reported as a gap.

**Fix.**
- Before a cell becomes a gap, re-read the map papers that hold one of its values and lack the other dimension, asking the extractor only about the missing value (a few calls per gap, on text already stored). A cell any of them fills is not a gap.
- Allow more than one value per dimension per paper.
- Report only cells that are unlikely to be empty by chance: keep a cell when its chance-expected count is at least 3 (probability of an empty cell under 5%), or run the shuffle test and keep cells emptier than 95% of shuffles. On the battery map this keeps 3 of 22, which is the honest number.
- Reword the claim to what is known: "None of the N papers that state both … combine them."

**Effort.** M (re-read and threshold S; multi-value facets M because the types, map counts and UI change).

### 3. The prior-work check misses papers that plainly cover both ideas (Critical)

A gap closes only when the extractor assigns both values to a candidate. When the extractor leaves one out, a paper that states both ideas in its title counts as "partly open" or not at all.

**Evidence.**

- "Hybrid physics-informed × Remaining useful life coupling" → partly open. Nine candidates were marked as covering one side only, among them "A physics-informed CNN-LSTM for state-of-health reconstruction and remaining-useful-life prediction of lithium-ion batteries" (2026), "Accurate and efficient remaining useful life prediction of batteries enabled by physics-informed machine learning" (2024), "A generic physics-informed machine learning framework for battery remaining useful life prediction using small early-stage lifecycle data" (2025) and "A cycle-aware and physics-informed framework for battery remaining useful life prediction" (2025). The extractor assigned no estimation target to any of the nine, probably because the value is worded "Remaining useful life coupling" and the papers say "prediction".
- "Deep learning × Internal resistance or power" → partly open. Candidates include "Estimation of SoH and internal resistances of Lithium ion battery based on LSTM network" (2023) and "State of Health Estimation for Lithium-Ion Batteries with Deep Learning Approach and Direct Current Internal Resistance" (2024). The explanation shown to the user contradicts the verdict: "it applies deep learning (LSTM) to estimate battery state of health, and it also estimates internal resistance, but the stated relation is that it studies one of the two ideas…".
- "Model-based × Charging curve features" → still open, the map's only open gap. All 15 candidates are data-driven or deep-learning papers on charging curves. Candidates are ranked by word overlap with the value labels, and "Model-based" reduces to the single word "model", which nearly every abstract contains, so the ranking cannot prefer model-based work. The harvest also missed "Online state-of-health estimation for lithium-ion batteries using constant-voltage charging current analysis" (2018, cited by 17 map papers) and "A single particle model with chemical/mechanical degradation physics for lithium ion battery State of Health (SOH) estimation" (2018, cited by 16). I have not read their abstracts, so I do not claim they close the gap; the point is that the check never looked at this kind of paper.

So of the five battery gaps not closed, at least two are wrong and the one "open" verdict is untested. The check's real miss rate on this map is far above what the likelihood formula assumes.

**Fix.**
- Second look: for every candidate that matches one value, ask the extractor a direct yes/no question about the other value with a required exact quote ("Does this paper predict remaining useful life? Quote the sentence."). The verdict stays structured and quote-backed; only the question becomes specific. This is the same re-read as in finding 2.
- Rank candidates with the meaning-based search score or query rank instead of label-word overlap, and keep more than 15 when many match one side.
- Add the citation-derived list from finding 1 to the candidate pool.
- Measure the miss rate: plant known closing papers (the 14 closers found on the battery map) and count how many the check recovers when run fresh. That number is the detection rate the likelihood formula needs (finding 4).

**Effort.** M.

### 4. The likelihood figure is constant within a map and inconsistent with the results (High)

The formula (1 − π) / ((1 − π) + π(1 − c·r)) is correct Bayes for "nothing found by a check that detects existing work with probability c·r, when work exists with prior probability π". The problem is the inputs.

**Evidence.**

- *One value per map.* π, c and r are the same for every gap on a map, so every checked, unclosed gap gets the same figure: 59.2% for all five on the battery map, 61.4% for all seven on the hallucination map, 75.2% on the federated-learning map. It cannot rank gaps, and a calibration plot of it will have one point per map.
- *"Partly open" equals "open".* The gap with nine near-closing papers (finding 3) shows 59.2%, the same as the gap with none.
- *The inputs contradict the outcomes.* If work exists with probability π = 0.5 and the check detects it with probability c·r = 0.31, about 16% of checked gaps should close. 50% closed on the battery map. Matching that needs π = 1.6, which is impossible. For the other maps the implied π is 0.81, 0.75 and 6.1. Either the check is far more sensitive than c·r or π is far above 0.5; in both cases the displayed figure is wrong.
- *c is the wrong quantity.* It is the two-search coverage of the map harvest. The check runs different, targeted searches with no lower year bound, so its detection rate is a different number and needs its own measurement.
- *r is assumed and of the wrong kind.* 0.85 is a default (no gold set yet). Closing a gap needs both values extracted correctly on the closing paper, so the relevant quantity is the recall on both values jointly. In finding 3 that recall was 0 of 9 for one value.
- *Closed is fixed at 3%.* False closes exist (finding 5) and are not accounted for.
- Minor: `confidence.py` falls back to an extraction value of 0.5 while the setting's default is 0.85.

**Fix.** Keep the formula's form, change what goes in, and make it per gap:

1. Start from the cell itself. With e the chance-expected count of the cell (already computed) and π₀ the share of combinations that are truly unstudied, P(truly empty | empty on the map) = π₀ / (π₀ + (1 − π₀)·exp(−e)). A cell where 4.6 papers were expected and none found is stronger evidence than one where 0.3 were expected.
2. Update with the check: multiply the "work exists" branch by (1 − s) when nothing was found, where s is the measured detection rate from the planted-paper test in finding 3. For "partly open", use a lower s-adjusted value or a separate measured rate; it must not equal "open".
3. Estimate π₀ from the first backtest (the share of predicted gaps not filled within the horizon) and replace the 3% for closed gaps with the measured false-close rate.
4. Until those measurements exist, show a band ("likely", "uncertain", "unlikely") instead of a percentage. A two-digit percentage built on three assumed inputs claims more than is known.

**Effort.** M. Step 4 is S and removes the indefensible claim immediately. The web mirror in `generate.ts` must change in the same commit.

### 5. Gaps are closed by papers that do not fit (High)

**Evidence.**

- "Incremental capacity or differential voltage × Simulation only" → already studied, by Roux (2021). The evidence quote for the setting is "Simulation of a Li-ion battery under dynamic, high-current applications, and accelerated cyclic ageing of a Li-ion battery took place in Siemens Simcenter Amesim." The same abstract describes ageing experiments on a real cell, so the work is not simulation-only.
- "Model-based × Real-world or field data" → already studied, by Mikhak-Beyranvand et al. (2026). One sentence supplies both values: "The dynamic model employed is an Equivalent Circuit Model (ECM) of a lithium-ion battery, with estimations conducted using real-world driving data (Federal Urban Driving Schedule, FUDS)." FUDS is a standard laboratory drive cycle, not field data. The second closer is a thesis whose model-based quote describes its state-of-charge estimator, not the state-of-health part.
- Candidates are never screened for relevance to the topic, unlike map papers. "Data-Driven Approaches for State-of-Charge Estimation in Battery Electric Vehicles…" (a state-of-charge paper) was matched against a state-of-health gap.
- One paper is enough to close, and the deciding paper is chosen by citation count.

**Fix.** Screen candidates with the map's relevance check before matching. Require that the two values are supported by the paper's stated contribution: ask for one quote per value and reject a close when a value's quote describes background or related work. Show "closed by 1 paper" differently from "closed by 5". Use the measured false-close rate in the likelihood (finding 4).

**Effort.** S for screening and the count, M for the contribution check.

### 6. The 40% rule is measured on the wrong papers and on single dimensions (High)

**Evidence.**

- The share is computed over papers already on the map, and being on the map requires two stated values. On the federated-learning map there are two dimensions, so every mapped paper states both by construction: both dimensions show 100%. Over the relevant papers they are 78% and 70%, and the pair is jointly stated in 59%. The rule can never fire on a two-dimension map.
- On the battery map the three dimensions that pass at 60–64% are stated in 51–55% of relevant papers.
- The damage is per pair, not per dimension. Two dimensions at 60% and 64% give a pair stated jointly in 34% of mapped papers (28% of relevant), below the 40% the rule intends, and that pair produced the top-ranked gap, which was then closed.
- The rule does remove the worst case: "Model Scale" (17%) and "Chemistry or cell type" (24%) are excluded. It is a cliff, though: a dimension at 41% counts fully.

**Fix.** Compute the share over relevant papers. Apply the threshold to the pair's joint share, and state the pair's share in the gap's grounds. Replace the cliff with the re-read in finding 2, which directly asks the unstated papers.

**Effort.** S.

### 7. Chapman's interval understates the uncertainty, and the estimate is not conservative (High)

**Evidence.**

- *Papers are not equally findable.* On the battery map, splitting relevant papers at the median citation count (45): among the less cited, the searches share 5 of 140 papers and coverage is estimated at 23%; among the more cited they share 22 of 131 and coverage is 50%. Pooled, Chapman reports 37% with an interval of 28–52%. Estimating the two halves separately and adding gives 32%. On the hallucination map the same split moves the estimate from 44% to 26%, outside its own interval (34–61%).
- *Direction of the bias.* HANDOFF §2 says the figure "leans conservative". It does not. When some papers are easier for both searches to find (well cited, well indexed, central to the topic), the overlap is inflated, the population is underestimated and coverage is overestimated. The citation-list check in finding 1 gives 27% (41% among papers with abstracts) against a reported 37% overall and 50% for well-cited papers.
- *The estimate follows the search design.* Coverage rose from 37–48% to 79% on the federated-learning map after the second search was given sentence versions of the first search's queries. Feeding both searches the same queries raises their overlap whether or not more of the field was found. That map is also narrower (three years), so part of the rise is real; the two effects cannot be separated from the data.
- *No overlap.* With no shared papers the code uses n₁·n₂ + 1 as the population (361 on the mushroom map, giving 13.6%). This is an arbitrary number shown with an interval of zero width.
- *The population is narrower than the wording.* The log says "about 37% of the relevant literature". The estimate covers papers that OpenAlex indexes with an abstract.

**Proposed estimator.** Replace the single two-search figure with a measured recall and keep capture–recapture as a cross-check:

1. *Relative recall against a citation-derived list (primary).* After screening, collect in-window works cited by at least k relevant papers (k = 5 on a 250-paper map), screen them with the same relevance check, and report the share the searches found. This is the standard "relative recall" check from systematic reviewing, it is a direct measurement, and its bias is known and one-sided: cited papers are easier to find, so it is an upper bound on true coverage.
2. *Three-list log-linear model (secondary).* Record citation hits for papers the searches also found (`Harvest.add` currently drops the "S" mark for them). With three lists, a log-linear capture–recapture model can include the dependence between the two searches as a term instead of assuming it away (Fienberg 1972; International Working Group for Disease Monitoring and Forecasting 1995).
3. *Stratified Chapman (cheap interim).* Estimate separately for less and more cited papers and add the populations. This removes the largest known source of heterogeneity and needs no new data.
4. When the searches share no papers, report "cannot be estimated" and use the lowest band.

**Limitations wording (usable as written):**

> Coverage is estimated in two ways. The first is the share of a citation-derived reference list (works published in the map's period that at least five relevant papers on the map cite, screened for relevance) that the two searches retrieved. Because frequently cited papers are easier to retrieve, this share is an upper bound on the coverage of the field as a whole. The second is a two-source capture–recapture estimate (Chapman 1951), which assumes that the two searches retrieve papers independently and that all papers are equally retrievable. Neither assumption holds: both searches query the same index with related queries, and well-cited papers are retrieved more often by both. Violations of this kind inflate the overlap between the searches, so the capture–recapture figure also overstates coverage, and its confidence interval reflects sampling error only. On the battery state-of-health map, estimating separately for papers below and above the median citation count lowered the estimate from 37% to 32%, and the citation-derived check gave 27%. Both figures refer to papers that OpenAlex indexes with an abstract; papers without an abstract were not read and are outside the estimate. We therefore treat coverage as an upper bound and use the lower of the two figures when computing how likely a gap is still open.

**Effort.** S for the wording, the stratified estimate and the no-overlap case; M for the citation-list recall and the three-list model.

### 8. "Partly open" can rest on one common word (Medium)

**Evidence.** A candidate is "partly open" when it has one value and its text contains at least half of the words of the other value's label. For "Simulation only" that is one word of two. "Deep learning × Simulation only" is partly open because of Lu et al. (2023), whose abstract has no form of the word "simulation"; it matches on "only" in "using only previous experimental data". The report then tells the user that Lu et al. "does not clearly address simulation". "Data-driven machine learning × Simulation only" is partly open on Sheng et al. (2023) for the same reason ("with only 20% of target battery data"). "Model-based" reduces to "model", "Deep learning" matches on "learning".

**Fix.** Replace the word test with the direct question from finding 3 (yes, with a quote; no; not stated). Until then, require all content words of short labels and drop words such as "only", "data" and "model" from the match.

**Effort.** S.

### 9. Some values are not research directions; the plausibility filter rarely acts (Medium)

**Evidence.**

- "Simulation only" appears in 6 of the battery map's 22 gaps. It describes the absence of experimental validation, not something a researcher sets out to do, and "Deep learning × Simulation only" is not a research question. The same holds for catch-all values ("Multiple chemistries", "Multi-state joint estimation", "Other domain"), which also absorb papers from specific cells (finding 2).
- The filter flagged 0 of 22 on the battery map, 0 on the hallucination and federated-learning maps, and 3 of the top 40 on the mushroom map. One of those three is "Survey or review × Quantitative experiment", which describes a meta-analysis.
- A flagged cell is removed from the project permanently on the strength of one model call. That is a model's opinion deciding a gap, which the project's own rule forbids, although in the removing direction.

**Fix.** At scoping, ask for values that are things a study can choose to do, and mark catch-all and absence values so they are shown on the map but not used for gaps. Make the filter's flags visible and reversible ("set aside as implausible") instead of deleting.

**Effort.** S for marking values and making flags reversible; M for the scoping prompt and its tests.

### 10. The detector score does not separate closed from open gaps (Medium)

**Evidence.** Across the 34 checked gaps on four maps the mean score is 0.50 for closed and 0.46 for the rest; the top-scored gap was closed on three of the four maps. The factorization term mostly restates the chance-expected count (rank correlation 0.83 on the battery map, 1.00 on the federated-learning map); a rank-2 model of a 5 × 4 table has almost as many parameters as cells. Scores are divided by the maximum over all pairs, so one dense pair sets the scale for the others.

This is expected: a high score means "the field is busy around this cell", which on a map of a quarter of the field also means "someone has probably done it".

**Fix.** Use the chance-expected count as the score (it is interpretable and feeds finding 4 directly), keep growth as a tie-breaker, and drop or demote the factorization term unless the backtest shows it adds precision. The existing ablation switch (`DETECTOR=neighbour|factorization|blend`) already allows that comparison.

**Effort.** S, after the first backtest.

### 11. No minimum map size (Medium)

**Evidence.** The mushroom map has 48 papers on four usable dimensions with up to 42 cells per pair (under one paper per cell) and reports 57 empty cells; 41 would appear by chance. Its coverage is the no-overlap fallback. Its stored topic is "Keep my topic as it is", the text of a reply button, which is a bug for Phase 3.

**Fix.** Do not look for gaps in a pair with fewer than about three papers per cell on average; tell the user the map is too thin and suggest widening the years or merging values.

**Effort.** S.

### 12. Counts shown as grounds understate the map (Low)

**Evidence.** The top battery gap says "11 papers use impedance or EIS elsewhere in the map." 28 mapped papers use it; 11 is the number that also state an evaluation setting. Every gap's first two grounds have this form.

**Fix.** Say what is counted ("11 of the 77 papers that state both …") or show both numbers.

**Effort.** S.

## 4. What holds up

- **Exact quotes.** Every evidence quote inspected was an exact sentence of its abstract.
- **Structured closing.** The closes that are right are convincingly right: "Impedance or EIS × Public benchmark dataset" is closed by Lin et al. (2025) with "This article proposes a transfer learning-based lithium-ion battery SOH estimation method using explainable electrochemical impedance spectroscopy (EIS)" and "has been validated on two public datasets".
- **Leaving out rarely stated dimensions** is the right instinct; finding 6 is about measuring it properly.
- **The chance-expected count** already computed in `find_cells` is the most informative quantity in the detector and is under-used.
- **The backtest design** (frozen cutoff, later papers as ground truth, "novel" variant) will measure most of what this review could only infer. Findings 2–5 predict a low Precision@5 on the first episode; that is worth knowing before the full evaluation budget is spent.

## 5. Consequences for the evaluation plan

- The gold set should record, per paper and dimension, "not stated" separately from each value, and allow two values. Extraction recall per value (not overall accuracy) is the number findings 3 and 4 need.
- Add the planted-paper test (finding 3) to the evaluation: it yields the check's detection rate directly and is cheap.
- Report the shuffle baseline (finding 2) beside every gap count in the report chapter.
- Calibration of the likelihood figure is not meaningful until it varies per gap (finding 4).

## 6. How the numbers were produced

All from `data/store.json` with the project's own functions (`detect.find_cells`, `detect.split_by_fill`, `coverage.chapman`, `tribunal.mentions`), without changing stored data.

- **Shuffle test:** each usable dimension's values permuted among the papers that have one, 300 runs, `find_cells` on each.
- **Split test:** 200 random splits of the mapped papers; gaps detected on the subsample, checked against the held-out papers' values.
- **Citation list:** works in `referencedWorks` of at least five relevant papers. Titles and years of the 462 not in the harvest were fetched from OpenAlex (10 requests, $0.001). "On topic" is a title match for battery plus state of health, capacity, degradation, ageing or remaining useful life; this is a rough screen done by pattern, not by reading abstracts.
- **Stratified coverage:** Chapman per half, split at the median citation count of relevant papers found by either search.
- **Implied prior:** share of checked gaps closed, divided by coverage × extraction as stored on the project.
- Sample sizes are small (34 checked gaps in total, 10 on the battery map). The direction of each finding is clear; the exact percentages are not precise.
