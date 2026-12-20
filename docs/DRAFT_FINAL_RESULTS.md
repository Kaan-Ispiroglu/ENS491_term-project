# Draft Final Report: results log

Working log for the Draft Final Report (ENS 492, due 2026-12-20 23:55). Each finished task adds a section: what was run (command, date, commit), the numbers, what did not work and why, and the files it produced. The report is written from this file.

Branch: `feature/supervisor-feedback` (from `redesign/gap-cartography`).

## Status

| Item | Plan (Progress Report II) | State |
| --- | --- | --- |
| E2 gold set | 100 papers, two annotators | Cut to 50 (A, Ömer) + 30 shared (B, Dilay) for the draft, adjudicator Kaan; files and plan-B extractions ready; annotation in progress (B due 2026-12-20 14:00) |
| E1 coverage | Coverage estimate and citation recall on the large map | Done on `battery-soh-draft`: 68% of the 57 most cited papers, at most about 45% of relevant papers with an abstract, citation recall 81% |
| E4 sensitivity | Prior-work check sensitivity, n = 30 | Done 2026-12-19 on `battery-soh-draft`: s = 0.875, Wilson 95% [0.64, 0.97] (14 of 16 cells closed, strata 1 and 2–3 pooled); all 30 cells: 28 closed, 2 partial, 0 open |
| E5 backtest | Large map, baselines and ablations | Two shortened runs, battery topic, cutoff 2023-01-01. Backtest 1 (coarse dimensions, 148 papers on the map): pipeline 0 predictions. Backtest 2 (large map's dimensions, 742 papers): pipeline 2 predictions, P@5 0.40, Brier 0.053 vs 0.250 without the prior-work check; link prediction P@5 0.80. Citation-sampling and LLM-opinion ablations not run |
| Large map | Battery state-of-health, ~1,200 papers, finer dimensions | Built 2026-12-19 locally (958 papers on the map, 26.6 min, $0.17 OpenAlex); dimensions redefined, see below |
| Supervisor feedback 1: read the important papers in full | Full text for the most cited papers and for papers that close a gap | Done behind `FULL_TEXT`: fetched during the build, used by paper reading, by the prior-work check (partly-closing papers) and by the limitation detector; offline tests; live counts pending |
| Supervisor feedback 2: gaps without dimensions | Recurring limitations, conflicting findings | Code done, behind flags, offline tests; live numbers pending |
| Supervisor feedback 3: reading a paper in the assistant | Paper content as numbered sources in the chat | Done behind `PAPER_READING` (abstract only for now): backend with offline tests, UI buttons; web type-check and build pass; not yet tried against a live map |
| E6 user study | Pilot | Moved to weeks 13–14 (at most a 2–3 person pilot before the draft) |
| Deployment | Public deployment | Done: Kaan's NUC, public through Tailscale Funnel (https://researchlens.tailebfbfc.ts.net), automatic deploy from `main` after CI passes. Sign-in not enabled yet; no map on the site yet |

## Environment

- 2026-12-17: fresh clone of `redesign/gap-cartography` at `1f03221`, Python 3.12.13, `requirements-dev.txt`.
- Offline test suite: 355 passed at `1f03221`; 373 passed at `408cd24` (18 new tests), with the new flags both off and on.
- The built maps live in the local store snapshot `data/store.json` (not in git). It is not on the machine used from 2026-12-17 and has to be copied from the machine that built them before any live run.

## E2: gold set (in progress)

**Design, final for the draft: 50 papers by annotator A, 30 of them also by annotator B.** Progress Report II planned two annotators on 100 papers each, and on 2026-12-17 we still planned 100 + 100. Annotation did not start in time for that, so for the draft the sample is cut to 50 + 30. This is a deviation from Progress Report II and is stated as such; the remaining papers are for the Final Report.

- Annotator A: Ömer Faruk Kocatmaz, 50 papers. Annotator B: Dilay Arkın, 30 of A's 50 papers, labelled independently. Adjudicator: Kaan İspiroğlu, who labels nothing and resolves the disagreements against `eval/gold/ANNOTATION_GUIDE.md` (no majority vote).
- Source: `eval/gold/llm-hallucination-detection_annotate.csv`, 100 papers stratified by year from map `hallucination-detection-7mc3`; dimensions in `…_dimensions.json` (detection-approach, hallucination-category, evaluation-dataset-type, model-scale) plus `limitation`.
- Files: `eval/gold/llm-hallucination-detection_A50.csv` (50 rows) and `…_B30.csv` (only B's 30 rows), drawn with `data/runs/gold_sample.py` (seed 492, proportional allocation by year, largest remainder). Per year, A: 2020 1, 2021 4, 2022 3, 2023 14, 2024 11, 2025 17; B: 2020 1, 2021 2, 2022 2, 2023 8, 2024 7, 2025 10. Rows are byte-identical to the export, label columns empty. (The earlier 100-row `…_A.csv` and `…_B.csv` stay unused.)
- Annotators see only title and abstract; no extraction output, map or gap is shown to them.
- Extractions to score against (plan B, because `data/store.json` with the map's stored extractions was not available): the current extractor was run on the 50 papers from the CSV's titles and abstracts, free models only (Groq, Gemini; no paid model), on 2026-12-19, written to `data/runs/gold_extractions_A50.jsonl`. E2 therefore measures the current extractor on these 50 papers, not the extractions stored when the map was built. The annotators have not seen this file.
- Order: κ per dimension on the 30 shared papers (`score_gold agreement …_A50.csv …_B30.csv`), then Kaan's adjudication of the disagreements into `…_adjudicated.csv` (B's 30 resolved, A's other 20 as labelled), then F1 and per-value recall on the 50 (`score_gold accuracy …_adjudicated.csv --topic llm-hallucination-detection --extractions data/runs/gold_extractions_A50.jsonl`).
- If Dilay's 30 are not finished by 2026-12-20 14:00: only F1 on A's 50 papers is computed and reported as single-annotator, and κ is moved to the Final Report.
- Risk: the guide asks for a dimension to be relabelled when its κ is below 0.6. There is no time for a relabel before the draft; a low κ will be reported as it is.

Still to fill in: κ per dimension, F1 and per-value recall, `quoteViolations`, final gold size.

## Gaps without dimensions (supervisor feedback 2)

### What already existed

`backend/pipeline/detect.py` already produced one gap type that needs no dimension: the **recurring limitation** (`persistent`). The extract stage copies each paper's stated limitations verbatim; the model groups the ones that describe the same limitation; a group becomes a gap when at least 3 papers (`MIN_GROUP_PAPERS`) from at least 2 different years (`MIN_GROUP_YEARS`) report it. Progress Report II did not describe this gap type.

Two findings from reading the code (commit `1f03221`):

1. `bridge` and `contradiction` appear in the data model, the assistant filter, the UI and the demo data, but no code produced them. On a real map these filters were always empty.
2. Recurring-limitation gaps never went through the prior-work check (`tribunal.py` checked `empty-cell` gaps only), and the measured likelihood (`confidence.py`, model v2) applies to `empty-cell` gaps only. Recurring limitations were stored as "unverified" with a fixed prior of 0.4.

### What was added (commit `408cd24`, both off by default)

**`PERSISTENT_CHECK=1`: prior-work check for gaps without a cell** (`backend/pipeline/textcheck.py`). Runs after the cell check, on the strongest recurring-limitation and conflicting-finding gaps (up to `TRIBUNAL_TOP_K`).

1. The model writes 3–5 searches for a paper that addresses the gap; OpenAlex keyword and semantic search; the same candidate ranking and topic screening as the cell check. The gap's own papers, and papers published before the limitation was first reported, are not candidates.
2. For every candidate the model answers `addresses`, `partly` or `no`, with a verbatim quote. A quote that is not an exact substring of the title and abstract makes the answer `no`.
3. A would-be closer is asked a second, stricter question (most cited first, 5 per round). It closes the gap only if that answer is also "yes" with an exact quote. This question goes to the paid model only, as `recheck.value` does.
4. Verdict: closed (a confirmed closer; P(open) override 0.03 as for cell gaps), partial (a quoted `partly`), or open. The explanation shown to the user is a template around the verified quote.

**`CONTRADICTION_GAPS=1`: conflicting findings** (`backend/pipeline/contradict.py`). Uses the findings (`claims`) the extract stage already copies verbatim from each abstract.

1. Each finding is re-verified as an exact substring of its paper's title and abstract.
2. The model groups findings that answer the same question in opposite ways, writes the question as a proposition, and assigns each finding to the supporting or contradicting side.
3. A group is kept only with at least one paper on each side, at least 3 papers in all, and no paper on both sides.
4. A second question, on the most cited finding of each side, asks whether the two really conflict (`conflict`, `compatible`, `unrelated`); only `conflict` keeps the group. Paid model only.
5. The gap shows quotes from both sides (up to 3 each). Detector score: number of papers, balance between the sides, and the span of years.

Tests: `backend/tests/test_persistent_check.py` (10) and `backend/tests/test_contradiction.py` (8), offline with the fake provider and fake OpenAlex.

### To state in the report

- The project rule is that a verdict comes from structured matching of extracted facets, not from a model's opinion. These two gap types have no facets to match. Their verdicts rest on two separate model answers, each of which must carry a verbatim quote that is checked against the paper's text.
- The measured likelihood (v2) is calibrated for unstudied combinations only. Recurring limitations and conflicting findings keep the fixed priors (0.4 and 0.35) and show the likelihood band, not a measured value.
- Limitations from full text (option c): done, see the full-text section.
- **Future work apart from limitations (option a), `FUTURE_WORK_GAPS=1`, off by default.** A limitation statement counts as future work when it comes from a Future work section or matches a fixed list of cues ("future work", "further research", "remains to be", "should be explored", "we plan to", ...). The two sets are grouped separately. A future-work group becomes a recurring gap with `subtype: "future-work"` ("Papers from Y1 to Y2 keep suggesting the same next step: ..."); its prior-work check asks whether a candidate reports carrying out that next step. Tests: `test_future_work.py` (4). Not used in the 2026-12-19 build (the flag was added after it started).

Still to fill in (live, on the battery map, after annotation is finished): candidates found per type, how many the prior-work check closed or marked partial, build time and cost with the flags on, and 2–3 example gaps with their quotes.

## Reading a paper in the assistant (supervisor feedback 3, backend)

Before: the assistant saw a summary of the map (counts, up to 8 gaps, up to 12 papers with one or two facet quotes and one limitation each), never a paper's text.

Added behind `PAPER_READING=1` (off by default):

- `POST /api/assistant` takes an optional `paperId` (a paper of the map). An unknown paper, or a paper of another user's map, gives 404.
- `backend/pipeline/paper_reader.py` splits the paper's text into passages of up to three sentences (700 characters), each an exact substring of the text. Every passage is listed as its own numbered source ("Author (year). Title. Abstract, passage 2."). When a paper has more than 8 passages, the 8 sharing most words with the question are kept, in reading order.
- The existing answer checks apply unchanged: a sentence citing an unknown source is removed, and a quote not found word for word in the context is removed.
- `paper_sections()` returns only the abstract today. Supervisor feedback 1 (full text) plugs in there: the cached full-text sections replace the abstract and nothing else changes.
- With the flag off, a request with `paperId` is answered from the map as before, and the reply starts with one sentence saying that reading a single paper is turned off.

Tests: `backend/tests/test_paper_reader.py` (12), offline.

UI: a "Read with the assistant" button under each paper of a map cell, and under a gap-report quote when exactly one paper of the map has that exact title. The assistant panel then shows "Reading: <title>" with a "Stop reading" button and keeps that conversation apart from the map's. Hidden in demo mode.

## Full text of important papers (supervisor feedback 1, core)

Added behind `FULL_TEXT=1` (off by default), `backend/pipeline/fulltext.py`, dependency `pypdf`:

- Source: OpenAlex `best_oa_location.pdf_url` (else `open_access.oa_url` when it is a PDF), only when the location's licence is Creative Commons or public domain. One extra cached OpenAlex request per paper (`select=id,best_oa_location,open_access`); the map's own requests are unchanged.
- Download with a 20 MB and 40 s limit; a response that is not a PDF is refused. Text by pypdf, split into sections by headings (Introduction, Methods, Results, Discussion, Limitations, Future work, Conclusion...), stopping at the references.
- Cached per paper in the `fulltext` collection with its outcome (`ok`, `no-open-pdf`, `download-failed`, `no-text`), so a paper is fetched once.
- Important papers (`important_papers`): the `FULL_TEXT_TOP_N` (default 20) most cited map papers plus the map papers the prior-work check names as closing or partly closing a gap.
- Paper reading uses the cached sections instead of the abstract when they exist; passages are then labelled with their section ("Limitations, passage 1"). The full text itself is never shown, only cited passages.

Tests: `backend/tests/test_fulltext.py` (12), offline (a PDF generated in the test, mocked HTTP, fake OpenAlex).

Added on branch `feature/draft-final-code` (2026-12-19):

- **Build step.** At the end of the prior-work check, the important papers' full text is fetched and the outcome counts are stored on the project (`fullText`: important, ok, no-open-pdf, download-failed, no-text). The most cited papers are already fetched at the start of gap detection, so their Limitations sections can be used there.
- **Prior-work check.** When only partly-closing papers were found for a combination, the full text of the 3 most cited of them is read (first 12,000 characters, sections in order) and the same quoted questions are asked on it, confirmed on both sides. A paper whose full text covers both values closes the gap; its explanation says it was read in the full text. The gap records `tribunal.fullText` = {read, closedBy}.
- **Limitation detector (option c).** Up to 3 sentences (40 characters or more) per Limitations, Threats to validity or Future work section of a cached full text are added to the limitations that are grouped. A quote from them shows the section name instead of "Abstract".

Tests: `test_fulltext.py` (13), `test_fulltext_tribunal.py` (5), `test_fulltext_limitations.py` (3). Full suite 406 passed with all flags off and with all flags on.

To measure: PDFs found and downloaded, effect on build time and cost, gaps whose verdict changed.

## Large map (2026-12-19)

**The dimensions were redefined** because `data/store.json`, which held the finer dimensions of `battery-state-of-health-cjx2`, was not available. The numbers below cannot be compared one to one with cjx2 (Progress Report II, 2026-11-15).

- Topic "battery state of health estimation", window 2018–2025 (as in Progress Report II), `TARGET_PAPERS=1200`, project `battery-soh-draft`, run locally from `main` at `8d2df7d` with `PERSISTENT_CHECK`, `CONTRADICTION_GAPS`, `PAPER_READING` and `FULL_TEXT` on (one build, so the effects of the four flags are not separated).
- Dimensions (9 × 7 × 4 × 6): Estimation method (neural network, Gaussian process regression, support vector regression, Kalman filter or observer, equivalent circuit model, electrochemical model, hybrid physics-informed, ensemble or tree-based, transfer learning); Input signal (charging voltage curve, incremental capacity or differential voltage, impedance spectroscopy, internal resistance, temperature, partial charging data, capacity fade or cycle data); Estimation target (state of health or capacity, remaining useful life, joint or multi-state estimation, knee point or cycle life); Setting (laboratory cell cycling, electric vehicle field data, grid energy storage, fast charging, second-life batteries, low or high temperature operation).
- Files: `data/runs/battery_dims.json`, `data/runs/build_battery.py`, log `data/runs/build_battery.log` (local, not in git).
- OpenAlex budget before the build: $1.00 of $1.00 (key resets 2026-12-20 13:19 UTC; the reset is per key, 24 hours after first use, not at midnight UTC).

### Results (build finished 2026-12-19, 26.6 minutes)

| | Value |
| --- | --- |
| Papers found / with abstract / relevant (screened) / on the map / title only | 2,029 / 1,800 / 1,027 / 958 / 80 |
| Build time | 1,598 s (26.6 min) |
| OpenAlex | 212 requests, **$0.174** of the $1.00 daily budget ($0.826 left) |
| Model calls | free providers (Groq, Gemini, Cerebras) for most tasks; paid tasks on OpenRouter Haiku 5.5; cost not separated per build |

Fill rate per dimension (share of the 1,027 relevant papers that state a value):

| Dimension | Fill | Largest values |
| --- | --- | --- |
| Estimation method | 80.5% (827) | Neural network 340, Gaussian process regression 115, Support vector regression 82 |
| Input signal | 58.9% (605) | Charging voltage curve 184, Incremental capacity or differential voltage 109, Capacity fade or cycle data 105 |
| Estimation target | 92.3% (948) | State of health or capacity 723, Joint or multi-state 144, Remaining useful life 75, Knee point or cycle life 6 |
| Setting | 39.4% (405) | Electric vehicle field data 191, Laboratory cell cycling 117 |

Gaps (12 kept, none set aside as implausible):

| Type | Candidates | Already studied | Partly open | Open |
| --- | --- | --- | --- | --- |
| Unstudied combination | 2 | 1 | 0 | 1 |
| Recurring limitation | 8 | 8 | 0 | 0 |
| Conflicting findings | 2 | 0 | 1 | 1 |

Examples (quotes verbatim from the abstracts):

1. **Transfer learning × Grid energy storage**: unstudied combination, *likely still open* after the prior-work check (12 candidates read, 1.5 papers expected by chance).
2. **Kalman filter or observer × Impedance spectroscopy**: unstudied combination on the map (3.9 expected by chance), **already studied**: Anekal (2024) "proposes an adaptive extended Kalman filter to estimate SOC using parameters obtained from EIS".
3. **High computational cost**: recurring limitation, 2018–2023, e.g. Enochoghene et al. (2018): "The electrochemical models tend to be accurate but computationally expensive." Closed by Fu et al. (2021): "the SOH evaluation model is built by the extreme learning machine with regularization mechanism, further reducing the computational burden."

### What this shows, honestly

- **Recurring limitations: the check is too lenient.** All 8 of 8 were marked addressed. The limitations are general ("extensive data requirements", "generalization and overfitting problems"), so almost any later paper that claims an improvement on them is accepted as a closer. The verdict needs a stricter rule (for example, the closer must report the improvement in the same setting, or more than one closer) before it is reported as a result.
- **Conflicting findings: the detector does not work yet.** Both candidates are phrased as questions ("Is Gaussian process regression the most accurate SOH estimation method?") and the quotes shown with them do not state opposite findings. Reported as not working yet, not as a result.
- **Unstudied combinations: 2 candidates, 1 still open.**
- **Shuffle test: the map shows no more unstudied combinations than chance.** The map has 2; maps with the same papers and the values shuffled within each dimension have 3.6 on average (SD 1.7), and 87% of 300 shuffled maps have at least 2. On this map the empty cells are therefore not, on their own, evidence of structure in the field; the method has to rely on the prior-work check and the likelihood, not on the count of empty cells.
- **Full text: 9 of 79 important papers could be read** (44 had no openly licensed PDF, 24 could not be downloaded, 2 had no readable text).
- **`FULL_TEXT` had no effect inside this build**: the build ran `main` at `8d2df7d`, which does not yet have the full-text build step, the full-text look of the prior-work check, or full-text limitations (those are on `feature/draft-final-code`). The full text was fetched afterwards (below).

### Diagnostics (free, `python -m eval.diagnostics --project battery-soh-draft`, file `data/runs/diagnostics.json`)

| Test | Result |
| --- | --- |
| Shuffle test (300 runs, values shuffled within each dimension) | 2 unstudied combinations observed; shuffled maps give 3.6 on average (SD 1.7, range 0–9); 87% of shuffled maps give at least as many |
| Split test (200 runs, 70% kept, 30% held out) | 5.7 combinations detected per run on 70% of the papers; 82% of them are covered by the held-out 30% |
| Citation recall (references cited by at least 20 map papers) | 74 of 91 relevant in-window papers found: **81%** |

### Coverage (E1)

- Of the 57 papers this field cites most often, the searches found 39 (**68%**).
- The overlap between keyword and meaning-based search suggests the searches found at most about **45%** of the relevant papers that have an abstract (capture–recapture estimate, stored as the map's coverage 0.454).

### Full text of the important papers: 9 of 79 could be read (`data/runs/pdfs.py`, $0 OpenAlex, 75 s)

| Papers | Checked | No openly licensed PDF | PDF found, download failed | PDF without readable text | Text read |
| --- | --- | --- | --- | --- | --- |
| 20 most cited map papers | 20 | 12 | 3 | 1 | 4 |
| Closing or partly closing candidates of the prior-work check | 59 | 32 | 21 | 1 | 5 |
| **All** | **79** | **44** | **24** | **2** | **9** |

Licences of the 35 openly licensed PDFs: CC BY 30, CC BY-NC-ND 3, CC BY-NC 2. Most failed downloads are publisher pages that refuse automated requests. None of the 9 texts read had a separate Limitations or Future work heading, so full-text limitations (option c) would add nothing on this map.

## E4: sensitivity of the prior-work check (2026-12-19)

Command: `python -m eval.sensitivity run --project battery-soh-draft --n 30` (seed 1), on `main` at `8d2df7d`. File: `eval/results/sensitivity_battery-soh-draft.json`.

The test samples combinations that the map shows as already studied (populated cells) and runs the prior-work check on them as if they were gaps. A sensitive check should find prior work and call them "already studied".

| Stratum (papers in the cell) | Cells available | Sampled | Already studied | Partly open | Open | Rate (Wilson 95%) |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 30 | 8 | 7 | 1 | 0 | 0.88 [0.53, 0.98] |
| 2–3 | 47 | 8 | 7 | 1 | 0 | 0.88 [0.53, 0.98] |
| 4–9 | 61 | 7 | 7 | 0 | 0 | 1.00 [0.65, 1.00] |
| 10+ | 88 | 7 | 7 | 0 | 0 | 1.00 [0.65, 1.00] |

**s = 0.875, 95% Wilson interval [0.64, 0.97]** (14 of 16; strata 1 and 2–3 pooled because stratum 1 has fewer than 10 cells). No check failed. No studied combination was called open; the 2 misses were "partly open". OpenAlex cost $0.291 (budget used 0.174 → 0.465 of $1.00). Two model answers failed schema validation and were retried.

**Note.** Sensitivity is high. Specificity, that is how often the check wrongly closes a gap that is really open, was not measured; it will be measured for the Final Report. The 8 of 8 recurring limitations that were closed on the same map are a warning in this respect.

## E5: backtest 1, coarse dimensions (2026-12-19)

Command: `python -m eval.backtest run eval/episodes/battery-state-of-health.json --horizon-months 24 --baselines legacy,plain,linkpred --ablations no-prior-work`, `main` at `8d2df7d`, OpenAlex on a second key ($0.228; dry-run bound $0.53 at measured prices). Literature frozen at 2023-01-01, outcomes read to 2025-01-01 (not censored). Files: `eval/results/battery-state-of-health/`. The episode uses its own three coarse dimensions (estimation method, battery chemistry, input signal; window 2012–2022), not the 2026-12-19 map's.

| Method | Predictions | Hit@5 | P@5 | Hit@5 (novel) | P@5 (novel) | Median days to fill |
| --- | --- | --- | --- | --- | --- | --- |
| ResearchLens pipeline | **0** | 0.00 | 0.00 | 0.00 | 0.00 | – |
| Ablation: no prior-work check | 0 | 0.00 | 0.00 | 0.00 | 0.00 | – |
| Baseline: legacy pipeline | 5 | 1.00 | 0.80 | 0.00 | 0.00 | 46 |
| Baseline: plain LLM (Claude Fable 5.2, one call) | 10 | 1.00 | 0.40 | 1.00 | 0.40 | 544 |
| Baseline: link prediction | 10 | 1.00 | **1.00** | 1.00 | 1.00 | 166 |

"Novel" counts only predictions that had no paper at the cutoff. Brier score and ECE are not defined here: no pipeline prediction carries a likelihood.

**Why the pipeline predicts nothing (honest reading).** The map frozen at 2023-01-01 has 1,132 papers found, 371 relevant and only **148 on the map**, and only two of its three dimensions are stated often enough to be searched (method and input signal; chemistry is below the 40% fill bar). Diagnostics on that map (`data/runs/diagnostics_backtest.json`): 0 unstudied combinations observed, and shuffled maps of the same size give only 0.63 on average. A map this small cannot show an unstudied combination that passes the size thresholds, so the pipeline's silence is a property of the map size and the thresholds, not evidence about prior work. This is the same outcome as the first episode on 2026-11-15 (145 papers, no prediction).

**What the baselines show.** Simple link prediction names five combinations that were all studied within two years (median 166 days); the legacy pipeline's hits were already studied at the cutoff (novel 0). The backtest counts a prediction as correct when the combination is filled later, which rewards predicting the next obvious combination; ResearchLens's thresholds are built to avoid exactly those. Both points belong in the report: the pipeline was not tested on a map large enough to make predictions, and the success criterion favours link prediction.

**For the Final Report:** run the episode with a larger frozen map (`TARGET_PAPERS` about 1,200 and the episode's dimensions checked for fill), add the citation-sampling and LLM-opinion ablations, and measure Brier/ECE once there are pipeline predictions.

## E5: backtest 2, the large map's dimensions (2026-12-20)

Command: `TARGET_PAPERS=1200 python -m eval.backtest run eval/episodes/battery-state-of-health-fine.json --horizon-months 24 --baselines linkpred --ablations no-prior-work`, `main` at `8d2df7d`. Same topic and cutoff as backtest 1 (literature frozen at 2023-01-01, outcomes read to 2025-01-01, not censored), but with the 2026-12-19 map's dimensions (9 × 7 × 4 × 6), window 2018–2022 and a larger harvest. The plain and legacy baselines were run in backtest 1 only. OpenAlex: $0.176 (second key; dry-run bound $0.79). Files: `eval/results/battery-state-of-health-fine/`.

| Method | Predictions | Hit@5 | P@5 | Hit@5 (novel) | P@5 (novel) | Median days to fill | Brier | ECE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ResearchLens pipeline | 2 | 1.00 | 0.40 | 1.00 | 0.20 | 236 | **0.053** | 0.18 |
| Ablation: no prior-work check | 2 | 1.00 | 0.40 | 1.00 | 0.20 | 236 | 0.250 | 0.50 |
| Baseline: link prediction | 10 | 1.00 | 0.80 | 1.00 | 0.80 | 170 | – | – |

P@5 counts the top 5 predictions; with only 2 pipeline predictions the maximum is 0.40.

The two pipeline predictions:

| Combination (at the cutoff) | Verdict | P(open) | Studied before the cutoff | Filled after |
| --- | --- | --- | --- | --- |
| Transfer learning × Joint or multi-state estimation | partly open | 0.32 | no | yes, 190 days (2023-07-10) |
| Transfer learning × Impedance spectroscopy | already studied (1 closing paper) | 0.03 | yes | yes, 281 days |

**Reading.**
- With a larger frozen map (742 papers on the map at the cutoff, against 148 in backtest 1) the pipeline makes predictions. Both combinations were studied within two years.
- The prior-work check found the paper published before the cutoff and gave the second combination P(open) 0.03; the first got 0.32 and was filled later. Removing the check (P(open) = 1 minus the prior for both) raises the Brier score from 0.053 to 0.250 and the ECE from 0.18 to 0.50. On these 2 predictions the check makes the likelihood clearly better; 2 predictions are far too few for a calibration claim.
- Link prediction again has the higher P@5 (0.80); the remarks on the success criterion under backtest 1 apply here too.

## Resource use per map (sustainability; functional unit: one built map)

Measured on the `battery-soh-draft` build of 2026-12-19 (job `587eb1dfa89f`, 18:59–19:26 UTC, 958 papers on the map, all four new flags on), from the build log and the stored model-answer cache only (`data/runs/sustain.py`, no API calls). The store was new, so every model answer in the build window is a real call.

| Quantity | Per map |
| --- | --- |
| Build time | 1,593 s (26.6 min): harvest 182 s, screen 422 s, extract 530 s, detect 225 s, prior-work check 216 s, report 2 s |
| Model calls answered | **388** |
| Failed model attempts (retried on another model) | 56 (Groq gpt-oss-20b 21, Gemini 3 Flash preview 18, Groq gpt-oss-120b 12, Gemini 2.5 Flash 4, Cerebras 1) |
| OpenAlex requests and cost | 212 requests, **$0.174** |
| Full-text fetch afterwards (79 papers) | 79 OpenAlex single-work lookups ($0), 75 s, PDF downloads from publishers |
| Model cost | free tiers for 175 calls ($0); 213 calls on the paid OpenRouter model (Claude Haiku 5.5). **The paid amount was not recorded per build**; it has to be read from the OpenRouter activity page for 19:00–19:26 UTC |

Calls and output size per model (output tokens estimated as characters / 4; input tokens are not stored, because the cache keeps only the answer):

| Provider and model | Calls | Share | Output characters | Output tokens (est.) |
| --- | --- | --- | --- | --- |
| OpenRouter, Claude Haiku 5.5 (paid) | 213 | 55% | 415,707 | ~104,000 |
| Gemini 3.1 Flash Lite | 74 | 19% | 272,733 | ~68,000 |
| Gemini 2.5 Flash | 56 | 14% | 272,175 | ~68,000 |
| Groq gpt-oss-120b | 23 | 6% | 33,217 | ~8,300 |
| Groq gpt-oss-20b | 16 | 4% | 18,929 | ~4,700 |
| Gemini 3 Flash preview | 6 | 2% | 14,708 | ~3,700 |
| **Total** | **388** | | **1,027,469** | **~257,000** |

Calls per task: screening 133, extraction 110, prior-work second look (`recheck.value`) 53, text-gap check 66 (judge 20, confirm 36, queries 10), conflicting findings 16 (grouping 10, confirmation 6), report 3, other 7.

Notes:
- More than half of the calls went to the paid model although only the verdict questions are routed there on purpose (`recheck.value`, `textcheck.confirm`, `detect.conflict`: 95 calls). The other 118 are fallbacks when the free models were rate-limited or gave invalid output. A per-build cost figure needs the router to record tokens and price per call; it does not today.
- Not measured: energy use or emissions of the model providers (no data from them); local compute is a laptop for 27 minutes.

## Submission note

2026-12-20: Draft Final Report written from this file and submitted. Screenshots taken from a local copy of battery-soh-draft. The build script wrote an invalid goal value (fixed locally); the build should validate goal before saving.

## Corrections and checks for the Final Report (2026-12-20)

**Fill rate of the Setting dimension.** The fill rates in the large-map section count all 1,027 relevant papers. The detector (`split_by_fill` in `backend/pipeline/detect.py`) leaves out the 80 papers placed from their titles only, so its denominator is 947. Measured from `data/store.json` with the detector's definition:

| Dimension | All relevant papers (as reported) | Detector's definition (title-only left out) | Used for detection (≥ 40%) |
| --- | --- | --- | --- |
| Estimation method | 80.5% (827 / 1,027) | 81.0% (767 / 947) | yes |
| Input signal | 58.9% (605 / 1,027) | 60.9% (577 / 947) | yes |
| Estimation target | 92.3% (948 / 1,027) | 91.8% (869 / 947) | yes |
| Setting | 39.4% (405 / 1,027) | **41.4% (392 / 947)** | **yes** |

Setting was therefore used for detection, which is why the open gap *Transfer learning × Grid energy storage* and the map in Figure 2 use it. The Draft's "below the 40% bar, not used for detection" is wrong; the Final Report should give 41.4% (detector's definition).

**P(open) formula (Draft Section 3.5) against the code.** The form matches the code (`p_open` in `backend/pipeline/confidence.py` and `backend/pipeline/report.py`): P(open) = (1 − π) / ((1 − π) + π(1 − c·r)). Three differences in the description:
- *c* in the code is the map's estimated **coverage of the literature** (the project's `coverage`: the lowest coverage estimate, 0.45 on the battery map; 0.5 when unknown), not "how often the prior-work check finds existing work". The check's detection rate (the E4 sensitivity *s*) enters only the measured model below.
- *π* is the built-in prior per gap type (0.5 for unstudied combinations, 0.4 recurring limitations, 0.35 conflicting findings), not yet fitted; *r* is the default extraction accuracy 0.85 until E2 gives a measured value.
- A "partly open" verdict halves the value (so it never ranks level with "open"); a closed gap gets 0.03. The backtest's P(open) values (0.32 partly open, 0.03 closed) come from this formula.
- The code also holds a measured model (`p_before_check`, `p_after_open/partial/closed`: uses the expected count, a fitted π₀, the sensitivity *s*, a likelihood ratio λ for "partly open" and a false-closer rate *f*). It is switched on only when `eval/results/likelihood.json` exists with at least 30 backtest gaps and 20 sensitivity cells; it does not exist yet, so it was not used anywhere in the Draft. Until then the interface shows the band, as the Draft says.

**Interface text in Figure 3.** The closed gap's abstract reads "A paper published since the map was built now addresses it." Anekal (2024) is inside the map's window (2018–2025) and was found by the prior-work check during the build, not after it, so the sentence is wrong for this case. Fix before the Final Report: use "since the map was built" only for gaps closed by the nightly watch or a user challenge, and otherwise a sentence such as "The prior-work check found a paper that addresses it."

## Left for the Final Report (2027-01-03)

- **E2 gold set (50 + 30):** finish the annotation; κ per dimension on the 30 shared papers, Kaan's adjudication, then F1 and per-value recall on the 50 against the plan-B extractions.
- **E3, gap correctness** (definition from Progress Report II): two team members check every reported gap and the papers that close it by hand, and search Google Scholar for each gap marked open. Metric: share of correct gaps; target above 80%.
- **E6 pilot:** a small user study (2–3 people) with the gap report and the paper-reading assistant.
- **Specificity of the prior-work check:** how often it closes a gap that is really open (E4 measured only sensitivity).
- **Rule for recurring limitations:** a stricter closing rule (8 of 8 were closed on the battery map; the check is too lenient).
- **Conflicting-findings detector:** does not work yet; propositions came out as questions and the quotes were not opposite findings.
- **Larger backtest:** a bigger frozen map, the citation-sampling and LLM-opinion ablations, and enough pipeline predictions for Brier and ECE to mean something.
- **OpenRouter cost record:** the router should store tokens and price per call, so that cost per map can be reported.
- **Patent search:** for the market and patent section.
- **Sign-in on the live site:** turn on authentication at https://researchlens.tailebfbfc.ts.net.
- **Every paid run:** `--dry-run` first, cost approved before the run.
- **Leakage-control run:** needs a GPU (open-weight model with a training cutoff before the episode's T).
