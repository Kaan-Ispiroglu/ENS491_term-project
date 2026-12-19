# Draft Final Report: results log

Working log for the Draft Final Report (ENS 492, due 2026-12-20 23:55). Each finished task adds a section: what was run (command, date, commit), the numbers, what did not work and why, and the files it produced. The report is written from this file.

Branch: `feature/supervisor-feedback` (from `redesign/gap-cartography`).

## Status

| Item | Plan (Progress Report II) | State |
| --- | --- | --- |
| E2 gold set | 100 papers, two annotators | Annotation files ready; annotation in progress. Both annotators finish labelling by 2026-12-19 10:00; κ, adjudication and F1 follow that day |
| E1 coverage | Coverage estimate and citation recall on the large map | Not run (needs the stored maps) |
| E4 sensitivity | Prior-work check sensitivity, n = 30 | Not run (needs the stored maps and API keys) |
| E5 backtest | Large map, baselines and ablations | Not run (needs the stored maps and API keys) |
| Large map | Battery state-of-health, ~1,200 papers, finer dimensions | Building (2026-12-19, local, four new flags on); dimensions redefined, see below |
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

**Design change from Progress Report II.** The handoff plan was 100 papers by one annotator and a 30-paper overlap for κ. We kept the Progress II design instead: both annotators label all 100 papers independently, so κ and F1 rest on 100 double-annotated papers.

- Input: `eval/gold/llm-hallucination-detection_annotate.csv`, 100 papers stratified by year from map `hallucination-detection-7mc3`, dimensions in `…_dimensions.json` (detection-approach, hallucination-category, evaluation-dataset-type, model-scale) plus `limitation`.
- Files: `…_A.csv` (annotator A, Ömer) and `…_B.csv` (annotator B: _name to be added_; the adjudicator is the remaining team member, _name to be added_), byte-identical copies of the export with empty label columns (commit `af95945`).
- Adjudication follows `eval/gold/ANNOTATION_GUIDE.md`: a third team member who annotated nothing resolves the disagreements against the guide (no majority vote) and writes `…_adjudicated.csv`. The handoff plan had the two annotators resolve them together; the guide's rule is stricter and is the one used.
- Annotators see only title and abstract; no extraction output, map or gap is shown to them.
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

Still to fill in: papers found, screened and mapped; fill rate per dimension; candidates per gap type; verdicts; PDFs; build time; OpenAlex and model cost.

## Open items

- Copy `.env` and `data/store.json` from the machine that built the maps.
- **Plan B for E2 if `data/store.json` does not arrive.** `score_gold accuracy --project hallucination-detection-7mc3` needs that map's stored extractions. Without them, run the current extractor on the 100 gold papers (title and abstract from the annotation CSV, dimensions from `…_dimensions.json`), write one line per paper `{"id": "W…", "facets": {…}}` to a JSONL file, and score with `python -m eval.score_gold accuracy …_adjudicated.csv --topic llm-hallucination-detection --extractions <file>.jsonl`. Needs only the API keys. The report must then say that E2 measures the current extractor on these 100 papers, not the extractions stored when the map was built.
- Check the `BASELINE_PLAIN_MODEL` id against `https://openrouter.ai/api/v1/models` before the first live backtest.
- Every paid run: `--dry-run` first, cost approved before the run.
- Leakage-control run needs a GPU: moved to the Final Report.
