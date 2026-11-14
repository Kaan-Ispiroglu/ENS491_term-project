# Implementation spec: what is left from the method review

**Status 2026-11-15:** P1–P8 are implemented (see `docs/HANDOFF.md` §0 for what exists and what still needs a live check). P9 and the validation table at the end are open; both need live runs.

Written 2026-11-14 for a later session on another model. The design decisions are made here, with the reason for each; the work that remains is implementation. Read `CLAUDE.md`, `docs/HANDOFF.md` §0 and the finding in `docs/METHOD_REVIEW.md` that a package refers to before starting it.

Rules that apply to every package:

- A verdict or a placement only counts with a quote that is an exact substring of the paper's text (`find_span`). No package below relaxes this.
- Tests never touch the network. A new LLM task `<stage>.<what>` needs a handler in `backend/tests/fake_handlers/<stage>.py`.
- Interface text is plain academic English and never shows internal names.
- `web/src/data/types.ts` is the API contract: change it, `backend/store/models.py`, `backend/store/views.py` and `docs/API.md` together. Demo mode (`VITE_DEMO=1`) must keep working.
- Never write to `data/store.json` from a script; load it read-only or work on a copy.
- Finish each package with `.venv/bin/pytest -q`, `cd web && npm run build`, and, if `web/` changed, `npm run dev:demo` + `npm run e2e`. Commit per package.

## Order

| # | Package | Review finding | Depends on | Effort | Spends money |
| --- | --- | --- | --- | --- | --- |
| P1 | Value kinds; reversible "implausible" | 9 | — | half a day | no |
| P2 | Confirm both sides before closing | 5 | — | half a day | no |
| P3 | Backtest hygiene (dates, citations at the cutoff, cache key) | review "debatable" | — | half a day | no |
| P4 | More than one value per dimension | 2 | P1 | 1–2 days | no |
| P5 | Papers without an abstract, placed from their titles | 1 | P4 helps, not required | 1 day | no |
| P6 | Detection rate of the prior-work check (measurement) | 3, 4 | P2 | half a day + run | about $1–1.50 |
| P7 | Per-gap likelihood with measured inputs | 4 | P6, first backtest | 1 day | no |
| P8 | Small items from the branch review | — | — | 1 day in total | no |
| P9 | Detector score decision | 10 | first backtest | 1 hour | no |

P1–P3 change what the first live backtest measures, so do them before it. P4 and P5 change the map; rebuild the battery map after them and record the numbers listed under "Validation" at the end.

---

## P1. Value kinds, and a plausibility filter that sets aside instead of deleting

**Problem.** "Simulation only" was in 6 of the battery map's 22 gaps. It describes the absence of something, not a thing a study chooses to do. Catch-all values ("Multiple chemistries", "Multi-state joint estimation", "Other domain") are not research directions either, and they also swallow papers that belong to specific cells. Separately, one model call can delete a cell from a project for good.

**Decisions.**

1. Each dimension value gets a `kind`: `"choice"` (default; a thing a study can set out to do), `"catchall"` (several / other / mixed / general) or `"absence"` (the lack of something: "… only", "none", "not evaluated", "no data"). Only `choice × choice` cells can become gaps. Other values stay on the map and in every count. *Reason:* removing them from the map would hide papers; excluding them from gap search is enough.
2. The kind is proposed at scoping, the user can change it, and a deterministic rule fills it in when it is missing (old projects, manual scoping). *Reason:* the rule makes the behaviour testable and keeps old maps working; the model's proposal catches cases the rule cannot ("Simulation only" is caught by the rule, "Laboratory cycling" versus "Not evaluated" needs judgement).
3. Cells the plausibility filter flags are kept as gaps marked `setAside: "implausible"`, shown in a collapsed list, and can be restored by the user. They are never checked against prior work while set aside. *Reason:* CLAUDE.md says a model's opinion never decides a gap; today it decides in the removing direction and leaves no trace. On the mushroom map it removed "Survey or review × Quantitative experiment", which describes a meta-analysis.

**Changes.**

- `backend/pipeline/base.py`: add
  ```python
  _CATCHALL = re.compile(r"^(other|others|multiple|mixed|various|several|general|hybrid of|combined)\b|\b(other|misc\w*)\b$", re.I)
  _ABSENCE = re.compile(r"\bonly$|^(no|none|not|without|un\w+ed)\b|\bnot (evaluated|stated|reported|applicable)\b", re.I)
  def value_kind(value: dict) -> str:   # stored kind if valid, else the rule on the label, else "choice"
  ```
  Check the rule against the stored maps before fixing the patterns: it must classify "Simulation only", "Multiple chemistries", "Other domain", "Not evaluated", "No data" as non-choice, and must leave "Hybrid physics-informed", "Mixed methods", "Non-IID across sites", "Unsupervised …" as `choice`. Adjust the patterns until both lists hold; put both lists in the test. "Multi-state joint estimation" is a judgement call the rule will not catch; that is what the model's proposal and the user's toggle are for.
- `backend/pipeline/scope.py`: values in `SCHEMA` become `{"label": string, "kind": enum}` (accept a bare string too, for cached answers); add to the prompt: "Mark a value `catchall` if it groups several or other cases, `absence` if it describes something missing; everything else is `choice`. Prefer values that are choices." Store `kind` on each value. Same for `split.suggest` in `backend/pipeline/split.py` (new values default to `choice`).
- `backend/pipeline/conversation.py`: the dimensions card passes `kind` through; the summary lists non-choice values in a note: "“Simulation only” describes something missing, so it is shown on the map but not used to look for unstudied combinations."
- `backend/pipeline/detect.py` → `find_cells`: skip a cell when either value's `value_kind` is not `choice`. Keep the papers in `counts` (totals and expected values are unchanged).
- `backend/pipeline/detect.py` → `filter_implausible` and `run`: stop writing `project.implausible` and stop dropping cells. Flagged cells become gaps with `setAside: "implausible"`, `verdict: "unverified"`, and are excluded from `MAX_STORED` ranking competition (store them after the kept ones). Honour an existing `project.implausible` list by converting it on the next detect run. A gap whose id is in `project.restored` (list of gap ids) is never set aside again.
- `backend/pipeline/tribunal.py` → `run`: skip gaps with `setAside`.
- `backend/api/gaps.py`: `POST /api/gaps/{id}/restore` clears `setAside`, appends the id to `project.restored`. Ownership check as on the other gap routes.
- Types: `DimValue.kind?: 'choice' | 'catchall' | 'absence'`; `Gap.setAside?: 'implausible'`.
- Web: in the scope editor (manual scoping and the summary card) a small select per value: "A choice / Groups several cases / Describes something missing". In the gap list, a collapsed section "Set aside as implausible (n)" with a "Restore" button per row; set-aside gaps are excluded from counts and from the map's gap marks. Demo data: give one seed value a non-choice kind and one seed gap `setAside`.

**Tests.** The two label lists above; `find_cells` never returns a cell with a non-choice value while the value's papers still count in `pairTotal`; a flagged cell is stored set aside, survives a rerun, is skipped by the prior-work check, and stays restored after restore + rerun; an old project with `implausible` entries converts.

**Done when** the battery map's dimensions, run through `value_kind` with no stored kinds, exclude "Simulation only" and "Multiple chemistries" from gap search.

---

## P2. Confirm both sides before a gap is closed

**Problem.** The second look asks about the side a candidate is *missing*. The side the general extraction assigned is trusted as is, and that is where the wrong closes came from: a thesis closed "Incremental capacity × Simulation only" although it also ran ageing experiments; a paper closed "Model-based × Real-world or field data" with one sentence serving both values. Closing is the decision with the least recourse (the gap drops to the bottom), so it deserves the stricter test.

**Decisions.**

1. A candidate closes a gap only if **both** values pass the direct question with answer `does` and an exact quote. For a side the extraction already assigned, the question is asked anyway. *Reason:* one mechanism, already tested, two more small calls per gap at most.
2. Only candidates that would close are confirmed (not every half-match), at most `CONFIRM_TOP = 5` per gap, most cited first. If none of them survives, the next ones are tried until the list is empty. *Reason:* cost stays bounded; the verdict cannot flip to "open" merely because confirmation was capped.
3. A candidate that fails confirmation on one side becomes `partial` if that side's answer is `mentions`, otherwise `none`.
4. The number of confirmed closing papers is stored and shown ("Already studied by 4 papers" / "by 1 paper"). *Reason:* one closing paper and five are different strengths of evidence, and P7 uses the count.
5. This does not solve claims that are false in the abstract itself ("real-world driving data (FUDS)"). Accept and document it; P1 removes the "only"-type values where presence cannot establish the claim.

**Changes.**

- `backend/pipeline/recheck.py`: `read_and_match(..., confirm: bool = False)`. With `confirm=True`, after the existing pass, for rows whose kind is `closes`: for each side that is covered by `facets` (not by `also`), call `ask_value` and store the answer in `extraction["confirmed"][dim] = {"value", "answer", "text", "span"}` (or `{"value", "answer": "no"}` when there is no verified answer). `covers()` gains a keyword `strict: bool`: in strict mode a facet counts only if `confirmed[dim].answer == "does"`; an `also` entry with `does` already counts. `match_kind(extraction, cell, strict=False)`. Batch the confirmation questions per (dim, value) across candidates, as the first pass does.
- `backend/pipeline/tribunal.py` → `judge`: call with `confirm=True` and use strict matching; implement the cap and the "try the next ones" loop there. `facts_for` prefers the confirmed quote over the extraction's quote. Store `closingPapers: n` in the gap's `tribunal` object and on the gap (`Gap.closingPapers?: number`).
- `check_challenge` and `watch.check_gap`: `confirm=True` as well (a user's DOI and a new paper must meet the same bar).
- `eval/backtest.py` ground truth: `confirm=True`. Planner: +2 LLM calls per gap in `check_llm`, +2 per cell in ground truth.
- Web: the "Probably already studied" explanation says "by n papers" when `closingPapers` is present (`bandBasis` in `generate.ts` and `band_basis` in `confidence.py`, kept identical).
- Fake handler: `recheck.value` already answers by label words; no new task.

**Tests.** A candidate with both facets whose text supports only one is not a closer; with one true closer among six candidates and `CONFIRM_TOP = 5` ordered so the true one is sixth, the gap still closes; a failed confirmation call (handler raises) leaves the candidate unconfirmed and the gap not closed, and the log says the check could not finish rather than "still open" if *every* confirmation failed.

---

## P3. Backtest hygiene

Three leaks or stale-result risks in `eval/backtest.py` and what it calls. None is large; all are cheap, and an examiner will ask.

1. **Undated papers.** `harvest._in_window` lets a paper with an empty `publicationDate` through when its year equals the cutoff year. With `until` set, a paper with no date and `year >= until.year` must be dropped. Tighten the assertion in `backtest.py` (around the "map holds nothing after the cutoff" check) to compare dates, and to fail on undated papers in the cutoff year.
2. **Citations as of today.** `cited_by_count` is today's number; the pipeline uses citations to pick snowball seeds, prune the harvest, order abstract fills, pick neighbours and choose the deciding paper. In a backtest that is information from after the cutoff.
   - Add `counts_by_year` to `SELECT` in `backend/sources/openalex.py`; `normalize` stores `citationsByYear: {year: n}`.
   - `backend/pipeline/base.py`: `def citations_as_of(paper, until: str | None) -> int`: with no `until`, `paper["citations"]`; otherwise `citations − Σ citationsByYear[y] for y >= until.year`, floored at 0. *Known approximation:* OpenAlex gives about ten years of yearly counts and the cutoff year is removed whole, so the result slightly undercounts. That errs on the safe side.
   - When a paper is stored during a build with `ctx.until`, write `citations = citations_as_of(...)` once (in `paper_doc` / where candidates are normalised in `tribunal.gather_candidates` and `screen.add_cited_works`), so every later use is already clean. Do not change behaviour when `until` is None.
   - `FakeOpenAlex` corpus entries have no `citationsByYear`; the helper must treat it as empty.
3. **Ground-truth cache.** `ground_truth.json` is reused by `(cutoff, end)` only. Store `dimsHash = sha1(json.dumps(dims, sort_keys=True))` and a `matcher` version string (`"second-look-confirm-1"`; bump it when matching changes) in the file; on load, discard the cache if either differs and say so in the log.

**Tests.** A corpus paper with no date in the cutoff year is absent from the frozen map; `citations_as_of` by hand (`citations 100`, `{2025: 30, 2024: 20, 2023: 10}`, `until 2024-06-01` → 50); a cache written with other dims is ignored.

---

## P4. More than one value per dimension

**Problem.** A paper that predicts both state of health and remaining useful life gets one target. It then does not count toward "X × Remaining useful life", and that cell can look empty. On the battery map a joint SOH-and-RUL paper sat under "Multi-state joint estimation" while "Incremental capacity × Remaining useful life coupling" was reported as a gap.

**Decisions.**

1. Keep `facets: {dim: value}` as the paper's **primary** value and add `alsoFacets: {dim: [value, …]}` with `alsoEvidence: {dim: {value: {"text", "span"}}}`. *Reason:* about twenty modules read `facets`; a list-valued `facets` would touch all of them and the API contract at once. With a separate field, only the places that decide whether a cell is empty have to change, and everything else keeps working on the primary value.
2. Secondary values come from two sources: (a) the extraction may return a second value for a dimension, with its own quote; (b) the detection re-read, extended as in decision 4. At most two secondary values per dimension.
3. A paper counts in a cell if, for each of the two dimensions, the cell's value is its primary or one of its secondary values. Consequences to implement consciously:
   - A paper can add 1 to more than one cell of a pair. The pair's table total is then larger than the number of papers. Use the **table total** for the chance-expected count (it must be consistent with the row and column sums) and the **number of distinct papers** in the text shown to users ("0 of N papers that state both …").
   - Fill share and `mapped_papers` (≥ 2 dimensions stated) are unchanged: they count dimensions, not values.
4. The detection re-read currently asks only papers whose other dimension is *unassigned*. Extend it: in a second round, for the cells that survived the first, also ask papers whose other dimension is assigned to a **different** value. A `does` answer adds a secondary value. Cap per cell with the existing `RECHECK_PAPERS`, most cited first. *Reason:* this is the case in the problem statement, and restricting it to surviving cells keeps the cost near 12 cells × ~30 papers ÷ 8 per call ≈ 45 calls.
5. The prior-work check needs no change in logic: `recheck.covers` already accepts a value found by the second look when the assigned value differs. Only teach it to read `alsoFacets` for map papers.

**Changes.**

- `backend/pipeline/base.py`:
  ```python
  def paper_values(paper, dim_id) -> list[str]      # primary first, then alsoFacets[dim_id]
  def has_value(paper, dim_id, value_id) -> bool
  ```
- `backend/pipeline/extract.py`: prompt: "If the paper clearly has two values of one dimension, give both, each with its own quote; the first is the main one." `_verify`: the first verified value per dimension goes to `facets`/`facetEvidence`, a second one to `alsoFacets`/`alsoEvidence` (the current `dim in out["facets"]` skip becomes "second value"). Unknown ids or unverified quotes are dropped as now. `run` saves the two new fields. Update the contract docstring.
- `backend/pipeline/detect.py`: `find_cells` iterates `paper_values` for both dimensions (nested loop; `tot_*`, `rec_*`, `oa_*` per value as now). Track `pairPapers` (distinct papers stating both dimensions) next to `pairTotal` (table sum); `cell_gap` uses `pairPapers` in the claim and grounds, `pairTotal` only for `expected`. `reread_cells`: second round as in decision 4; a `does` answer appends to `alsoFacets`/`alsoEvidence` (db update with `$addToSet` and `$set` on the evidence path) and sets `facetSource.<dim>` only when it fills an unassigned dimension.
- `backend/pipeline/recheck.py` → `covers`: also true when `value_id in (extraction.get("alsoFacets") or {}).get(dim_id, [])`.
- `backend/pipeline/tribunal.py` → `neighbours`, `backend/pipeline/report.py` → `gather_evidence`, `backend/api/gaps.py:63`: use `has_value`. In `gather_evidence`, quote the evidence for the matching value (primary or secondary).
- `backend/api/projects.py` (cell counts near line 256 and the cell listing near 265): use `paper_values` / `has_value`. `StageContext.snapshot` in `base.py` likewise, so the live build map agrees with the final one.
- `backend/store/views.py`, `models.py`, `types.ts`, `docs/API.md`: `Paper.alsoFacets?: Record<DimId, ValueId[]>`.
- Web: `cellCounts` in `generate.ts` and the cell filter in `MapView.tsx:309` use the same rule (add a small `paperValues(p, dim)` helper in `generate.ts`). In the paper list of a cell, show a paper's other value in muted text ("also: Remaining useful life coupling") so a paper appearing in two cells is not a surprise. Demo generator: give roughly one paper in ten a secondary value.
- Leave on the primary value only, deliberately: `split.py` and `api/refine.py` (splitting re-reads the affected papers anyway), `conversation.py` sampling, `assistant_context.py`, `export.py`, `eval/baselines/linkpred.py`. `eval/score_gold.py`: a pipeline paper with a secondary value counts as correct if either value equals a gold value; add that and a test (the gold side already allows `a|b`).

**Tests.** Extraction returns two values → primary + secondary with separate exact quotes; a cell is not reported when only a secondary value fills it; `pairPapers` versus `pairTotal` on a hand-built example (3 papers, one with two values → table total 4, papers 3, and the expected count computed from 4); API cell counts equal web `cellCounts` on the same fixture; second-round re-read adds a secondary value and never overwrites a primary one.

**Risk to watch.** Models over-assign second values when allowed to. After the battery rebuild, read 20 secondary values with their quotes; if more than about one in five is wrong, restrict source (a) to the re-read only (drop the extraction prompt change) and keep the rest.

---

## P5. Papers without an abstract, placed from their titles

**Problem.** On the battery map 78 of the 165 missed core papers were returned by a search and dropped because OpenAlex has no abstract (mostly Elsevier). Many of their titles state two values outright: "State of health estimation for Li-Ion battery using incremental capacity analysis and Gaussian process regression".

**Decisions.**

1. Only abstract-less papers with evidence of importance are kept: those on the citation list (`screen.add_cited_works`, currently counted as `noAbstract`) and the harvest's still-pending results, most cited first, up to `TITLE_ONLY_MAX = 200` (env). *Reason:* a title is thin evidence for relevance; restricting to papers the field cites keeps the false-relevant rate down and the cost bounded.
2. They are stored with `abstract: ""`, `abstractSource: "none"`, `titleOnly: true`, and go through the same screen → extract path. The evidence text is the title, so every quote is an exact substring of the title. Claims and limitations are not extracted from titles.
3. Screening a title alone is weaker. A title-only paper is relevant only if the screen says so **and** the extraction places it on at least two dimensions (so it lands on the map with quoted evidence). Otherwise it is stored as not relevant with `relevanceWhy: "title only, not enough to place"`.
4. They count toward cells (a title that states the combination is real evidence that it has been studied) but are **excluded** from: fill-share denominators, the coverage estimate's population, the recurring-limitations detector, and the pool of papers asked in the detection re-read (there is nothing more to read).
5. When a Semantic Scholar key is present, abstract fill runs first as now; only what is still abstract-less becomes title-only. The two fixes are complementary.
6. The interface marks them: a "Title only" tag in paper lists, and one sentence under the map: "n papers are placed from their titles because no abstract is available."

**Changes.**

- `backend/pipeline/harvest.py`: after the final `fill_abstracts`, instead of discarding `pending`, keep the top `TITLE_ONLY_MAX` by `citations_as_of` (P3) as title-only documents (`paper_doc` with `abstract=""`, channels from their hits). Log: "Kept n frequently cited papers that have no abstract; they will be placed from their titles where the title allows."
- `backend/pipeline/screen.py`: `_prompt` must not print an empty abstract line as if it were content; for title-only papers write `(no abstract available)`. `add_cited_works`: in-window listed works without an abstract are inserted as title-only (within the cap) instead of only counted; keep `noAbstract` as the count of those not kept.
- `backend/pipeline/extract.py`: `_prompt` likewise. In `run`, after saving, apply decision 3: for `titleOnly` papers with fewer than two verified values set `relevant: False` and the reason above.
- `backend/pipeline/detect.py`: `split_by_fill` gets papers with `titleOnly` filtered out; `reread_cells` skips them; `group_limitations` is unaffected (they have none).
- `backend/pipeline/coverage.py`: exclude `titleOnly` papers from every set.
- `backend/pipeline/tribunal.py`: `rank_candidates` drops abstract-less candidates today. Keep that for now (decision: the prior-work check reads abstracts only; widening it is a separate question once P6 gives a detection rate).
- Types/API/web: `Paper.titleOnly?: boolean`; tag and sentence as in decision 6; `Project.titleOnlyCount?` is not needed, count on the client.

**Tests.** A pending result with no abstract and a title stating two values ends on the map with two title quotes; one whose title states one value ends not relevant with the reason; title-only papers do not change the fill share or coverage; quotes for title-only papers are substrings of `title + "\n"`.

**Done when** a battery rebuild shows the count of title-only papers on the map and at least some of the missed core titles listed in METHOD_REVIEW finding 1 among them.

---

## P6. Measure the prior-work check's detection rate

**Why.** The likelihood formula needs "if work on this combination exists, how often does the check find it?". The old figure (coverage × extraction accuracy) was the wrong quantity and was contradicted by the outcomes. It can be measured directly and cheaply.

**Design.** Use combinations that are known to be studied: cells of a built map that hold papers. For such a cell, pretend it is a gap and run the real check; the map's own papers are excluded from candidates as always, so the check has to find *other* work on the combination, exactly as it must for a real gap.

- New `eval/sensitivity.py`, CLI `python -m eval.sensitivity run --project <id> --n 30 [--dry-run]`.
- Sampling: only `choice × choice` cells (P1) of usable pairs. Stratify by how many map papers the cell holds: 1, 2–3, 4–9, 10+; draw `n/4` from each stratum (fewer if a stratum is small), fixed seed. *Reason:* real gaps resemble sparsely populated cells, where less other work exists to be found; one pooled rate would be dominated by busy cells and overstate the rate. Report the rate per stratum and use the **1-paper stratum** rate as `s` for P7 (with its Wilson interval), falling back to the 1–3 strata pooled if it has under 10 cells.
- For each sampled cell: build a synthetic gap dict (`cell`, `_id`, `kind: "empty-cell"`), call `tribunal.check_gap`-equivalent logic against a scratch database (copy the project and its papers into a `mongomock` database as the tests do; never the real store), with `map_papers` = the project's mapped papers. Record verdict, number of confirmed closing papers, candidates read.
- Output `eval/results/sensitivity_<project>.json`: per cell (cell, stratum, verdict, closingPapers), per stratum (n, closed, partial, open, rate, Wilson low/high), and `s`.
- `--dry-run` prints planned requests: per cell about 16 OpenAlex requests and about 10 model calls (queries 1, screening 2, extraction 2–3, second look and confirmation 3–4, explanation 1). For 30 cells: ≤ 480 OpenAlex requests and ≤ 300 model calls, roughly $0.80 + $0.30. Ask before running live.
- The same run gives a first number for wrong verdicts in the other direction only by hand: read the "open" results in the 1-paper stratum and note whether the single map paper is really alone.

**Tests** (offline, fake corpus): sampling is stratified and deterministic; the map's own papers never appear among candidates; the output arithmetic by hand on a three-cell fixture.

---

## P7. Likelihood per gap, from measured inputs

**Goal.** Replace the band with a percentage only when its inputs are measured, and make the number differ between gaps.

**Model.** For an unstudied-combination gap with chance-expected count `e` (stored on the gap; with P4 it comes from the table total):

1. Before any check. Let π₀ be the share of reportable empty combinations that are truly unstudied. An empty cell is either truly unstudied, or studied but unseen by the map; if studied, the chance of seeing no paper is taken as `exp(−e)`.
   `P0 = π₀ / (π₀ + (1 − π₀)·exp(−e))`
2. After the check found nothing ("open"), with detection rate `s` from P6:
   `P = P0 / (P0 + (1 − P0)·(1 − s))`
3. After a "partly open" verdict. Treat the near-miss as evidence with a likelihood ratio `λ = P(partly open | studied) / P(partly open | unstudied)`, estimated from the backtest (gaps that later got filled versus not, among checked gaps):
   `P = P0 / (P0 + (1 − P0)·λ)`, with `λ` clamped to at least 1. Until λ is measured from at least 20 partly-open gaps, keep the band "Uncertain" for these and show no number.
4. After "already studied" with `k` confirmed closing papers (P2), with `f` the per-paper chance that a confirmed closer is wrong (measured by reading a sample of closers by hand; see below):
   `P = P0·f^k / (P0·f^k + (1 − P0))`, floor 0.01. This replaces the fixed 0.03.

**Honest limits to state in the report.** `exp(−e)` assumes papers land in cells independently and that unstated values are missing at random; METHOD_REVIEW finding 2 shows the second assumption is false, which is why π₀ is fitted on outcomes rather than assumed. The number is a calibrated score, to be judged by its reliability diagram, not a derivation from first principles.

**Parameters file** `eval/results/likelihood.json`:
```json
{"pi0": 0.0, "s": 0.0, "lambda": null, "f": 0.0,
 "n": {"backtestGaps": 0, "sensitivityCells": 0, "partial": 0, "closersRead": 0},
 "fittedOn": "YYYY-MM-DD", "sources": ["…"]}
```

- `s`: from P6.
- `f`: read 30 confirmed closers by hand (title, abstract, the two quotes), mark right/wrong; `f = wrong / 30` with a floor of 1/31. Record the sheet in `eval/results/closers_read.csv`.
- `π₀`: new `eval/fit_likelihood.py`. Input: backtest `predictions_pipeline.csv` rows that were checked, with `expected`, verdict, and outcome (1 = still open at the horizon). With `s` and `f` fixed, choose π₀ on a grid 0.02…0.98 minimising the Brier score of `P` against the outcome over "open" and "already studied" gaps. Report the Brier score, the base-rate Brier score and the reliability table. Fit on some episodes and report on others once there are at least three episodes; with one episode, say plainly that the fit and the test share data.
- Requirement for showing a percentage: the file exists and `n.backtestGaps ≥ 30` and `n.sensitivityCells ≥ 20`. Otherwise the band stays (current behaviour).

**Changes.**

- `backend/pipeline/confidence.py`: `load_likelihood()` (same tolerant pattern as `load_priors`), `gap_probability_v2(gap, params)` implementing 1–4, and `gap_probability` uses it when parameters qualify, else the current function. Store on the gap `confidence = {"model": "v2", "expected", "pi0", "s", "lambda", "f", "closingPapers", "measured": true}` so the report can explain itself. Keep `rank` = score × probability × feasibility.
- `web/src/data/generate.ts`: mirror exactly; `Confidence` type gains the new optional fields. The band remains the display when `confidence.measured` is not true. When it is, show "About 70% likely still open" with the explanation: how many papers were expected by chance, what the check found, and "Calibrated on n gaps from the backtest."
- `eval/backtest.py`: write `expected` and `closingPapers` into the predictions CSV (needed by the fit); the no-prior-work ablation uses `P0`.
- Remove `PRIORS` only after v2 is live for every gap kind; recurring-limitation gaps keep the old path (they have no `e`).

**Tests.** Each of the four formulas by hand; monotonicity (larger `e` → larger `P`; larger `k` → smaller `P`; larger `s` → larger `P` for "open"); Python and TypeScript agree on a shared table of cases (put the table in a JSON fixture read by a pytest and, for the web side, assert in `e2e/run.mjs` or a small node script run by `npm run build`'s test step if one exists; otherwise keep the fixture and a comment pointing to it in both files); the display falls back to the band when counts are below the thresholds.

---

## P8. Small items from the branch review

Each is independent. "Decision" says what to do; none needs further design.

1. **Quoted passages inside model-written explanations** (`tribunal.explain` → `closedBy.why` / `rebuttal.why`, watch events; `api/assistant.py` → `clean_text`). Decision: after the model answers, find every passage in curly or straight double quotes of 12 characters or more; if `find_span(source, passage)` fails for the cited paper's `title + "\n" + abstract`, replace the whole explanation with the existing template (for `explain`) or drop the sentence containing it (assistant). Shorter quoted fragments are names of values and are left alone. Test with an explanation that invents a quote.
2. **Two answers in flight in the scoping conversation** (`backend/api/conversation.py`). Decision: an `asyncio.Lock` per project id in a module-level dict around read–advance–write; a second request waits. (Single process; no version field needed.) Test: two concurrent answers both end up in the stored state.
3. **A failed build always returns the project to "scoping"** (`backend/jobs/runner.py`, failure path). Decision: remember the status at build start on the job (`statusBefore`); on failure restore it, except that a project that was `scoping` stays `scoping`. `POST /scope` on a `ready` project stays refused.
4. **A rebuild forgets a gap closed by a user's paper** (`detect.run`). Decision: when a gap id existed before with `closedBy` and a `challenges` document in state `done` for that id, carry `verdict`, `closedBy`, `closingPapers` and `pOpenOverride` over, and mark `userClosed: true`; the prior-work check skips gaps with `userClosed`. Test with a rerun.
5. **One HTTP 400 turns structured output off for a provider until restart** (`backend/llm/router.py:105`). Decision: switch off only if the retry in plain JSON mode succeeds; if the retry also returns 400, restore `json_schema = True` and raise `LLMError` (the prompt, not the schema, was the problem).
6. **Build page can stay on "building"** (`web/src/pages/Build.tsx`, `done` handler). Decision: retry the refetch three times, one second apart; then show "The map is ready. Reload the page to open it." with a link, instead of nothing.
7. **"the ten that were checked"** (`Dossier.tsx`, `assistant.ts`). Decision: say "the ones that were checked", no number.
8. **Stale stored project.** `growth-of-mushrooms-afyx` in `data/store.json` has the button text as its topic. Decision: do not script a fix; delete it from the interface.

---

## P9. Detector score: decide after the first backtest

Run the backtest episode three times on the cached build with `DETECTOR=neighbour`, `factorization`, `blend` (detection onward only; the harvest and extraction are cached, so this costs little). Compare Precision@5 and the "novel" variant.

- If `blend` is not better than `neighbour` by at least one hit in five on two episodes, replace the score with a function of the chance-expected count alone, `1 − exp(−e)`, times the existing growth factor, and remove `factorize.py` and the `scores` field from gaps, the types and the report.
- Also stop dividing by the maximum over all pairs (`_norm` in `detect.py`): it makes one dense pair set the scale for the others. `1 − exp(−e)` is already between 0 and 1.
- Record the three rows in `eval/results/` and one sentence in the report either way.

---

## Validation after P1, P2, P4 and P5

Rebuild the battery topic (same dimensions, same window; about $0.40–0.60 with the extra calls) and record, next to the review's "before" numbers:

| Measure | Before (review) | After |
| --- | --- | --- |
| Papers on the map | 226 | |
| Title-only papers on the map | 0 | |
| Share of the citation list found by the searches | 27% | |
| Coverage figure and its method | 37%, pooled | |
| Reported unstudied combinations | 22 | |
| … of which in cells with chance-expected ≥ 3 | 3 | |
| Empty cells expected by chance (shuffle test, 300 runs) | 14.3 | |
| Checked: already studied / partly open / open | 5 / 4 / 1 | |
| Gaps contradicted by a paper on the map (by reading titles) | at least 1 | |
| Model calls and OpenAlex requests; cost | ~175 / ~100; $0.35 | |

The shuffle test and the citation-list check are described in METHOD_REVIEW §6; keep the scripts' logic in `eval/diagnostics.py` (new, small: `shuffle_test(papers, dims)`, `split_test(...)`, `citation_recall(...)`) so the report chapter can call them for every map. That file is worth writing as part of this validation step.

If the rebuilt map reports no gaps at all, that is a valid result for the report (a map at this coverage cannot support claims of absence), and the next lever is coverage: more searches per build (`MAX_SUBQUERIES`), the Semantic Scholar key, and P5.
