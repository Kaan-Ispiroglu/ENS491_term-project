# ResearchLens API

JSON over HTTPS; field names are camelCase and match `web/src/data/types.ts`. With sign-in enabled every request carries `Authorization: Bearer <jwt>` (the SSE endpoint also accepts `?token=`); each user sees only their own projects. Errors are `{"detail": "<plain sentence>"}` with a 4xx/5xx status.

## Projects

| Method & path | Body | Returns |
| --- | --- | --- |
| `GET /api/projects` | | `ProjectSummary[]`, newest first |
| `POST /api/projects` | `{topic, goal, window: [y0, y1]}` | `Project` (status `scoping`, `dims` proposed by the scope step; papers/gaps empty) |
| `GET /api/projects/{id}` | | `Project` with `papers` (mapped papers only), `gaps` (ranked, best first), `events` |
| `DELETE /api/projects/{id}` | | `{ok: true}` |
| `POST /api/projects/{id}/scope` | | `Project` with freshly proposed `dims` (only while `scoping`) |
| `PUT /api/projects/{id}/scope` | `{dims: Dimension[]}` | `Project` |
| `POST /api/projects/{id}/build` | | `{buildId}` (starts or returns the running build; status becomes `building`) |
| `GET /api/projects/{id}/build` | | `Job` summary: `{buildId, state, stages: [{name, state}], counters, error?}` or 404 if never built |
| `GET /api/projects/{id}/build/events` | `?after=<seq>` or `Last-Event-ID` | SSE stream, see below |
| `GET /api/projects/{id}/papers?x=&y=` | | `{x, y, counts: {"<xValue>|<yValue>": n}}` |
| `GET /api/projects/{id}/papers?x=&y=&cell=<xValue>|<yValue>` | | `Paper[]` in that cell, most cited first; a paper with two values of a dimension (`Paper.alsoFacets?: Record<DimId, ValueId[]>`, the main value stays in `facets`) is in each cell it fits |
| `POST /api/projects/{id}/visit` | | `{ok: true}`; clears `sinceLastVisit` |

`ProjectSummary` = `{id, topic, goal, window, status, dims, createdOn, builtOn?, coverage, coverageEstimated?, paperCount, gapCount, openGapCount, sinceLastVisit, demo}`.

`Paper.titleOnly?: boolean` is true for a paper that has no abstract and was placed from its title alone (its quotes are from the title); the client shows a "Title only" tag and counts them itself. Such papers are left out of the coverage figure.

`coverage` is an upper bound on the share of the field's papers (those with an abstract) that the searches found: the lowest of a citation-list recall and two overlap estimates. `coverageEstimated` is `false` when none could be computed; `coverage` is then a low working value (0.25) and the UI shows "could not be estimated". `Project` carries the same two fields.

### Build events (SSE)

Each event is `id: <seq>`, `event: <type>`, `data: <json>`. The stream replays everything after `after`/`Last-Event-ID`, then follows live events, and ends after `done` or `error`. A heartbeat comment (`: ping`) is sent every 15 s.

| type | data |
| --- | --- |
| `stage` | `{stage, uiStage, state: "running"|"done"}`; `uiStage` is one of the build screen's steps: `harvest`, `map`, `detect`, `tribunal`, `argue` |
| `counters` | `{found?, mapped?, gaps?, checked?}` (cumulative) |
| `years` | `{counts: {"2021": n, ...}}` (papers found so far by year) |
| `cells` | `{x, y, counts: {"<xValue>|<yValue>": n}}` (mapped papers on the first two dimensions) |
| `log` | `{text}` (plain sentence for the progress notes) |
| `done` | `{projectId}` |
| `error` | `{message}` (plain sentence) |

## Gaps

`DimValue.kind?` (`choice` | `catchall` | `absence`, default `choice`; set at scoping, editable, filled by a label rule when missing) decides whether a value can be part of an unstudied combination: only `choice × choice` cells become gaps, other values stay on the map and in every count. `Gap.setAside?` (`"implausible"`) marks a combination the plausibility check flagged; it is kept in the list, never checked against prior work, and can be restored.

`Gap.closingPapers?` (integer) is how many candidate papers passed the two-sided check (both values answered "does" with an exact quote) on a gap with verdict `closed`; it is a lower bound, because only the first five closing candidates, most cited first, are confirmed unless none of them survives. `band_basis` says "found n papers ..." when it is present.

`Gap.expected?` (number) is how many papers an unstudied combination would hold by chance, written by the gap detection stage on `empty-cell` gaps; a missing value counts as 0. The interface shows no percentage for how likely a gap is still open. It shows a band computed from `verdict` and `expected` (`gap_band` in `backend/pipeline/confidence.py`, `gapBand` in `web/src/data/generate.ts`): `closed` gives "Probably already studied"; `partial` gives "Uncertain"; `open` gives "Likely still open" when `expected` is at least 3, otherwise "Uncertain"; `unverified` has no band ("Not checked yet"). `confidence` and `pOpenOverride` stay on the gap and still drive ranking, with a `partial` verdict ranking at half the open value, but are not shown.

Once `eval/results/likelihood.json` exists and qualifies (at least 30 backtest gaps and 20 sensitivity cells; see `load_likelihood` in `backend/pipeline/confidence.py`), the confidence stage stores a measured figure on checked unstudied-combination gaps: `confidence` gains `model: "v2"`, `measured: true`, `expected`, `pi0`, `s`, `lambda` (null until measured on 20 partly-open gaps), `f`, `closingPapers`, `calibratedOn`, `verdict` and `p`. The interface then shows "About 70% likely still open" and "Calibrated on n gaps from the backtest." instead of the band, recomputing the figure from these inputs (`measuredP` in `web/src/data/generate.ts`; it must agree with `p`). The band stays when `measured` is not true, when `verdict` no longer matches the gap's, and for a partly open gap while `lambda` is null. Cases shared by both implementations: `backend/tests/fixtures/likelihood_cases.json`.

| Method & path | Body | Returns |
| --- | --- | --- |
| `GET /api/projects/{id}/gaps` | | `Gap[]`, ranked |
| `GET /api/gaps/{gapId}` | | `{gap: Gap, projectId, papers: Paper[] (in the gap's neighbouring cells, for the report), candidates: [{paper, year, authors, match}] }` |
| `POST /api/gaps/{gapId}/watch` | `{watched: bool}` | `{watched}` |
| `POST /api/gaps/{gapId}/dismiss` | `{reason}` | `{dismissed: reason}` |
| `POST /api/gaps/{gapId}/restore` | | `{ok: true}`; clears `dismissed` and `setAside`. A gap restored from `setAside` is added to the project's `restored` list so a later gap search never sets it aside again |
| `POST /api/gaps/{gapId}/challenge` | `{doi}` | `{state: "checking"}`; the check runs in the background |
| `GET /api/gaps/{gapId}/challenge` | | `{doi, state: "checking"|"done", outcome?}` |
| `GET /api/flags` | | `{watched: {gapId: true}, dismissed: {gapId: reason}, challenges: {gapId: {doi, state, outcome?}}}` for the user |
| `GET /api/watchlist` | | `{gaps: [{gap: Gap, projectId, topic}], events: WatchEvent[]}` |

## Assistant

`POST /api/assistant` with `{question, projectId?, gapId?, history?: [{role, text}]}` returns the `Reply` shape from `web/src/data/assistant.ts`: `{text, sources: [{label, to?}], links: [{label, to}], command?: {type: "axes", x?, y?} | {type: "filter", kind}, applied?}`. Answers use only the data of the map in view and cite it with `[n]` markers that index `sources`.

## Health

`GET /api/health` → `{ok, mongo, llm: {providers, calls, cacheHits}, openalex, semanticScholar, auth, usageToday}`.

## Questions (clickable cards)

Shared by the scoping conversation, the assistant and map refinement; TypeScript in `web/src/data/conversation.ts`.

`Question` = `{id, kind: "single"|"multi", prompt, why?, options: [{id, label, detail?, evidence?}], allowOther, allowSkip, preselected?: string[], chart?: {kind: "years", counts: {"2021": n}}}`. `evidence` is always counted from real papers (e.g. "27 of 30 papers"), never estimated by a model.
`Answer` = `{selected: string[], other?: string, skipped?: bool}`.

## Scoping conversation

The guided start of a map. A quick sample search (one keyword and one meaning-based search, ~30–60 abstracts) grounds every question.

| Method & path | Body | Returns |
| --- | --- | --- |
| `POST /api/conversations` | `{topic}` | `Conversation` for a new project (status `scoping`, dims empty) with its first question |
| `GET /api/projects/{id}/conversation` | | `Conversation` |
| `POST /api/projects/{id}/conversation/answer` | `{questionId, answer: Answer}` | `Conversation` with the next question, or `next: null` and a `summary`. Answering an earlier question again discards the later questions and answers and continues from there |
| `POST /api/projects/{id}/conversation/finish` | | `Project` with topic, goal, window, dims and exclusions from the summary applied (still `scoping`, ready to build) |

`Conversation` = `{projectId, questions: Question[], answers: {questionId: Answer}, next: questionId|null, summary?: ScopeSummary, sample: {size, years: {"2021": n}}}`.
`ScopeSummary` = `{topic, goal, window, dims: Dimension[], exclude: string[], estimatedPapers, dimFill: {dimId: 0–1}, notes: string[]}`.

Question ids in order (the server may skip one that does not apply): `scope` (single: narrow to a subfield, keep the whole topic, or broaden; options with paper counts from the sample), `goal` (single: thesis / grant / related-work), `window` (single: year ranges, with the sample's year chart), `dims` (multi: candidate dimensions, each with `evidence` = share of sampled abstracts that state it; preselected = the well-stated ones), `exclude` (multi, skippable: kinds of papers to leave out, e.g. reviews, simulation-only).

## Assistant additions

`Reply` may also carry `suggestions: string[]` (follow-up questions shown as chips), `ask: Question` (a clarifying question; the web sends the chosen answer as the next user message) and `actions: ReplyAction[]` with `ReplyAction` one of `{type: "command", label, command}`, `{type: "open", label, to}`, `{type: "watch", label, gapId}`, `{type: "export", label, gapId, format: "bib"|"md"}`.

## Refining a map

| Method & path | Body | Returns |
| --- | --- | --- |
| `POST /api/projects/{id}/split/suggest` | `{dimId, valueId}` | `Question` (multi, allowOther): proposed finer values for that value, each with evidence counted from the papers that have it |
| `POST /api/projects/{id}/split` | `{dimId, valueId, into: string[]}` (labels) | `{buildId}`: replaces the value with the finer ones, re-reads only the affected papers on that dimension, then re-runs gap detection, the prior-work check, the estimate and reports. Progress streams on the usual build events |
| `GET /api/gaps/{gapId}/export?format=md\|bib` | | A downloadable gap report (Markdown) or the reference list of the gap and its neighbouring papers (BibTeX) |
