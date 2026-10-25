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
| `GET /api/projects/{id}/papers?x=&y=&cell=<xValue>|<yValue>` | | `Paper[]` in that cell, most cited first |
| `POST /api/projects/{id}/visit` | | `{ok: true}`; clears `sinceLastVisit` |

`ProjectSummary` = `{id, topic, goal, window, status, dims, createdOn, builtOn?, coverage, paperCount, gapCount, openGapCount, sinceLastVisit, demo}`.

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

| Method & path | Body | Returns |
| --- | --- | --- |
| `GET /api/projects/{id}/gaps` | | `Gap[]`, ranked |
| `GET /api/gaps/{gapId}` | | `{gap: Gap, projectId, papers: Paper[] (in the gap's neighbouring cells, for the report), candidates: [{paper, year, authors, match}] }` |
| `POST /api/gaps/{gapId}/watch` | `{watched: bool}` | `{watched}` |
| `POST /api/gaps/{gapId}/dismiss` | `{reason}` | `{dismissed: reason}` |
| `POST /api/gaps/{gapId}/restore` | | `{ok: true}` |
| `POST /api/gaps/{gapId}/challenge` | `{doi}` | `{state: "checking"}`; the check runs in the background |
| `GET /api/gaps/{gapId}/challenge` | | `{doi, state: "checking"|"done", outcome?}` |
| `GET /api/flags` | | `{watched: {gapId: true}, dismissed: {gapId: reason}, challenges: {gapId: {doi, state, outcome?}}}` for the user |
| `GET /api/watchlist` | | `{gaps: [{gap: Gap, projectId, topic}], events: WatchEvent[]}` |

## Assistant

`POST /api/assistant` with `{question, projectId?, gapId?, history?: [{role, text}]}` returns the `Reply` shape from `web/src/data/assistant.ts`: `{text, sources: [{label, to?}], links: [{label, to}], command?: {type: "axes", x?, y?} | {type: "filter", kind}, applied?}`. Answers use only the data of the map in view and cite it with `[n]` markers that index `sources`.

## Health

`GET /api/health` → `{ok, mongo, llm: {providers, calls, cacheHits}, openalex, semanticScholar, auth, usageToday}`.
