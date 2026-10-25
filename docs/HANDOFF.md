# Handoff: start building ResearchLens

Written 2026-10-25 at the end of the design session. Everything below is the state of the repository at that point. Read this, then `docs/PLAN.md`, before writing code.

## 1. Where things stand

| Piece | State |
| --- | --- |
| Design | Done. [Design doc](https://claude.ai/artifact/LEttVHSZzJohQQSJdX4vYC) (Claude Docs): workflow, detectors, prior-work check, P(open), evaluation, state of the art with sources, model stack, toolbox. |
| Build plan | Done. `docs/PLAN.md`: scope for the term, architecture, API, pipeline v1, evaluation, 11-week schedule, team split, budget, risks. |
| Compute request | Done. [Feasibility report](https://claude.ai/artifact/3pesxNEKDtStETwpKeNXZ4): ~200 GPU-hours on one 80 GB GPU + $100–250 API credits, to submit by 2026-11-08. |
| Web UI (`web/`) | Done on demo data. All screens, the research assistant (scripted answers), light and dark themes, mobile layout. `npm run build` and `npm run e2e` pass with no console errors. |
| Backend | Legacy only. The top-level Python files are the old pipeline (top-5 abstracts → LLM gap list). None of the new pipeline exists yet. |
| Deployment | Nothing deployed. |
| Git | All of the above is uncommitted in the working tree, unless someone committed it after this was written. Check `git status` first. |

## 2. Decisions already made (do not reopen without a reason)

**Product**
- Gaps are holes in a user-confirmed map of the field, not LLM guesses. Four kinds: unstudied combinations, conflicting findings, recurring limitations, missing links. This term: unstudied combinations (must), recurring limitations (should), conflicting findings and missing links (stretch).
- Every candidate gap goes through a prior-work check (internally "the Tribunal"). A gap closes only if a found paper's *extracted facets* cover it. The LLM explains the verdict but never decides it, because research shows LLM novelty judgments are unreliable (sources in the design doc).
- P(open) = (1 − π) / ((1 − π) + π(1 − c·r)), where c = search coverage (Chapman capture–recapture over two independent channels), r = extraction accuracy measured on a hand-labelled gold set, π = prior per gap type. Shown to users as "81% likely still open" with a plain explanation.
- Quotes are exact character spans of the source; anything that does not string-match is dropped.

**UI** (already built; keep it)
- Journal look: grayscale figure ink, gaps in an editor's red, Source Serif 4 + Source Sans 3, numbered figure captions, gap reports structured like a short article with references.
- Plain wording everywhere (see CLAUDE.md conventions).
- Research assistant: side panel, answers only from the map in view, cites papers, can change the map (axes, filters). Currently scripted in `web/src/data/assistant.ts`; the real one must keep the same `Reply` shape.

**Platform**
- FastAPI backend + React frontend, deployed online with sign-in. MongoDB Atlas. Neo4j dropped this term. No local ML models in production this term.
- Second search channel = OpenAlex semantic search (`search.semantic`), independent of keyword search; both support year filters, which the backtest needs.
- LLM calls through the existing provider router with JSON-schema output (no more fence stripping); cache every response by prompt hash.

## 3. Decisions still open (resolve in week 1)

- [ ] Exact final demo and report date (plan assumes the week of 2027-01-04).
- [ ] Team members and who owns pipeline / platform / evaluation (PLAN.md §5).
- [ ] Auth provider: Supabase Auth or Clerk.
- [ ] Backend host: Render or Railway (smallest always-on instance).
- [ ] The 3 evaluation topics.
- [ ] Whether IdeaForecastBench data is downloadable; if not, build our own episodes.
- [ ] Submit the GPU/credits request (feasibility report) by 2026-11-08.
- [ ] Dark-mode map ramp: currently inverted (dense cells are light). Keep, or make "darker = more papers" in both themes.

## 4. First tasks for the build session, in order

Each task ends in something that can be checked. Do not start the next until the check passes.

### T1. Commit the current state
Commit the design-session work (web UI, docs, CLAUDE.md, `.env.example`, e2e runner) on a branch, e.g. `redesign/gap-cartography`, and open a PR so teammates can see it.
**Check:** `git status` clean; PR exists.

### T2. Keys and environment
Get a free OpenAlex API key and a Semantic Scholar API key; create `.env` from `.env.example`.
**Check:** `curl "https://api.openalex.org/works?search=test&per-page=1&api_key=$OPENALEX_API_KEY"` returns results without the "shares one free daily budget" notice; a Semantic Scholar search with the key returns 200, not 429.

### T3. Restructure the backend
Create `backend/` as in PLAN.md §2. Move `sources.py`, `llm.py`, `db.py`, `scheduler.py` into it; switch OpenAlex from `mailto` to `api_key`; add `search.semantic` as a second backend. Delete `main.py`, `graph_store.py`, `query.py` (broken). Keep the old `server.py` endpoints working until the new ones replace them, or remove them deliberately.
**Check:** `uvicorn backend.app:app` starts; `GET /api/health` reports Mongo and providers; `pytest backend/tests` passes with recorded fixtures (no network in tests).

### T4. Data models and contract
Pydantic models in `backend/store/models.py` mirroring `web/src/data/types.ts` (Project, Dimension, Paper, Gap, Confidence, Quote, PriorWork, WatchEvent). Collections as in the design doc.
**Check:** a test round-trips a seeded project through Mongo and serialises to the exact JSON shape the web types expect.

### T5. Projects, scope and build skeleton
Endpoints `POST/GET /api/projects`, `POST/PUT /api/projects/{id}/scope`, `POST /api/projects/{id}/build`, `GET /api/projects/{id}/build/events` (SSE). The job runner runs stages in order, stores progress in Mongo, and can resume a crashed build from its last finished stage. Stages may be stubs at first.
**Check:** curl the SSE endpoint and see stage events; kill the server mid-build, restart, and see it resume.

### T6. Web talks to the API
Add `web/src/api/client.ts`. Replace the demo store's functions behind a flag: `VITE_DEMO=1` keeps today's behaviour, otherwise the real API is used. Start with maps list, scope and build screens.
**Check:** with the backend running and `VITE_DEMO` unset, creating a map goes through the API and the build screen shows SSE progress; with `VITE_DEMO=1`, `npm run e2e` still passes.

### T7. Deploy the skeleton
Frontend on Vercel, backend on the chosen host, Atlas connected, CORS limited to `WEB_ORIGIN`.
**Check:** the public URL loads the UI and `/api/health` is green.

After T7, follow the week-by-week schedule in PLAN.md §5 (harvest, extract, detect, prior-work check, P(open), reports, auth, evaluation).

## 5. Contracts the backend must honour

- **Types:** `web/src/data/types.ts`. Field names and enums are what the UI renders. Gap kinds: `empty-cell | bridge | contradiction | persistent`. Verdicts: `open | partial | closed | unverified`.
- **Gap ranking:** `rankGap` in `web/src/data/generate.ts`: detector score × P(open) × (0.5 + feasibility/2).
- **P(open):** `pOpen` in `web/src/data/generate.ts` (same formula as section 2). A found closing paper sets `pOpenOverride`.
- **Cells:** a gap appears on the map only if `gap.cell` has exactly the two displayed dimension ids as keys.
- **Assistant reply:** `Reply` in `web/src/data/assistant.ts`. Text with blank-line paragraphs, `- ` bullets, `**bold**`, `[n]` citation markers matching `sources[n-1]`; optional `links` and `command` (`{type:'axes', x?, y?}` or `{type:'filter', kind}`).
- **Build events:** the build screen shows stage, papers found, papers mapped, possible gaps, gaps checked, a year histogram, partial cell counts and log lines. Emit those in the SSE stream.

## 6. Pitfalls found during the design session

- **OpenAlex without a key** works but shares $0.10/day per IP; `mailto` no longer helps. The current `config.py` will hit this immediately.
- **Semantic Scholar without a key** returns HTTP 429 even for a single request.
- **React effects** must not return a value: `useEffect(() => window.scrollTo(0,0))` broke rendering in headless Chromium. Use block bodies.
- **Headless screenshots** with `--virtual-time-budget` do not advance `requestAnimationFrame`, so the build animation never finishes there. Use `npm run e2e` (real time) for flows.
- **Layouts** that change with the assistant panel open use container queries (`container-type: inline-size` on the page root), not media queries.
- **Demo data** is generated deterministically from seeds (`web/src/data/seed.ts`, `generate.ts`); `holesFor` in `store.tsx` forces a few empty cells so demo maps have gaps.
- **Fonts** load from Google Fonts; offline demos fall back to Georgia and system sans.
- **The old `requirements.txt`** lacks `llama_index` (used only by the broken files) and still lists `neo4j`; clean it up during T3.

## 7. Kickoff prompt for the next session

> Read `CLAUDE.md`, `docs/HANDOFF.md` and `docs/PLAN.md`. We are starting the build. Do task T1 from the handoff, then T2 (I will provide the keys), then T3. Stop after each task and show me the check passing before moving on.
