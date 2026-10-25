# ResearchLens build plan

Plan for building Gap Cartography by the end of the term, as of 2026-10-25. The design behind it is the design doc ("ResearchLens — Gap Cartography Design", Claude Docs); the UI already exists in `web/` on demo data.

**Constraints:** end of this term (assumed final demo and report in the week of 2027-01-04; confirm the exact date) · team of 2–4 · small budget (tens of dollars a month, one GPU available for fine-tuning) · must be deployed online with sign-in.

**Goal for the term:** a deployed app where a signed-in user maps a real topic, gets gaps checked against the literature with an honest P(open), reads cited gap reports, and asks a grounded assistant; plus an evaluation chapter that backtests the pipeline against baselines with leakage controls.

---

## 1. What "done" means at the end of term

Must have (the demo and the report depend on these):

- [ ] Deployed web app with sign-in; each user sees only their maps.
- [ ] Real pipeline end to end: scope → harvest (2 channels) → extract → detect (unstudied combinations) → prior-work check → P(open) → gap report.
- [ ] Build progress streamed to the build screen; a build of ~500 papers finishes in under 15 minutes.
- [ ] Every quote in a report is an exact span of the source text (verified by string match), every claim cites a paper or a map count.
- [ ] Evaluation: backtest on at least 3 topics plus IdeaForecastBench (or our own episodes if its data is unavailable), against at least 2 baselines, with the known-cutoff leakage control, extraction accuracy on a gold set, and a calibration plot for P(open).
- [ ] Final report and demo.

Should have:

- [ ] Recurring-limitations detector.
- [ ] Real assistant answers through the backend (grounded, cited), same UI.
- [ ] Watchlist with a nightly re-check.
- [ ] Tensor-factorization scoring for unstudied combinations, compared against the neighbour heuristic.

Stretch (only if ahead of schedule):

- [ ] Conflicting-findings detector.
- [ ] Laya fine-tuned on teacher labels for relevance and facet decisions.
- [ ] Small blind usefulness study with 6–10 researchers.
- [ ] Missing-links detector.

Out of scope this term: JEPA-style field forecaster, ORCID import, supervisor sharing, Jev/CDM comparisons, NCM.

---

## 2. Architecture

```
web/ (React, Vite)  ──HTTPS──▶  backend/ (FastAPI)
  static on Vercel                 │  REST + SSE
                                   ├── jobs/        build runner (asyncio tasks, state in MongoDB)
                                   ├── pipeline/    scope, harvest, extract, detect, tribunal, confidence, report, watch
                                   ├── sources/     OpenAlex (keyword + semantic), Semantic Scholar, OpenCitations
                                   ├── llm/         provider router, prompts, JSON schemas
                                   └── store/       MongoDB access
                                        │
                     MongoDB Atlas ◀────┘      Auth provider (JWT)
```

Decisions, with the reason for each:

| Decision | Choice | Why |
| --- | --- | --- |
| Backend host | Render or Railway, smallest paid instance (~$5–7/month) | Free tiers sleep, which kills long builds and the nightly job |
| Frontend host | Vercel (free) | Static Vite build; `/api` proxied or called by URL |
| Database | MongoDB Atlas free tier (512 MB) | Already used; ~1,000 papers per map fit easily |
| Neo4j | Dropped for this term | Citation data fits in MongoDB; one less service to deploy and pay for |
| Jobs | In-process asyncio tasks, job state in MongoDB, resumable per stage | No queue service needed at this scale; a crashed build restarts from its last finished stage |
| Second search channel | OpenAlex semantic search (`search.semantic`) | Independent embedding model, no local GPU needed in production; supports year filters for backtests |
| Auth | Supabase Auth or Clerk (Google sign-in), JWT verified in FastAPI | Free tier, no password handling; decide in week 1 |
| LLM | Existing router (Groq, Mistral, Gemini) with JSON-schema output | Free tiers cover ~50–100 calls per build; replace fence stripping |
| Local models in production | None this term | Keeps the server small; heavier models run offline on the GPU for evaluation |

### Repository layout (target)

```
backend/
  app.py                  FastAPI app, routers, CORS, auth middleware
  api/                    projects.py, gaps.py, assistant.py, health.py
  pipeline/               scope.py, harvest.py, extract.py, detect.py, coverage.py,
                          tribunal.py, confidence.py, report.py, watch.py
  sources/                openalex.py, semantic_scholar.py, opencitations.py, cache.py
  llm/                    router.py (from llm.py), schemas.py, prompts/
  jobs/                   runner.py, scheduler.py
  store/                  mongo.py, models.py (pydantic)
  tests/                  unit tests + recorded API fixtures
eval/
  gold/                   annotation guidelines, labelled papers per topic
  backtest.py             episodes, metrics, leakage controls
  baselines/              current pipeline, plain LLM, HindSight-style, link prediction
  results/                CSVs and figures for the report
web/                      existing UI; src/data/store.tsx is replaced by an API client
docs/                     PLAN.md, handoff, report drafts
```

The current top-level Python files move as follows: `sources.py` → `backend/sources/`, `llm.py` → `backend/llm/router.py`, `db.py` → `backend/store/mongo.py`, `scheduler.py` → `backend/jobs/scheduler.py`. Delete `main.py`, `graph_store.py`, `query.py`, `suggest.py`, `knowledge_base.py`, `graph.py`, `analyze.py` and the old `index.html` once the new endpoints exist.

### API (matches `web/src/data/types.ts`)

| Endpoint | Purpose |
| --- | --- |
| `GET /api/projects` · `POST /api/projects` | List maps; create from topic, goal, years |
| `GET /api/projects/{id}` | Project with dims, status, coverage, events |
| `POST /api/projects/{id}/scope` · `PUT …/scope` | Propose dimensions; save the user's edits |
| `POST /api/projects/{id}/build` | Start a build job |
| `GET /api/projects/{id}/build/events` | SSE: stage, counters, log lines, partial cell counts |
| `GET /api/projects/{id}/papers?x=&y=&cell=` | Cell counts for two dimensions; papers in a cell |
| `GET /api/projects/{id}/gaps` · `GET /api/gaps/{id}` | Ranked gaps; one gap report |
| `POST /api/gaps/{id}/watch` · `/dismiss` · `/challenge` | User actions |
| `POST /api/assistant` | Grounded answer; returns the `Reply` shape in `web/src/data/assistant.ts` |
| `GET /api/health` | Mongo, providers, quotas |

---

## 3. Pipeline: what each stage does in v1

| Stage | v1 implementation | Output stored |
| --- | --- | --- |
| Scope | One LLM call proposes 3–5 dimensions with 3–7 values each; user edits | `schemas` |
| Harvest | LLM writes 8–15 sub-queries from the dimensions. Channel A: OpenAlex keyword search. Channel B: OpenAlex semantic search. Year-stratified sampling. One hop of citation snowballing from the 20 most-cited papers. Target 500–1,000 papers | `papers`, `channel_hits` |
| Screen | Batched LLM relevance check, 20 abstracts per call | relevance flag per paper |
| Extract | Batched LLM, 10 abstracts per call, JSON schema: facet value per dimension, claims, limitations, each with a quote. Quotes kept only if they match the abstract exactly | `extractions` |
| Coverage | Chapman capture–recapture over the relevant papers found by A and B | `projects.coverage` |
| Detect | Unstudied combinations: zero cells scored by neighbour density × growth. Plausibility: one batched LLM call over zero cells | `gaps` (candidates) |
| Prior-work check (Tribunal) | For the top 10: 3–5 rephrased searches + forward citations of the cell's neighbours; candidates extracted with the same extractor; a gap closes only if a paper's facets cover the cell | `verdicts` |
| Confidence | P(open) from coverage, extraction accuracy (from the gold set; 0.85 default before it exists), prior per gap type | on `gaps` |
| Report | One LLM call per surviving gap, given only its grounds, quotes and prior work; every sentence must cite; uncited sentences dropped | `reports` |
| Watch (should have) | Nightly: new papers for each watched gap's cell; re-run match; write `watch_events` | `watch_events` |

LLM budget per build: about 1 (scope) + 1 (queries) + 50 (screen) + 50–100 (extract) + 40 (tribunal) + 10 (reports) ≈ 150–200 calls. API budget per build: about 100 OpenAlex searches, within a free key's $1/day for ~10 builds.

---

## 4. Evaluation plan (the report chapter)

1. **Gold sets (weeks 3–5).** 3 topics × 100 papers, two annotators each, facet labels and one limitation per paper. Report Cohen's κ. Use: extraction accuracy (per-dimension F1) and the r in P(open).
2. **Forecasting backtest (weeks 6–8).** Freeze the literature at T, run the pipeline, match predicted gaps against papers published after T. Metrics: Hit@5, Precision@5, time-to-fill. Episodes: IdeaForecastBench if its data is released (check in week 1), else our own 3 topics × 4 cutoffs.
3. **Baselines.** Current ResearchLens pipeline (top-5 abstracts → LLM gap list) and plain LLM without retrieval are required; HindSight-style retrieval-augmented generation and Science4Cast-style link prediction if time allows.
4. **Leakage control.** Known cutoff: run extraction with an open-weight model whose training data ends before T (for example Llama 3.1 8B, cutoff December 2023, with T = 2024-01; verify the model is still served, otherwise run it on the GPU). Retrieval restricted to papers before T via OpenAlex date filters.
5. **Calibration.** Reliability diagram and Brier score for P(open) on gaps whose true status is known from the backtest.
6. **Ablations.** No prior-work check; citation-ranked instead of year-stratified sampling; LLM-opinion verdict instead of structured verdict.

---

## 5. Schedule

Weeks run Monday to Sunday. The end-of-term date is an assumption; shift everything if it differs.

| Week | Dates | Pipeline | Platform | Evaluation |
| --- | --- | --- | --- | --- |
| 1 | Oct 26 – Nov 1 | Get OpenAlex and Semantic Scholar keys; move code into `backend/`; switch OpenAlex to `api_key` | Deploy skeleton: Vercel + backend host + Atlas, `/api/health` live; CI (pytest, typecheck, web build); pick auth provider | Pick 3 topics; check IdeaForecastBench data; draft annotation guidelines |
| 2 | Nov 2 – 8 | Scope + harvest (two channels, year stratification, snowballing) with recorded test fixtures | Job runner, SSE events, project + scope endpoints | Start gold set, topic 1 |
| 3 | Nov 9 – 15 | Screen + extract with JSON schemas and quote verification; coverage | Web: replace demo store for maps, scope and build screens | Gold set topic 1 done; extraction F1 script |
| 4 | Nov 16 – 22 | Detect + plausibility; prior-work check; P(open) | Papers/cells and gaps endpoints; web map and gap list on real data | Gold sets topics 2–3 |
| 5 | Nov 23 – 29 | Gap reports with citation check | Auth + per-user data; deploy v0.1 to the team | **Midpoint review:** one real topic end to end |
| 6 | Nov 30 – Dec 6 | Recurring-limitations detector; fixes from v0.1 | Web gap report on real data; watch/dismiss/challenge | Backtest harness + 2 baselines |
| 7 | Dec 7 – 13 | Tensor-factorization scoring | Real assistant via `/api/assistant`; nightly watch job | Leakage control runs |
| 8 | Dec 14 – 20 | Stretch: conflicting findings or Laya | Hardening: rate limits, retries, quotas in `/api/health` | Calibration + ablations; results tables |
| 9 | Dec 21 – 27 | Buffer (holidays) | Buffer | Optional usefulness study |
| 10 | Dec 28 – Jan 3 | Freeze features | Demo polish, seed demo maps on real data | Write the report |
| 11 | Jan 4 – 8 | — | — | Presentation |

### Splitting the work

- **2 people:** A = pipeline + evaluation, B = platform (API, jobs, auth, deploy, web integration, assistant).
- **3 people:** A = pipeline, B = platform, C = evaluation and gold sets (owns the report's results chapter).
- **4 people:** as 3, plus D = models (tensor factorization, Laya fine-tuning, NLI) and the usefulness study.

Interfaces between streams are the MongoDB collections in section 2 and the types in `web/src/data/types.ts`; change them only by pull request with both owners reviewing.

---

## 6. Budget (small-budget scenario)

| Item | Cost per month | Note |
| --- | --- | --- |
| Backend host (smallest always-on instance) | ~$5–7 | Render Starter or Railway Hobby |
| Frontend (Vercel) | $0 | Free tier |
| MongoDB Atlas | $0 | Free cluster, 512 MB |
| OpenAlex | $0–10 | Free key covers ~10 builds a day; prepay if the evaluation needs more |
| Semantic Scholar | $0 | Free key; request it in week 1 |
| LLM providers | $0–20 | Free tiers first; keep a small paid buffer for evaluation runs |
| Auth provider | $0 | Free tier |
| GPU (fine-tuning, leakage-control runs) | existing | The GPU already available |
| **Total** | **~$5–40** | |

The case with university GPU or research credits is in the separate feasibility report: [ResearchLens — GPU and Credits Feasibility](https://claude.ai/artifact/3pesxNEKDtStETwpKeNXZ4). It recommends requesting about 200 GPU-hours on one 80 GB GPU plus $100–250 in API credits, submitted by 8 November.

---

## 7. Risks

| Risk | Likelihood | Mitigation |
| --- | --- | --- |
| Free LLM quotas run out during evaluation | High | Cache every LLM response by prompt hash; run evaluation on the GPU with an open model; small paid buffer |
| Extraction quality too low for credible gaps | Medium | Gold-set F1 by week 4; tighten schemas and few-shot examples; show measured accuracy in P(open) |
| IdeaForecastBench data not available | Medium | Build our own episodes from OpenAlex with the same protocol |
| Build too slow on free tiers (rate limits) | Medium | Batching, response cache, resumable stages, SSE progress so slowness is visible |
| Deployment memory limits | Low | No local models in production this term |
| Scope creep from the stretch list | High | Midpoint review in week 5 decides which stretch items, if any, start |
| Holiday weeks lose time | High | Week 9 is buffer; the report starts in week 10 at the latest |

---

## 8. Decisions needed in week 1

- [ ] Exact date of the final demo and report.
- [ ] Team members and stream owners.
- [ ] Auth provider: Supabase Auth or Clerk.
- [ ] Backend host: Render or Railway.
- [ ] The 3 evaluation topics (from different fields).
- [ ] Whether to apply for university GPU or credits (see the feasibility report).
