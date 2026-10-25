# Handoff: ResearchLens after the first build session

Updated 2026-10-26 after the overnight build session (the design-session handoff is in git history, commit 29af7f3). Read this, then `docs/PLAN.md`, `docs/NEEDS_FROM_YOU.md` and `docs/TESTING_TODO.md`.

## 1. Where things stand

| Piece | State |
| --- | --- |
| Design | Done. [Design doc](https://claude.ai/artifact/LEttVHSZzJohQQSJdX4vYC) (Claude Docs). |
| Build plan | `docs/PLAN.md`. Weeks 1–7 of the schedule are implemented in code (not yet evaluated); see §4. |
| Compute request | [Feasibility report](https://claude.ai/artifact/3pesxNEKDtStETwpKeNXZ4): submit by 2026-11-08. |
| Backend (`backend/`) | Full pipeline: scope → harvest (OpenAlex keyword + semantic, year bands, citation snowballing) → screen → extract (quote-verified) → coverage (two-channel estimate) → detect (unstudied combinations over every dimension pair, neighbour + factorization scores, plausibility filter, recurring limitations) → prior-work check (structured facet matching) → confidence → cited reports; nightly watch. REST + SSE API per `docs/API.md`; grounded assistant; JWT sign-in via JWKS (off until a provider is chosen). Offline test suite passes. |
| Live run | One real build ran end to end on 2026-10-25 (details in `docs/TESTING_TODO.md`). A full-size build waits for the OpenAlex key activation. |
| Web UI (`web/`) | Talks to the real API by default; `VITE_DEMO=1` keeps the demo. Build screen driven by SSE; real assistant; gap actions. `npm run build` and the demo e2e pass. |
| Evaluation (`eval/`) | Annotation guide, sample export, κ / F1 / extraction accuracy, calibration plots, backtest harness with 3 example episodes, baselines (legacy pipeline, plain LLM, link prediction), ablations, leakage-control router. Nothing run live yet. |
| Deployment | Docker Compose + Caddy for a VPS (`deploy/README.md`), plus Render/Railway configs and GitHub Actions CI. Not deployed; images never built (no Docker on the dev machine). |
| Guided interaction (2026-10-25, evening) | New maps start with a scoping conversation of clickable question cards (`/new`; old form at `/new/manual`), every option backed by OpenAlex counts or sampled abstracts. The assistant offers follow-up chips, clarifying cards and one-click actions; gap reports and map cells have quick replies; a dimension value can be split into finer ones and re-checked; gap reports export as Markdown/BibTeX. Abstracts missing in OpenAlex are filled from Semantic Scholar (with key) or Crossref. All verified live in the browser. |
| Git | Branch `redesign/gap-cartography`, committed locally, **not pushed** (by request). |
| Legacy code | Removed (`server.py`, `analyze.py`, … are in git history at 29af7f3; the legacy baseline in `eval/baselines/legacy.py` reimplements the old pipeline). |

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
- [ ] Auth provider: Supabase Auth or Clerk (agreed to do sign-in last; the backend accepts any JWKS provider).
- [x] Hosting: a VPS (provider and domain to pick); Docker Compose + Caddy setup is ready.
- [ ] MongoDB: Atlas free cluster or MongoDB on the VPS. Until then the in-memory store with a JSON snapshot works.
- [ ] The 3 evaluation topics (example episodes in `eval/episodes/`: LLM hallucination detection, CRISPR off-target prediction, battery state-of-health).
- [ ] Whether IdeaForecastBench data is downloadable; if not, build our own episodes.
- [ ] Submit the GPU/credits request (feasibility report) by 2026-11-08.
- [ ] Dark-mode map ramp: kept inverted for now (dense cells are light). Keep, or make "darker = more papers" in both themes.

## 4. Tasks

Done in the first build session: T1 (commit; not pushed by request), T2 (keys: LLM keys copied, OpenAlex key requested and waiting for activation), T3 (backend restructure), T4 (models + contract), T5 (projects, scope, build, SSE, resume), T6 (web on the API), and most of weeks 2–7 of the schedule in PLAN.md §5.

Next, in order:

1. **Activate the OpenAlex key** and run a full-size build (`docs/TESTING_TODO.md` §1). Fix whatever the 15-minute target or rate limits reveal.
2. **Human review of gap quality** on that map (`docs/TESTING_TODO.md` §2). This decides whether the scope prompt, the detector or the prior-work matching needs work before evaluation.
3. **T7 deploy** on the VPS (`deploy/README.md`), with Atlas or the snapshot volume.
4. **Choose the auth provider**, then add the web sign-in (backend already verifies tokens; the web client has `setTokenGetter`).
5. **Gold set topic 1** and the first backtest episode (`eval/README.md`).
6. Push the branch and open the PR when the team is ready.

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

### Found during the build session

- **OpenAlex semantic search** (`search.semantic`) allows about one request at a time; parallel calls get HTTP 429. The client serialises them with ~1 s spacing. Semantic search returns at most 50 results.
- **OpenAlex budget**: responses carry `x-ratelimit-remaining-usd`; the client stops with a plain error when it reaches 0. Every request and LLM answer is cached in Mongo (`source_cache`, `llm_cache`), so rebuilding a topic is nearly free.
- **Groq JSON mode** requires the word "json" in the messages; the prompt helper adds it. Cerebras returned HTTP 402 (billing) and NVIDIA retired `gpt-oss-120b` on 2026-09-03; the router cools such providers down for an hour and moves on.
- **Quotes**: the model returns short fragments; extraction widens each verified span to its full sentence (still an exact substring).
- **Agents' tests** use `backend/tests/fakes.py`; a new LLM task without a handler in `backend/tests/fake_handlers/<stage>.py` fails tests with ModuleNotFoundError.

## 7. Kickoff prompt for the next session

> Read `CLAUDE.md`, `docs/HANDOFF.md`, `docs/NEEDS_FROM_YOU.md` and `docs/TESTING_TODO.md`. Run `.venv/bin/pytest -q` and `cd web && npm run build` to confirm the baseline. Then work through HANDOFF §4 "Next", starting with the full-size live build.
