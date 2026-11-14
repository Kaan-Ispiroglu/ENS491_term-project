# Handoff: ResearchLens at the end of the first build day

Written 2026-10-25, end of the build session. Read this, then `docs/NEEDS_FROM_YOU.md` (what is waiting on a person) and `docs/TESTING_TODO.md` (checks still to run by hand). `docs/PLAN.md` still holds the scope, schedule and evaluation plan; `docs/API.md` is the API contract.

> **Update 2026-11-14.** A critical review of the method is in `docs/METHOD_REVIEW.md` (12 ranked findings with evidence from the stored maps; nothing in the pipeline changed yet). Read it before touching detection, the prior-work check, the likelihood figure or coverage. It corrects one statement below: the coverage estimate does **not** lean conservative; it overstates coverage. Waiting on: which findings to fix. Evaluation start (gold-set export, backtest dry run, plain-LLM baseline) and the branch review are still to do.

## 1. Where things stand

The app works end to end on real literature, in the browser, with live services. Branch `redesign/gap-cartography`, all committed locally, **not pushed** (by request). 201 offline backend tests and the web build pass; the demo end-to-end test (`npm run e2e`) passed before the last small fixes and has not been re-run since.

| Piece | State |
| --- | --- |
| Pipeline (`backend/pipeline/`) | Scope → harvest (OpenAlex keyword + meaning-based search with sentence queries, year bands, citation snowballing, missing abstracts filled from Semantic Scholar/Crossref) → screen → extract (every quote an exact sentence of the abstract) → coverage (two-channel estimate) → detect (unstudied combinations over every dimension pair, rarely stated dimensions left out, plausibility filter, recurring limitations) → prior-work check (structured facet matching; the model only explains) → likelihood still open → cited reports → nightly watch. Resumes after a crash at the unfinished step. |
| Speed and cost | A 600-paper build takes **~9 min** and costs **~$0.18 (OpenRouter, Claude Haiku 5.5) + ~$0.17 of OpenAlex's free $1/day**. Free models alone take ~43 min (they are heavily rate-limited); Haiku ends up doing ~90% of calls. |
| Guided interaction | `/new` is a scoping conversation of clickable question cards (scope, purpose, years, dimensions, exclusions); every option shows counts from OpenAlex or sampled abstracts. The old form is `/new/manual`. The assistant has follow-up chips, clarifying cards and one-click actions; gap reports and map cells have quick replies; a dimension value can be split into finer ones and re-checked; gap reports export as Markdown or BibTeX. |
| API (`backend/api/`) | Everything in `docs/API.md`, including SSE build events, conversation, refine/split, export. Sign-in verifies any JWKS provider's tokens; with `AUTH_JWKS_URL` empty everyone is the local user "dev". |
| Web (`web/`) | Real API by default; `VITE_DEMO=1` (`npm run dev:demo`) keeps the self-contained demo, including a demo conversation. |
| Evaluation (`eval/`) | Annotation guide, sample export, κ/F1/extraction-accuracy scoring, calibration plots, backtest harness with 3 example episodes, baselines (old pipeline, plain LLM, link prediction), ablations, leakage-control router. **Nothing run live yet.** |
| Deploy (`deploy/`, `Dockerfile`, `docker-compose.yml`) | Docker Compose + Caddy for a VPS, plus Render/Railway configs and CI. **Not deployed; images never built** (no Docker on this machine). |

### Real maps built today (kept in `data/store.json`)

| Map | Result |
| --- | --- |
| Battery state-of-health (2018–2025), with Haiku | 9 min. 548 papers, 264 placed, 22 + 1 possible gaps, 10 checked: 5 already studied, 4 partly open, 1 open. Best example to show. |
| Hallucination detection in LLMs (two builds) | Free models only, ~43 min. Revealed the rarely-stated-dimension problem (now fixed). |
| Federated learning for medical image segmentation | Built through the new conversation. 866 papers, 212 placed, coverage estimate 79% (after the search-matching change), 4 gaps: 2 already studied, 1 partly open, 1 open. |
| Microplastics in freshwater fish | Conversation drafts only (not built). |

To see them: start the backend (§5) and open http://localhost:5173.

## 2. What we learned today (read before changing the pipeline)

- **Free AI tiers are not enough for a 15-minute build.** Groq and most Gemini models refuse most requests (429/503) under load; Gemini 3.1 Flash-Lite did most of the free work. The router paces each model and waits up to `LLM_MAX_WAIT` for capacity; Haiku is the paid last resort. Your Groq key is shared with the PersonalAssistant project.
- **Dimensions that abstracts rarely state create fake gaps.** "Model Scale" (stated in 17% of abstracts) produced 4 of the top 6 gaps on the first map. Detection now skips dimensions stated in < 40% of mapped papers (`MIN_DIM_FILL`), and the conversation shows each dimension's fill rate before the build.
- **Counts must come from titles and abstracts.** Full-text counts made a "narrower" option count more than the topic. Counts now use OpenAlex's title-and-abstract filter, and narrower options are ANDed with the topic.
- **The prior-work check catches a lot.** On full builds 20–50% of checked gaps were already studied. This is the feature that makes the gaps credible; keep it strict.
- **Missing abstracts are a big loss in engineering and medicine** (602 on the battery topic). Crossref rarely has them (0 of 14 Elsevier DOIs); a Semantic Scholar key should recover many.
- **Coverage estimates** were 37–48% before the meaning-based channel switched to sentence queries and both channels to equal depth; one build since gave 79%. Chapman assumes independent channels, which these are not, so the figure leans conservative.

## 3. Decisions

Made (keep unless there is a reason): gaps come from a user-confirmed map, verdicts are structured (the model only explains), the likelihood formula (1 − π) / ((1 − π) + π(1 − c·r)), exact quotes, the journal look and plain wording (all from the design session; see commit 29af7f3), plus today:

- **VPS hosting** with Docker Compose + Caddy.
- **Claude Haiku 5.5 via OpenRouter** as the paid fallback (key capped at $50 on OpenRouter; ~$0.18 per full build). Remove `OPENROUTER_MODELS` from `.env` to go free-only.
- **Sign-in last**; backend already provider-agnostic.
- **Guided conversation is the default start**; manual setup stays available.

Still open (details in `docs/NEEDS_FROM_YOU.md`):

- [ ] Auth provider: Supabase Auth or Clerk.
- [ ] MongoDB: Atlas free cluster or MongoDB on the VPS (until then: in-memory + `data/store.json`).
- [ ] VPS provider and domain.
- [ ] The 3 evaluation topics; final demo/report date; team and stream owners.
- [ ] GPU/credits request by **2026-11-08**.
- [ ] Whether Haiku should step in only after a free model has been busy for a while (cheaper, slower builds).
- [ ] Dark-mode map ramp.

## 4. Next tasks, in order

1. **Gap quality on a topic you know** (`docs/TESTING_TODO.md` §2 and §8b): build one map through `/new`, mark the top 10 gaps meaningful / trivial / nonsense, spot-check "still open" ones on Google Scholar. This decides whether the next effort goes to dimensions, detection or prior-work matching.
2. **Push and open the PR** so the team can see the work: `git push -u origin redesign/gap-cartography && gh pr create`.
3. **Semantic Scholar key** → re-run the battery build and compare how many abstracts are recovered.
4. **Deploy to the VPS** (`deploy/README.md`): needs the server, a domain, and the MongoDB choice.
5. **Sign-in** once the provider is chosen (backend ready; web needs the provider's sign-in screen and `setTokenGetter`).
6. **Evaluation**: gold set for topic 1 (`eval/README.md`), then the first backtest episode with `--dry-run` first to see request counts.
7. Smaller items: run a split to completion and check the map afterwards; tighten the split-suggestion prompt (it once mixed kinds of values); phone-width check of the new cards; re-run the demo e2e.

## 5. Running it

```sh
# backend (reads .env; keeps data in data/store.json without MONGODB_URI)
.venv/bin/uvicorn backend.app:app --port 8000
# web, real API                      # web, demo data only
cd web && npm run dev                cd web && npm run dev:demo
# tests
.venv/bin/pytest -q                  cd web && npm run build
```

`.env` holds: Groq, Gemini, Cerebras (billing off), NVIDIA (no working model set), OpenRouter (+ `OPENROUTER_MODELS=anthropic/claude-haiku-5.5`), OpenAlex (activated, $1/day). Every setting is documented in `.env.example`. `/api/health` shows providers, cool-downs and today's OpenAlex spend.

## 6. Contracts

- **Types:** `web/src/data/types.ts` (maps, papers, gaps) and `web/src/data/conversation.ts` (question cards); backend models mirror them in `backend/store/models.py`. Gap kinds `empty-cell | bridge | contradiction | persistent`; verdicts `open | partial | closed | unverified`.
- **API:** `docs/API.md`. Stored fields per collection: `COLLECTIONS` in `backend/store/mongo.py`.
- **Ranking and likelihood:** `rankGap` / `pOpen` in `web/src/data/generate.ts`, mirrored in `backend/pipeline/confidence.py`.
- **Assistant reply:** `Reply` in `web/src/data/assistant.ts` (text, `[n]` citations, sources, links, command, suggestions, ask, actions).
- **Rules every module follows:** `backend/README.md` and `CLAUDE.md` (structured verdicts, exact quotes, everything cites, plain wording, no network in tests, a fake handler for every LLM task).

## 7. Pitfalls

- **OpenAlex:** semantic search allows ~1 request at a time (the client serialises it); keyless use shares $0.10/day per IP; a key works only after its activation email is clicked (the client retries a refused key every 5 min).
- **Semantic Scholar** without a key returns 429; the code skips it silently.
- **LLM providers:** Groq JSON mode needs the word "json" in the prompt (added by `prompts.system`); Gemini puts retry delays in the response body (parsed); Cerebras needs billing; NVIDIA's catalogue changes, so NVIDIA is off unless `NVIDIA_MODELS` is set.
- **`dump()` drops `None` fields**, which suits TypeScript optional fields but not explicit nulls (the conversation endpoint re-adds `next: null`).
- **Long-running Vite dev servers** can serve stale modules after many hot reloads ("does not provide an export named …"); restart the dev server.
- **React effects** must not return a value; layouts that change with the assistant panel use container queries; headless screenshots don't advance `requestAnimationFrame` (use `npm run e2e`).
- **Tests:** a new LLM task needs `backend/tests/fake_handlers/<stage>.py`; Crossref and OpenAlex are faked in `conftest.py`; the LLM cache is keyed by prompt, so repeated test questions need distinct text.

## 8. Kickoff prompt for the next session

> Read `CLAUDE.md`, `docs/HANDOFF.md`, `docs/NEEDS_FROM_YOU.md` and `docs/TESTING_TODO.md`. Run `.venv/bin/pytest -q` and `cd web && npm run build` to confirm the baseline. Then ask me for my notes from the gap-quality review (HANDOFF §4.1) and work through §4 from there.
