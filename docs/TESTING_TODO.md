# Checks still to run by hand

Everything here was left for a person because it needs API budget, a server, or human judgement. The offline suite (`.venv/bin/pytest -q`, 153 tests) and the demo e2e (`npm run e2e`) already pass. Tick items as you go and note the result next to them.

## Already verified on 2026-10-25 (for reference)

- A real build ran end to end with live services: topic "hallucination detection in large language models", 2020–2025, small settings (`TARGET_PAPERS=150 MAX_SUBQUERIES=4 TRIBUNAL_TOP_K=2 SNOWBALL_TOP=5`). Result: 225 papers collected, 95 relevant, 67 on the map, coverage estimate 48%, 25 possible gaps, 2 checked against prior work (both partly open), 2 reports written. 44 OpenAlex requests, 34 LLM calls; a rebuild of the same topic cost 22 requests and 13 calls thanks to the caches.
- The web app in API mode against that backend: home, map, gap report, build screen, watchlist and assistant render with no console errors. Every quote in the report is an exact sentence from its abstract.

- **Full-size builds on 2026-10-25** (key active, default sizes):
  - *Free models only* (hallucination detection, 2020–2025): ~43 min. 642 papers, 203 relevant, 92 on the map, 40 possible gaps, 10 checked (3 already studied, 6 partly open, 1 open). Most calls answered by Gemini 3.1 Flash-Lite; Groq and the other Gemini models were rate-limited most of the time. Found that "Model Scale" (stated in 17% of abstracts) produced spurious gaps; fixed by leaving rarely stated dimensions out of gap detection.
  - *With Claude Haiku 5.5 as paid fallback* (battery state-of-health, 2018–2025): **9 min 6 s**, about $0.18 OpenRouter + $0.17 OpenAlex. 548 papers, 277 relevant, 264 placed, 22 possible gaps + 1 recurring limitation, 10 checked (5 already studied, 4 partly open, 1 open). Reports read well: concrete study sketches, exact quotes.
  - Crash and resume verified: the server was stopped during the prior-work check and restarted; the build resumed at that step.

## 1. Full-size build (done once; repeat after changes)

```sh
.venv/bin/uvicorn backend.app:app --port 8000      # default sizes: 600 papers, 12 searches, top 10 checked
cd web && npm run dev                               # http://localhost:5173 → New map
```

- [x] Build of ~500–600 papers finishes in **under 15 minutes** (9 min with the Haiku fallback; ~43 min on free models only). Note the time per stage (`GET /api/projects/{id}/build` shows stage timestamps in the `jobs` collection).
- [ ] No stage fails on rate limits. If it does, note which provider and stage (`/api/health` → `llm.providers.*.coolingDown`), and lower concurrency or add models.
- [ ] `/api/health` → `usageToday.openalex.costUsd` stays under ~$0.10 per build.
- [ ] The build screen fills in live: counters, year bars, map cells, progress notes.

## 2. Gap quality (needs a person who knows the field)

On one finished map, for the top 10 gaps:

- [ ] Is each unstudied combination a meaningful research question (not an artefact of a badly chosen dimension)? Mark each: meaningful / trivial / nonsense.
- [ ] For gaps marked "partly open" or "already studied": open the closest prior work. Is the paper really about both values?
- [ ] For gaps marked "still open": spend 5 minutes on Google Scholar. Did the check miss an obvious paper? This is the honest test of the prior-work check.
- [ ] Are the proposed dimensions sensible? (Live run: one dimension, "Hallucination Category", put 45 of 60 papers on one value; the scope prompt was tightened afterwards. Check whether new proposals split the field better.)
- [ ] Read 3 gap reports end to end: wording plain, every sentence supported by the quotes shown, no internal jargon.

## 3. Assistant (live)

Ask on a real map and judge whether answers stay inside the map and cite correctly:

- [ ] "Which unstudied combinations are most likely still open?"
- [ ] "Show me method against evaluation" (should switch the map axes).
- [ ] "Only recurring limitations" (should filter).
- [ ] "What does paper X find?" for a paper on the map, and for one not on the map (should say the map does not contain it).
- [ ] On a gap report: "Why is this likely still open?"

## 4. User actions on a real map

- [ ] Watch / dismiss / restore a gap; reload the page; state persists.
- [ ] Challenge a gap with a real DOI of a paper that does address it; the verdict should change to "already studied" with that paper as closing work. Then with an unrelated DOI; the verdict should stay.
- [ ] Nightly re-check: run it once by hand and check the watchlist for new entries:
  `.venv/bin/python -c "import asyncio; from backend.pipeline.watch import check_watched; print(asyncio.run(check_watched()))"`

## 5. Crash and resume (HANDOFF T5 check)

- [x] (verified once, see above) Start a full-size build, stop the server (Ctrl-C) during "Reading", start it again. The build continues from the unfinished step (finished steps are not redone) and the build screen picks up the stream.

## 6. Deploy (needs a VPS and a domain — see deploy/README.md)

- [ ] `docker compose build` succeeds (Docker was not available on the dev machine, so the images have never been built).
- [ ] `https://DOMAIN/` loads the UI; `https://DOMAIN/api/health` is `ok: true`.
- [ ] The build screen streams through Caddy (no buffering: events arrive one by one, not all at the end).
- [ ] After `docker compose restart api`, maps are still there (in-memory snapshot in `./data`, or Atlas if `MONGODB_URI` is set).

## 7. Visual checks in API mode

- [ ] Dark mode and phone width on map, gap report and build screens with real data (long dimension labels, long titles, gaps with 6+ quotes).
- [ ] Loading and error states: stop the backend and reload a map page; you should see "Could not reach the server. Try again."

## 8. Evaluation runs (cost money/time; plan first)

- [ ] `python -m eval.backtest run eval/episodes/llm-hallucination-detection.json --dry-run` and review the planned request counts (the crispr episode with all baselines and ablations plans up to ~1,229 OpenAlex requests and ~511 LLM calls: that needs a few days of the free OpenAlex budget, or a prepaid top-up).
- [ ] Gold set for topic 1: `python -m eval.gold.export_sample --project <id> --n 100 --topic T --out eval/gold/T_annotate.csv`, two annotators, then `python -m eval.score_gold agreement` and `accuracy`. Once `eval/results/extraction_accuracy.json` exists, new builds use the measured value and the gap report stops saying "assumed".
- [ ] Leakage control on the GPU (eval/README.md, Llama 3.1 8B via vLLM).

## 8b. Guided interaction (added 2026-10-25 evening; verified once live)

- [x] Scoping conversation end to end in the browser against the live backend (federated learning for medical imaging): 5 cards, summary, build starts. The step after the years question takes ~30 s (it proposes dimensions and reads 20 abstracts); the page says so while it works.
- [x] Assistant: starter chips, a follow-up chip, and a clarifying card for "compare" built from the map's real dimensions.
- [x] Gap report: "Not interesting" reasons card; BibTeX (20 entries) and Markdown exports via the API.
- [x] Split suggestion for "Deep learning" on the battery map (~17 s), evidence counted on 30 papers.
- [ ] Run a split to completion and check the map, gaps and watched state afterwards.
- [ ] Judge the wording of the subfield options on a topic you know: are the narrower options really narrower and useful? (Counts are now title-and-abstract matches, so a narrower option never counts more than the topic.)
- [ ] Split proposals can mix kinds of values (live: "Uncertainty-aware prediction" offered next to model architectures). Untick such options; tighten the `split.suggest` prompt if it recurs.
- [ ] On phones: the question cards, the summary card and the assistant chips.

## 9. Known weaknesses to keep an eye on

- OpenAlex lacks abstracts for many publishers: the battery build set aside 602 results without one. Filling them from Semantic Scholar (needs its key) would roughly double the usable papers in engineering fields.
- Coverage estimates are low (37–48%) on full builds: the keyword and meaning-based searches overlap little, so likelihood figures stay cautious. More searches per build would raise it at more cost.

- Recurring-limitation gaps get their id from the group's label; if the model words the label differently on a rebuild, a watched recurring-limitation gap loses its watch flag.
- Screening sees at most 700 characters of each abstract.
- MongoDB calls are synchronous inside async code; fine at this scale, worth revisiting if many users build at once.
- Quotes longer than 320 characters are kept as the model's fragment instead of being widened to the full sentence.

### Abstract fill and matched search channels (to verify live)

What changed: results that come back without an abstract but with a DOI are no longer dropped at once. Harvest fetches their abstracts from Semantic Scholar (batch endpoint, only if `SEMANTIC_SCHOLAR_API_KEY` is set) and then Crossref (`backend/sources/crossref.py`, cached in `source_cache`, 5 at a time, backoff on 429/5xx), most cited first, at most `ABSTRACT_FILL_MAX` lookups per build (default 400; `CROSSREF_MAILTO` opts into Crossref's polite pool). Only abstracts of at least 200 characters are kept; the paper records `abstractSource` (`openalex`, `crossref` or `semanticscholar`). The build log says "Found abstracts for N of M papers that lacked one" and keeps "Set aside K results that have no abstract" for the rest. The meaning-based search (channel B) now receives one-sentence descriptions (LLM task `harvest.descriptions`) of the same queries the keyword search uses, and both channels search the same year bands with the same number of results per search (25 to 50). The query count still follows `MAX_SUBQUERIES`.

- [ ] Live Crossref check (done once, 2026-10-25): of 14 recent battery state-of-health results without an OpenAlex abstract, all 14 were Elsevier DOIs (10.1016/...) and Crossref had no abstract for any of them (Elsevier does not deposit abstracts there). Crossref itself works (a MDPI DOI returned 1,119 characters). So on engineering topics Crossref will help little; the Semantic Scholar key is what recovers Elsevier abstracts.
- [ ] With a Semantic Scholar key: rebuild the battery topic and read the log line "Found abstracts for N of M papers that lacked one". Expect N to be a sizeable share of M; check a few stored papers (`abstractSource` = `semanticscholar`) against the publisher page.
- [ ] Without a key: the same build should still finish, with the Crossref share low for Elsevier-heavy fields and the rest set aside.
- [ ] Open a few gaps whose evidence quotes come from filled papers: every quote must still be an exact substring of title + newline + abstract (the stored abstract is the cleaned text).
- [ ] Coverage: compare the coverage figure of a full build with the earlier 37 to 48%. A higher figure is expected; if it is still low, see the stratified-estimate argument in the agent report (estimate per year band, or count only papers both searches could return).
- [ ] Cost: the extra LLM call (`harvest.descriptions`) and deeper keyword/semantic searches (up to 50 per search instead of about 13 at the default size) use more OpenAlex budget; check `/api/health` for requests and cost after a full build.
