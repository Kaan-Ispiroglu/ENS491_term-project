# Handoff: ResearchLens

Written 2026-10-25, end of the first build session; §0 added 2026-11-14 and updated through the end of 2026-11-15. Read this, then `docs/NEEDS_FROM_YOU.md` (what is waiting on a person) and `docs/TESTING_TODO.md` (checks still to run by hand). `docs/PLAN.md` still holds the scope, schedule and evaluation plan; `docs/API.md` is the API contract.

## 0. Session of 2026-11-14 (read this first)

Method review, fixes, evaluation start and a branch review. The older sections below are still accurate except where this section says otherwise.

### State at the end of 2026-11-15 (start here)

- **Pushed.** Branch `redesign/gap-cartography` is on GitHub (`Kaan-Ispiroglu/ENS491_term-project`, public), 27 commits ahead of `main`, last commit `23e49f2` plus this handoff update. CI passed on the push. No pull request is open; `main` is untouched. Pushing needs the `Kaan-Ispiroglu` login with the `workflow` scope (the other two accounts on the machine are read-only).
- **Checks.** 355 offline tests pass. The web build and demo e2e passed after P1–P8; the only later changes are backend (`openalex.py`, `llm/router.py`).
- **Implemented:** review fix groups A–D and packages P1–P8 of `docs/IMPLEMENTATION_SPEC.md`; cutoff searches with the meaning-based search; the direct question (`recheck.value`) on the paid model only.
- **Honest result so far:** on the battery topic no map shows a fully open combination. Coarse dimensions: 547 mapped papers, 0 candidates. Finer dimensions (`battery-state-of-health-cjx2`): 362 mapped, 3 candidates after the paid-model re-check, 2 already studied and 1 partly open (Partial charging × Internal resistance). First backtest episode: 0 pipeline predictions. Details in "Live runs" and "Direct question on the paid model" below.
- **Local only (not in the repo):** `data/store.json` holds the maps `…-dgux` (old), `…-rhsv` (coarse rebuild), `…-cjx2` (finer). Stop the API server before running any script that opens the store.

**Next, in order** (this list replaces "Next tasks, in order" further down where they disagree):

1. Decide whether the method can show open gaps at all: build one map with a larger harvest (`TARGET_PAPERS` about 1,200) and the finer dimensions, so "Estimation method × Input signal" passes the size threshold. About double the build cost and time (roughly $0.5 OpenAlex, 70 minutes).
2. Backtest with finer dimensions and a larger frozen map; the first episode had nothing to score. Then the full run with baselines (about $3.22; verify `BASELINE_PLAIN_MODEL` on OpenRouter first) and the sensitivity run (about $1.12).
3. Tighten values named in passing for "setting" and "input" in the second look (the temperature × second-life case below is the example).
4. People: annotate the gold sample (say which map is topic 1), read 30 closing papers, then `eval.fit_likelihood --write`.
5. Spec package P9 (keep or drop the detector score) after the backtests; then the validation table in the spec.
6. Open the pull request when the team should see it. Delete the project `growth-of-mushrooms-afyx` in the UI.

### What was concluded

`docs/METHOD_REVIEW.md` has 12 ranked findings with evidence from the stored maps. The short version, on the battery state-of-health map:

- The searches found 27% of the papers the field cites most; half of the misses have no abstract in OpenAlex. The coverage figure overstated coverage (it does **not** lean conservative, as §2 below used to say).
- Most empty cells were chance or unstated values: 14 of 22 would appear with unrelated dimensions, and one reported gap was contradicted by two papers already on the map.
- The prior-work check called gaps "partly open" when candidate titles stated both ideas, because it depended on the general extraction assigning both values.
- The likelihood percentage was one number per map and its inputs contradicted the outcomes.

### What changed

| Area | Change |
| --- | --- |
| Second look (`backend/pipeline/recheck.py`, new) | A paper that has one value of a combination is asked directly about the other, answer `does` / `mentions` / `no`, counted only with an exact quote. Used by detection (map papers), the prior-work check, the watch job, DOI challenges and the backtest ground truth. LLM task `recheck.value`. |
| Detection (`detect.py`) | Fill share measured over relevant papers. Pairs under 3 papers per combination are skipped (`MIN_CELL_PAPERS`); empty combinations under 1.5 chance-expected papers are not reported (`MIN_EXPECTED`). Gaps store `expected`; grounds say what is counted. |
| Prior-work check (`tribunal.py`) | Candidates ranked by search position, screened for topic relevance, 20 read. The word-overlap test for "partly open" is gone. |
| Likelihood | The interface shows a band ("Likely still open", "Uncertain", "Probably already studied", "Not checked yet") instead of a percentage. `gap_band` in `confidence.py`, mirrored by `gapBand` in `generate.ts`. "Likely" needs an open verdict and `expected` ≥ 3. Partly open ranks at half of open. |
| Harvest and coverage (`screen.py`, `coverage.py`) | After screening, works cited by many relevant papers and missed by the searches are added (channel `C`). Coverage is the lowest of citation-list recall, stratified Chapman and pooled Chapman; with no overlap it is "could not be estimated" (working value 0.25). |
| Evaluation (`eval/`) | Topic-1 annotation sample exported (below). Gold labels allow two values (`a|b`) and report per-value recall. Dry run prints a cost bound. Plain-LLM baseline runs on one strong model with no fallback (`eval/baselines/strong.py`). |
| Bugs from the branch review | Listed in commit `7492e83`. The most serious: `.gitignore` hid six files under `web/src/data/`, so a fresh clone could not build. |

Live check on the battery map (stored papers, real models, about 60 calls): 22 reported gaps became 5; the re-read of 224 abstracts placed 4 papers, including the two that contradicted "Hybrid physics-informed × Remaining useful life coupling"; replaying the prior-work check on stored candidates turned the two wrong "partly open" verdicts into "already studied". The stored maps in `data/store.json` were **not** rebuilt and still show the old gaps.

### Added on 2026-11-15: packages P1–P8 of `docs/IMPLEMENTATION_SPEC.md`

All implemented and committed (350 offline tests, web build, `npm run test:likelihood` and the demo e2e pass). None of it has run against live services yet.

| Package | What now exists |
| --- | --- |
| P1 | Values carry a kind (choice / groups several cases / describes something missing); only choice × choice combinations can be gaps. Implausible combinations are set aside and restorable (`setAside`, `project.restored`). |
| P2 | A paper closes a gap only if both values pass the direct question with a quote; `closingPapers` is stored. If every confirmation call fails the gap stays unchecked. |
| P3 | Backtests drop undated papers at the cutoff, use citations as of the cutoff (`citations_as_of`), and key the ground-truth cache by dimensions and matcher version. |
| P4 | Secondary values per dimension (`alsoFacets`, `alsoEvidence`); `paper_values` / `has_value` in `base.py` decide cell membership everywhere. |
| P5 | Frequently cited papers with no abstract are placed from their titles (`titleOnly`, cap `TITLE_ONLY_MAX`=200). |
| P6 | `eval/sensitivity.py` (detection rate of the prior-work check; **dry run only so far**) and `eval/diagnostics.py` (shuffle, split and citation-list checks). |
| P7 | Per-gap likelihood in `confidence.py`, mirrored in `generate.ts`; a percentage is shown only when `eval/results/likelihood.json` exists with ≥ 30 backtest gaps and ≥ 20 sensitivity cells. That file does not exist, so the band is shown. `eval/fit_likelihood.py --write` creates it. |
| P8 | Items 1–7 done. Item 8 (delete the mushroom project) is for a person. |

Not done: **P9** (detector-score decision) needs the first live backtest.

Free result worth knowing: `python -m eval.diagnostics --project battery-state-of-health-dgux` on the *stored* (old) map with the new rules gives 6 empty combinations against 1.6 expected from shuffled data (0.3% of shuffles reach 6). Before the fixes it was 22 against 14.

Things to check on the first live build, because only fakes have exercised them:
- OpenAlex `counts_by_year` really arrives in the shape `normalize` expects (P3).
- Secondary values from extraction: read 20 with their quotes; if more than about one in five is wrong, drop the extraction prompt change and keep only the re-read source (P4 risk note in the spec).
- Title-only papers: there is no minimum citation count, so on a topic with few cited abstract-less results the cap can fill with uncited ones; the two-value rule is the only guard. Read a sample.
- The scope editor's value-kind select, the set-aside list, the "also:" line and the "Title only" tag have been built and type-checked but not looked at in a browser with real data.
- Known limitation: a gap closed by the prior-work check that also has any finished DOI challenge is carried over as closed by the user on a rebuild.

Updated dry-run bounds for `eval/episodes/llm-hallucination-detection.json` (they replace the figures in item 2 below): pipeline only ≤ 364 OpenAlex requests and ≤ 392 model calls, about $1.02; with all baselines and ablations ≤ 1,235 and ≤ 1,087, about $3.22. Detection-rate run on the battery map, 30 cells: ≤ 480 and ≤ 300, about $1.12.

Order for the live runs, each needing an OK on cost: (1) rebuild the battery map and fill in the before/after table at the end of the spec; (2) first backtest episode, pipeline only; (3) detection-rate run; (4) read 30 closing papers by hand, then `eval.fit_likelihood`; (5) P9.

### Live runs on 2026-11-15 (first time the new pipeline met real services)

- **Rebuild with the old, coarse dimensions** (`battery-state-of-health-rhsv`): 1,126 papers found, 547 on the map (51 from titles, 94 with a second value), searches found 68% of the most-cited papers. **No unstudied combination at all**, and with the thresholds off every pair still holds a paper: all 22 gaps of the old map were artefacts, and five broad values per dimension are too coarse for a field this size.
- **Rebuild with finer dimensions** (`battery-state-of-health-cjx2`; 9 methods × 7 input signals × 6 targets × 6 settings, saved in the project): 362 papers on the map, 6 candidate combinations, after the prior-work check **5 already studied, 1 partly open** ("Gaussian process regression × Joint state of charge and state of health", 5 papers expected by chance, none found). The pair "Estimation method × Input signal" was skipped as too thin (2.4 papers per combination); a larger harvest (`TARGET_PAPERS`) would bring it into range. Coverage on this map is lower (20 of 59 most-cited papers).
- **Closes still look too permissive.** Reading the five closing explanations: "Support vector regression × Battery pack" (Zeng et al. 2023) is a clean close; the EIS one closes "joint state of charge and state of health" with a paper that estimates health *while accounting for* charge, and two others are loose in the same way. The direct question is being answered mostly by free-tier models, which are lax about "does" versus "mentions". Next step: route `recheck.value` (and the confirmation) to the paid model only, then re-check these six gaps and compare.
- **First backtest** (`eval/results/battery-state-of-health/`, cutoff 2023-01-01): the pipeline made no predictions (frozen map of 145 papers, chemistry dimension dropped at 14% fill), so Hit@5 and Precision@5 are 0 by absence. Link prediction scored 1.00, but on combinations that were very likely studied before the cutoff and merely missing from the map; report the "novel" variant. Episodes need finer dimensions and larger frozen maps to give the pipeline something to predict.
- **Bug found and fixed by the live run:** OpenAlex rejects date filters on its meaning-based search, so no backtest build had ever worked live (commit `1a60d34`).
- Builds now take about 23–35 minutes (9 before); extraction of the larger paper set is the slow step. OpenAlex spend for the day: $0.27. Model spend was not measured.
- `data/store.json` now also holds `…-rhsv`, `…-cjx2` and `bt-battery-state-of-health-standard`. A copy from before these runs was kept only in the session scratchpad and is not preserved.

### Direct question on the paid model (2026-11-15, later)

- **Change:** the task `recheck.value` is answered only by the paid model when `OPENROUTER_MODELS` is set (`paid_tasks()` in `backend/llm/router.py`, setting `LLM_PAID_TASKS`, default `recheck.value`). No fallback to free models for it; its cached answers are kept apart (`@paid` in the cache key). Without a paid model every model answers as before. Four tests in `test_router.py`.
- **Re-check of `battery-state-of-health-cjx2`** (detect → prior-work check → likelihood → report; 71 model calls, all direct questions on Haiku 5.5): the six candidate combinations became three.
  - Dropped at detection, because the second look now found a map paper that does both: Gaussian process × joint SOC/SOH (W4407022117, "joint state-parameter estimator"), impedance × joint SOC/SOH (W4220719781, "parameter values that can be used to assess the SOC and SOH"), temperature × second-life (W4211166753; this one is still loose: "lumped thermal models" read as a temperature input, "identifies ... second-life ... points" read as the setting).
  - Support vector regression × battery pack: still already studied (Zeng et al. 2023), clean.
  - Incremental capacity / differential voltage × internal resistance: still already studied (Souza and Morcrette 2025), both sides confirmed with quotes; defensible.
  - Partial charging × internal resistance: was already studied, now **partly open** (the earlier closing paper no longer passes; closest work mentions impedance rise only as background).
- **Conclusion:** the paid model is stricter on closes, but it also finds more second values in map papers, so fewer combinations survive detection. On this map (362 mapped papers) no combination is fully open. The remaining looseness is in "setting" and "input" values named in passing (the temperature case). Next: a larger harvest so "Estimation method × Input signal" is in range, and the backtest, which is the real test of whether stricter answers help.
- Store before this re-check: scratchpad `store.before-paid-recheck.json` (session-local, not in the repo).

### What is waiting on a person

1. **Annotate topic 1.** `eval/gold/llm-hallucination-detection_annotate.csv` (100 papers, 2020–2025) with `…_dimensions.json`. Copy once per annotator, follow `eval/gold/ANNOTATION_GUIDE.md` (record `none` for "not stated"; two values as `a|b`). It was exported from map `hallucination-detection-7mc3`, whose four dimensions differ from the backtest episode's three; say if topic 1 should be the battery map instead.
2. **OK the first live backtest.** Dry-run upper bounds for `eval/episodes/llm-hallucination-detection.json`: pipeline only ≤ 364 OpenAlex requests and ≤ 322 model calls, about $0.95; with all baselines and ablations ≤ 1,235 and ≤ 867, about $2.99 and two days of the free OpenAlex budget. Not run.
3. **Check the baseline model id.** `BASELINE_PLAIN_MODEL` defaults to `anthropic/claude-fable-5.2`, which is a guess at OpenRouter's spelling. The live run checks OpenRouter's model list first and stops if the id is missing.
4. ~~Push~~ Done on 2026-11-15 (see the state block above).

### Next tasks, in order

**`docs/IMPLEMENTATION_SPEC.md` specifies the remaining work as nine packages (P1–P9) with the design decisions already made, file-level changes, tests and order.** Start there; the list below is the short version.

1. Rebuild the battery map with the new pipeline and compare with the review's numbers (about $0.40). Expect few or no reported gaps until coverage improves: that is the honest result at 27% coverage.
2. Semantic Scholar key, then place abstract-less papers from their titles (finding 1; not done).
3. First live backtest episode, then the planted-paper test for the prior-work check's detection rate (finding 3) and per-gap likelihood inputs (finding 4, steps 1–3).
4. Not done from the review: more than one value per dimension per paper (finding 2); the contribution check against wrong closes such as "FUDS" (finding 5); marking catch-all values and making the plausibility filter reversible (finding 9); dropping the factorization term (finding 10, after the backtest).
5. Debatable items from the branch review, not changed: model-written explanations may contain quoted passages that are not checked against the source; two answers in flight in the scoping conversation can overwrite each other; any failed build returns a built map to "scoping"; a rebuild forgets a gap closed by a user's paper; one HTTP 400 turns structured output off for a provider until restart; backtest lets through undated papers from the cutoff year and uses today's citation counts; the ground-truth cache is not keyed by dimensions; the build page can stay on "building" if the refetch after `done` fails; UI text says "the ten that were checked" although the number is configurable.
6. The project `growth-of-mushrooms-afyx` in `data/store.json` still has the topic "Keep my topic as it is" from the bug now fixed; delete or rebuild it.

### Notes for whoever continues

- A new LLM task needs a fake handler; `recheck.value` has `backend/tests/fake_handlers/recheck.py`.
- `backend/tests/conftest.py` turns the detection size thresholds off and lowers the fill bar, because the offline corpora are far smaller than a real map; `test_detect.py` tests the defaults directly.
- The second look adds roughly 40–60 model calls to a build (about $0.05–0.10 with the Haiku fallback).
- Answers from free-tier models on the second look were looser than Haiku's about "does" versus "mentions", so `recheck.value` is now pinned to the paid model (`LLM_PAID_TASKS`).

## 1. Where things stand

The app works end to end on real literature, in the browser, with live services. Branch `redesign/gap-cartography`, pushed on 2026-11-15 (see §0). At the time of writing: 201 offline backend tests and the web build pass; the demo end-to-end test (`npm run e2e`) passed before the last small fixes and has not been re-run since.

| Piece | State |
| --- | --- |
| Pipeline (`backend/pipeline/`) | Scope → harvest (OpenAlex keyword + meaning-based search with sentence queries, year bands, citation snowballing, missing abstracts filled from Semantic Scholar/Crossref) → screen → extract (every quote an exact sentence of the abstract) → coverage (two-channel estimate) → detect (unstudied combinations over every dimension pair, rarely stated dimensions left out, plausibility filter, recurring limitations) → prior-work check (structured facet matching; the model only explains) → likelihood still open → cited reports → nightly watch. Resumes after a crash at the unfinished step. |
| Speed and cost | A 600-paper build takes **~9 min** and costs **~$0.18 (OpenRouter, Claude Haiku 5.5) + ~$0.17 of OpenAlex's free $1/day**. Free models alone take ~43 min (they are heavily rate-limited); Haiku ends up doing ~90% of calls. |
| Guided interaction | `/new` is a scoping conversation of clickable question cards (scope, purpose, years, dimensions, exclusions); every option shows counts from OpenAlex or sampled abstracts. The old form is `/new/manual`. The assistant has follow-up chips, clarifying cards and one-click actions; gap reports and map cells have quick replies; a dimension value can be split into finer ones and re-checked; gap reports export as Markdown or BibTeX. |
| API (`backend/api/`) | Everything in `docs/API.md`, including SSE build events, conversation, refine/split, export. Sign-in verifies any JWKS provider's tokens; with `AUTH_JWKS_URL` empty everyone is the local user "dev". |
| Web (`web/`) | Real API by default; `VITE_DEMO=1` (`npm run dev:demo`) keeps the self-contained demo, including a demo conversation. |
| Evaluation (`eval/`) | Annotation guide, sample export, κ/F1/extraction-accuracy scoring, calibration plots, backtest harness with 3 example episodes, baselines (old pipeline, plain LLM, link prediction), ablations, leakage-control router. **Nothing run live yet.** |
| Deploy (`deploy/`, `Dockerfile`, `docker-compose.yml`) | Docker Compose + Caddy for a VPS, plus Render/Railway configs and CI. **Live** at https://researchlens.tailebfbfc.ts.net on Kaan's home NUC (Docker + Tailscale Funnel, no sign-in yet); every merge to `main` that passes CI deploys itself. See `deploy/nuc/README.md`. |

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
- **Coverage estimates** were 37–48% before the meaning-based channel switched to sentence queries and both channels to equal depth; one build since gave 79%. Chapman assumes independent channels, which these are not; the figure overstates coverage (see §0 and `docs/METHOD_REVIEW.md` finding 7).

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
2. **Open the PR** so the team can see the work (the branch is pushed): `gh pr create`.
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
