# Evaluation

Scripts for the evaluation chapter (PLAN.md §4). Everything runs from the repository root with the project venv. Only the export and the accuracy step read MongoDB (they need `MONGODB_URI` in `.env`, or the local snapshot store); the rest works on files.

```sh
.venv/bin/python -m eval.<module> ...
```

Layout:

| Path | What it is |
| --- | --- |
| `metrics.py` | Pure functions: kappa, F1, extraction accuracy r, Hit@k, Precision@k, time-to-fill, Brier, reliability, ECE. |
| `gold/ANNOTATION_GUIDE.md` | Rules for annotators. Read before labelling. |
| `gold/schema.py` | Annotation file layout shared by all the scripts below. |
| `gold/export_sample.py` | Exports a year-stratified sample of a built map for annotation. |
| `score_gold.py` | Annotator agreement (κ) and extraction accuracy against the adjudicated gold file. |
| `calibration.py` | Reliability diagram and Brier/ECE for P(open). |
| `fit_likelihood.py` | Fits pi0 for the per-gap likelihood from backtest predictions and writes `results/likelihood.json` (with `--write`); until that file qualifies the interface shows bands. |
| `results/` | Generated outputs (JSON and PNG). |
| `gold/` | Annotation files, header JSON, adjudicated gold. |
| `backtest.py` | Forecasting backtest CLI: runs an episode, scores it, writes `results/<episode>/`, pools `summary.csv` / `summary.md`. |
| `baselines/` | Baselines (`legacy`, `plain`, `linkpred`), ablation stages (`ablations.py`), leakage-control router (`leakage.py`). |
| `episodes/*.json` | Episode definitions (topic, dimensions, window, cutoff). |

## PLAN.md §4 item by item

### 1. Gold sets (3 topics × 100 papers, two annotators)

For each topic, after the map is built:

```sh
# 1. Export 100 papers, stratified by year. Writes gold/<topic>_annotate.csv and gold/<topic>_dimensions.json.
.venv/bin/python -m eval.gold.export_sample --project <projectId> --n 100 --topic <topic> \
    --out eval/gold/<topic>_annotate.csv

# 2. Copy the file once per annotator and give each annotator only their copy plus the header JSON.
cp eval/gold/<topic>_annotate.csv eval/gold/<topic>_A.csv
cp eval/gold/<topic>_annotate.csv eval/gold/<topic>_B.csv

# 3. Agreement (Cohen's κ per dimension). Prints JSON.
.venv/bin/python -m eval.score_gold agreement eval/gold/<topic>_A.csv eval/gold/<topic>_B.csv

# 4. Adjudicate the disagreements into eval/gold/<topic>_adjudicated.csv (see ANNOTATION_GUIDE.md).

# 5. Extraction accuracy against the adjudicated gold. Writes eval/results/extraction_accuracy.json.
.venv/bin/python -m eval.score_gold accuracy eval/gold/<topic>_adjudicated.csv --topic <topic> --project <projectId>
```

Notes:

- Step 5 can read a JSONL export of extractions instead of MongoDB: `--extractions file.jsonl`, one `{"id": ..., "facets": {dim: value}}` per line.
- The default output is one file, so it holds one topic. For three topics, add `--out eval/results/extraction_accuracy_<topic>.json` to each run, then decide which value goes to the pipeline (per-topic r, or a pooled r computed from the three runs).
- `overall` in the result is r for P(open). A gold paper the pipeline never extracted counts as a miss and is reported as `missingPapers`.
- Quotes and limitations that are not exact substrings of the title or abstract are listed in `quoteViolations`. Fix them before reporting.
- Gold labels: `none` means "the text states no value" and is a label of its own (a blank cell is an error). A paper that clearly states two values for one dimension is labelled `a|b`; the extractor then counts as correct if it matches either. The result also has `perValueRecall` (per dimension value: gold papers with it, how many the extractor assigned it, recall), which is the number the method review asks for rather than overall accuracy.
- Use `--header` to point at a different definitions file. Without it, the only `*_dimensions.json` in the same folder is used, and value ids are checked against it.

### 2. Forecasting backtest (Hit@5, Precision@5, time-to-fill)

An episode is a topic, dimensions, a year window and a cutoff T (`episodes/<name>.json`; three examples with T = 2022-01-01, 2023-01-01, 2024-01-01). The runner creates the project directly in the database, runs the build in-process with `until=T` (every search is date-filtered), and keeps the stages `harvest, screen, extract, coverage, detect, tribunal, confidence` (no report writing, which the backtest does not need). No server is needed.

```sh
.venv/bin/python -m eval.backtest run eval/episodes/crispr-off-target.json --dry-run      # planned requests, no calls
.venv/bin/python -m eval.backtest run eval/episodes/crispr-off-target.json \
    --horizon-months 24 --baselines legacy,plain,linkpred --ablations all
.venv/bin/python -m eval.backtest summarize                                              # pools results/*/results.json
```

`--dry-run` also prints a dollar upper bound from the rates measured on a real 600-paper build (about $0.00103 per LLM call, $0.0017 per OpenAlex request; the plain baseline's strong model costs more per call, but it is one call).

Ground truth: for each predicted empty cell the runner writes search queries (the prior-work check's `write_queries`), searches OpenAlex for papers dated after T up to T + horizon (default 24 months), extracts facets with the same extractor, and calls the gap filled if any paper's facets cover both cell values (`match_cell == "closes"`). The fill date is the earliest such paper's publication date. Ground truth is cached in `results/<episode>/ground_truth.json`, so re-running or adding a baseline only pays for new cells. A horizon that ends in the future is flagged `censored`.

Outputs per episode, in `results/<episode>/` (`results/<episode>/leakage/` for the leakage run): `results.json` (every method with predictions and metrics), `predictions_<method>.csv` (rank, cell, P(open), verdict, studied-at-cutoff, filled, fill date, days to fill), `ground_truth.json`, `episode.json`. `summarize` writes `results/summary.csv`, `summary.md` and `reliability.csv` (pooled reliability bins).

Metrics: Hit@5 and Precision@5 (a "hit" is a predicted gap that a later paper filled), median days to fill among filled top-5 gaps, and for gaps with a P(open) from the prior-work check: Brier, ECE and reliability bins, with outcome 1 = still open at the end of the horizon. Pooled rows average Hit@5 and Precision@5 over episodes and pool every checked gap for Brier and reliability.

Reading the numbers: filled-later is a forecast of where research goes next, so a cell that was already studied at T is trivially "filled". The `novel` columns drop cells that were already studied at T (closed by the pre-cutoff prior-work check, or already combined by a paper on the frozen map) before taking the top 5. Report both. Only the top `--gt-top` (default 10) cells of each method and every checked gap are resolved against later papers.

### 3. Baselines

All return a ranked list of cells and are scored by the same ground truth (`baselines/`):

| Name | What it does |
| --- | --- |
| `legacy` | The old pipeline: top-5 abstracts for the topic (search frozen at T) -> one model call listing gaps as free text -> one call mapping each gap to a cell of the episode's dimensions. |
| `plain` | A model with no retrieval names the 10 most promising unstudied combinations given topic and dimensions. |
| `linkpred` | Science4Cast-style link prediction on the facet co-occurrence graph of the frozen map: Adamic-Adar over common neighbours plus length-3 path weight (two dimensions give a bipartite graph, where common neighbours alone are always zero), ties by degree product. No model calls. |

The `plain` baseline runs on its own router (`baselines/strong.py`), not the pipeline's: one strong model through OpenRouter, no fallback to free models or Haiku. Settings: `OPENROUTER_API_KEY` (required) and `BASELINE_PLAIN_MODEL` (OpenRouter model id; default `anthropic/claude-fable-5.2`, an **unverified** guess at OpenRouter's spelling of the strongest Claude model; check it against `https://openrouter.ai/api/v1/models` and set the exact id before the live run). Before any paid work the CLI reads OpenRouter's model list and stops with exit code 2 if the id is missing; a model that stops answering mid-run is an error too, never a fallback. Cached answers are tagged `@strong:<model>` so another model's cache is never reused. `results.json` has `baselineModels` (`plain`/`legacy`: router, model, models that answered). Under `--model-cutoff` the plain baseline uses the leakage model instead.

Model tasks are `baseline.legacy_gaps`, `baseline.map_gaps`, `baseline.plain` (a test overrides them on the FakeProvider).

### 4. Leakage control

`--model-cutoff` runs every pipeline and baseline model call on one open-weight model whose training data ends before T, using a dedicated `LeakageRouter` (no fallback to other providers). Ground-truth extraction still uses the normal router: it only reads papers after T. Use an episode with a cutoff after the model's training end; `llm-hallucination-detection` (T = 2024-01-01) fits Llama 3.1 8B (training data to December 2023). The run refuses a cutoff that is not after `LEAKAGE_TRAINED_UNTIL` unless `--force` is given.

On a GPU machine:

```sh
pip install vllm
vllm serve meta-llama/Llama-3.1-8B-Instruct --port 8001 --max-model-len 16384
export LEAKAGE_PROVIDER_URL=http://localhost:8001/v1
export LEAKAGE_MODEL=meta-llama/Llama-3.1-8B-Instruct
export LEAKAGE_TRAINED_UNTIL=2023-12-31      # default
# optional: LEAKAGE_API_KEY (default EMPTY), LEAKAGE_CONCURRENCY (default 8)
.venv/bin/python -m eval.backtest run eval/episodes/llm-hallucination-detection.json \
    --model-cutoff --baselines legacy,plain,linkpred
.venv/bin/python -m eval.backtest summarize
```

Results land in `results/llm-hallucination-detection/leakage/` and appear in the summary with variant `leakage`; compare them with the standard run of the same episode. Cached answers are kept apart: the shared response cache key does not contain the model, so `LeakageRouter` appends `@leak:<model>` to every task name, and an answer from a newer model is never reused. The endpoint should be OpenAI-compatible and accept `response_format` (vLLM does); the provider falls back to plain JSON mode when it rejects a schema.

### 5. Calibration (reliability diagram, Brier, ECE)

Input is a CSV with the header `gap_id,p_open,outcome`. `p_open` is the forecast probability that the gap is still open at the check date. `outcome` is 1 if it stayed open and 0 if a later paper filled it. Only gaps whose status is known from the backtest belong in the file.

```sh
.venv/bin/python -m eval.calibration <gaps.csv> --name calibration_<topic> --bins 10
```

This writes `eval/results/calibration_<topic>.json` (Brier, the base-rate baseline Brier, ECE, and the per-bin table) and `eval/results/calibration_<topic>.png` (the reliability diagram, with bin counts under the points).

To check the scores by hand: `metrics.brier_score`, `metrics.expected_calibration_error` and `metrics.reliability_curve` take plain lists.

### 6. Ablations

Pass `--ablations no-prior-work,citation-sampling,llm-opinion` (or `all`). No pipeline stage is edited:

| Name | How |
| --- | --- |
| `no-prior-work` | The same gaps re-ranked by detector score alone; P(open) is the no-check value (1 minus the prior). Free: no extra build. |
| `citation-sampling` | A second build in which the `harvest` stage is replaced by `harvest_citations` (keyword search takes the most cited papers over the whole window instead of year bands), registered in `sys.modules` for the build. |
| `llm-opinion` | The map is copied to a new project and `tribunal_opinion` replaces `tribunal`: a model reads the candidate abstracts and says open or closed (task `ablation.opinion`), instead of matching facets. The normal confidence stage follows. |

Compare Precision@5 (and the novel variant) and Brier/ECE across the rows in `summary.md`.

### 7. Detection rate of the prior-work check, and map diagnostics

```sh
.venv/bin/python -m eval.sensitivity run --project <projectId> --n 30 --dry-run   # planned requests and cost, no calls
.venv/bin/python -m eval.sensitivity run --project <projectId> --n 30 [--seed 1]  # live: costs about $1
.venv/bin/python -m eval.diagnostics --project <projectId>                        # free, prints JSON
```

`sensitivity` (docs/IMPLEMENTATION_SPEC.md P6) takes cells of a built map that hold papers, pretends each is an unstudied combination and runs the real prior-work check on it. The map's own papers are never candidates, so the check has to find other work. Only `choice x choice` cells of usable dimensions are sampled, `n // 4` from each stratum of map-paper count (1, 2-3, 4-9, 10+; the remainder goes to the first strata, fewer where a stratum is small), with a fixed seed. Output `results/sensitivity_<projectId>.json`: one row per cell (verdict, closing papers, candidates read), per-stratum counts with the rate and its Wilson interval, and `s`: the 1-paper stratum's rate, or strata 1 and 2-3 pooled when that stratum has under 10 cells. The rate is the share of cells with verdict "closed"; "partial" and "open" are misses. Read the "open" cells of the 1-paper stratum by hand to see whether the single map paper is really alone.

`diagnostics` has three pure functions (`shuffle_test`, `split_test`, `citation_recall`; METHOD_REVIEW.md section 6) that call the project's own `detect.split_by_fill` and `detect.find_cells`, so they follow the pipeline's current rules. `find_cells` reads `MIN_EXPECTED` and `MIN_CELL_PAPERS` from the environment (and `MIN_DIM_FILL` is read at import): the diagnostics use whatever is configured, and the CLI prints the values. `citation_recall` uses stored fields only, so works cited often but never harvested cannot be judged; its recall is an upper bound.

Both read the project from the store file read-only, never through the app's database, with `STORE_SNAPSHOT` pointed at a temp file and `MONGODB_URI` cleared (`eval/readonly.py`); the file's hash is compared before and after and reported as `storeUnchanged`. `sensitivity` runs its checks in an in-memory scratch copy. Tests: `pytest backend/tests/test_sensitivity.py backend/tests/test_diagnostics.py`.

## Tests

```sh
.venv/bin/pytest backend/tests/test_eval_metrics.py backend/tests/test_backtest.py -q
```

The expected values in the metrics tests are computed by hand in the comments. The backtest tests run an episode offline on the recorded corpus (cutoff 2025-06-01, because the corpus has few papers before 2024).

## Dependencies

`numpy` (already in `requirements.txt`) and `matplotlib` (needed for `calibration.py`; installed in the project venv, not yet in `requirements.txt`).
