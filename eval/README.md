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
| `results/` | Generated outputs (JSON and PNG). |
| `gold/` | Annotation files, header JSON, adjudicated gold. |
| `backtest.py`, `baselines/` | Being written. |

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
- Use `--header` to point at a different definitions file. Without it, the only `*_dimensions.json` in the same folder is used, and value ids are checked against it.

### 2. Forecasting backtest (Hit@5, Precision@5, time-to-fill)

eval/backtest.py — being written. The metrics it needs are in `metrics.py`: `hit_at_k`, `precision_at_k`, `time_to_fill`.

### 3. Baselines

eval/baselines/ — being written.

### 4. Leakage control

eval/backtest.py — being written.

### 5. Calibration (reliability diagram, Brier, ECE)

Input is a CSV with the header `gap_id,p_open,outcome`. `p_open` is the forecast probability that the gap is still open at the check date. `outcome` is 1 if it stayed open and 0 if a later paper filled it. Only gaps whose status is known from the backtest belong in the file.

```sh
.venv/bin/python -m eval.calibration <gaps.csv> --name calibration_<topic> --bins 10
```

This writes `eval/results/calibration_<topic>.json` (Brier, the base-rate baseline Brier, ECE, and the per-bin table) and `eval/results/calibration_<topic>.png` (the reliability diagram, with bin counts under the points).

To check the scores by hand: `metrics.brier_score`, `metrics.expected_calibration_error` and `metrics.reliability_curve` take plain lists.

### 6. Ablations

eval/backtest.py — being written (no prior-work check; citation-ranked instead of year-stratified sampling; LLM-opinion verdict instead of structured verdict).

## Tests

```sh
.venv/bin/pytest backend/tests/test_eval_metrics.py -q
```

The expected values in these tests are computed by hand in the comments.

## Dependencies

`numpy` (already in `requirements.txt`) and `matplotlib` (needed for `calibration.py`; installed in the project venv, not yet in `requirements.txt`).
