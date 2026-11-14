"""Fit the one free parameter of the per-gap likelihood (pi0) from backtest predictions.

    .venv/bin/python -m eval.fit_likelihood --fit eval/results/<episode>/predictions_pipeline.csv ... \\
        --s 0.55 --closers eval/results/closers_read.csv [--report-on other.csv ...] [--sensitivity-cells 24] [--write]

Rows used are the checked gaps with verdict `open` or `closed` and a known outcome (`filled` column;
outcome 1 means the gap was still open at the horizon). With s and f fixed, pi0 is chosen on a grid
0.02 ... 0.98 to minimise the Brier score of P (see backend/pipeline/confidence.py) against the outcome.
f comes from the hand-read sheet (`--closers`, column `correct` with 1 or 0; f = wrong / n, floor 1 / (n + 1))
or from `--f`. lambda is the ratio of the share of partly-open gaps among those later filled to the share
among those not filled (checked, open or partly open); it is written only with at least 20 partly-open gaps.

Without --write nothing is written. --write creates eval/results/likelihood.json (or --out), which switches
the interface from bands to percentages once it qualifies.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

from backend.pipeline.confidence import (
    LIKELIHOOD_FILE,
    MIN_PARTIAL,
    p_after_closed,
    p_after_open,
    p_before_check,
)
from eval import metrics

GRID = [round(0.02 + 0.01 * i, 2) for i in range(97)]


def read_rows(paths: list[Path]) -> list[dict[str, Any]]:
    """Checked gaps with a known outcome from the prediction CSVs."""
    rows = []
    for path in paths:
        with path.open(newline="") as fh:
            for r in csv.DictReader(fh):
                if r.get("verdict") not in ("open", "partial", "closed") or r.get("filled") in (None, ""):
                    continue
                rows.append(
                    {
                        "verdict": r["verdict"],
                        "expected": float(r["expected"]) if r.get("expected") not in (None, "") else 0.0,
                        "k": int(r["closing_papers"]) if r.get("closing_papers") not in (None, "") else 0,
                        "open": 1 - int(float(r["filled"])),
                        "source": path.name,
                    }
                )
    return rows


def predict(row: dict[str, Any], pi0: float, s: float, f: float) -> float:
    p0 = p_before_check(row["expected"], pi0)
    if row["verdict"] == "closed":
        return p_after_closed(p0, f, max(row["k"], 1))
    return p_after_open(p0, s)


def scored(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [r for r in rows if r["verdict"] in ("open", "closed")]


def brier_for(rows: list[dict[str, Any]], pi0: float, s: float, f: float) -> float:
    return metrics.brier_score([predict(r, pi0, s, f) for r in rows], [r["open"] for r in rows])


def fit_pi0(rows: list[dict[str, Any]], s: float, f: float) -> float:
    return min(GRID, key=lambda g: (brier_for(rows, g, s, f), g))


def estimate_lambda(rows: list[dict[str, Any]]) -> tuple[float | None, int]:
    """Likelihood ratio for a partly open verdict, and the number of partly-open gaps behind it."""
    pool = [r for r in rows if r["verdict"] in ("open", "partial")]
    filled = [r for r in pool if r["open"] == 0]
    unfilled = [r for r in pool if r["open"] == 1]
    n_partial = sum(r["verdict"] == "partial" for r in pool)
    if not filled or not unfilled:
        return None, n_partial
    num = sum(r["verdict"] == "partial" for r in filled) / len(filled)
    den = sum(r["verdict"] == "partial" for r in unfilled) / len(unfilled)
    if den == 0 or n_partial < MIN_PARTIAL:
        return None, n_partial
    return max(num / den, 1.0), n_partial


def f_from_sheet(path: Path) -> tuple[float, int]:
    with path.open(newline="") as fh:
        marks = [int(float(r["correct"])) for r in csv.DictReader(fh) if r.get("correct") not in (None, "")]
    if not marks:
        raise ValueError(f"{path} has no rows with a `correct` column")
    return max((len(marks) - sum(marks)) / len(marks), 1 / (len(marks) + 1)), len(marks)


def report(rows: list[dict[str, Any]], pi0: float, s: float, f: float, title: str) -> dict[str, Any]:
    if not rows:
        print(f"{title}: no checked open or closed gaps")
        return {}
    probs = [predict(r, pi0, s, f) for r in rows]
    outs = [r["open"] for r in rows]
    base = float(np.mean(outs))
    out = {"n": len(rows), "brier": metrics.brier_score(probs, outs), "base_rate": base, "base_rate_brier": base * (1 - base)}
    print(f"{title}: n={out['n']}  Brier {out['brier']:.4f}  base-rate Brier {out['base_rate_brier']:.4f}")
    centers, mean_p, observed, counts = metrics.reliability_table(probs, outs, 5)
    print("  bin centre | mean predicted | observed open | n")
    for c, m, o, n in zip(centers, mean_p, observed, counts):
        if n:
            print(f"  {c:9.2f} | {m:14.3f} | {o:13.3f} | {int(n)}")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fit", nargs="+", type=Path, required=True, help="predictions_pipeline.csv files to fit pi0 on")
    ap.add_argument("--report-on", nargs="*", type=Path, default=[], help="other episodes to report on (needs at least three episodes in all)")
    ap.add_argument("--s", type=float, required=True, help="detection rate of the prior-work check (from eval.sensitivity)")
    ap.add_argument("--f", type=float, help="chance a confirmed closing paper is wrong")
    ap.add_argument("--closers", type=Path, help="hand-read sheet (closers_read.csv) to take f from")
    ap.add_argument("--sensitivity-cells", type=int, default=0, help="combinations the detection rate was measured on")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--out", type=Path, default=LIKELIHOOD_FILE)
    args = ap.parse_args(argv)

    n_closers = 0
    if args.closers:
        f, n_closers = f_from_sheet(args.closers)
    elif args.f is not None:
        f = args.f
    else:
        ap.error("give --closers or --f")
    if not 0 <= args.s < 1 or not 0 < f < 1:
        ap.error("s must be in [0, 1) and f in (0, 1)")

    all_rows = read_rows(args.fit)
    fit_rows = scored(all_rows)
    if not fit_rows:
        print("No checked gaps with an outcome in the input.", file=sys.stderr)
        return 1
    pi0 = fit_pi0(fit_rows, args.s, f)
    lam, n_partial = estimate_lambda(all_rows)
    print(f"pi0 = {pi0}  (s = {args.s}, f = {f:.4f}, lambda = {lam if lam is not None else 'not measured'}, partly-open gaps = {n_partial})")
    report(fit_rows, pi0, args.s, f, "Fit rows")
    if args.report_on:
        report(scored(read_rows(args.report_on)), pi0, args.s, f, "Held-out rows")
    elif len({r["source"] for r in fit_rows}) < 3:
        print("The fit and this report use the same data (fewer than three episodes), so the Brier score is optimistic.")

    if args.write:
        out = {
            "pi0": pi0,
            "s": args.s,
            "lambda": lam,
            "f": f,
            "n": {"backtestGaps": len(fit_rows), "sensitivityCells": args.sensitivity_cells, "partial": n_partial, "closersRead": n_closers},
            "fittedOn": date.today().isoformat(),
            "sources": [str(p) for p in args.fit],
        }
        args.out.write_text(json.dumps(out, indent=2) + "\n")
        print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
