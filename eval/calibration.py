"""Reliability diagram and Brier/ECE scores for P(open) on gaps with a known outcome.

Input CSV has the header `gap_id,p_open,outcome`. p_open is the forecast
probability that the gap is still open at the check date. outcome is 1 if
it was still open then (no paper after the cutoff filled it) and 0 if a
later paper filled it. Only gaps whose status is known from the backtest belong here.

    python -m eval.calibration gaps.csv [--bins 10] [--name calibration]

Writes eval/results/<name>.png and eval/results/<name>.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import date
from pathlib import Path

from eval.metrics import brier_score, expected_calibration_error, reliability_table

RESULTS = Path(__file__).resolve().parent / "results"


def read_predictions(path: Path) -> tuple[list[str], list[float], list[int]]:
    ids: list[str] = []
    probs: list[float] = []
    outcomes: list[int] = []
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if not {"gap_id", "p_open", "outcome"} <= set(reader.fieldnames or []):
            raise ValueError(f"{path} needs the columns gap_id, p_open, outcome")
        for n, row in enumerate(reader, start=2):
            try:
                p = float(row["p_open"])
                o = float(row["outcome"])
            except ValueError as e:
                raise ValueError(f"{path}:{n}: {e}") from e
            if o not in (0.0, 1.0):
                raise ValueError(f"{path}:{n}: outcome must be 0 or 1, got {row['outcome']}")
            ids.append(row["gap_id"])
            probs.append(p)
            outcomes.append(int(o))
    return ids, probs, outcomes


def _plot(path: Path, centers, mean_pred, observed, counts, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 5), dpi=150)
    ax.plot([0, 1], [0, 1], linestyle="--", color="#888888", linewidth=1, label="perfect calibration")
    ok = counts > 0
    ax.plot(mean_pred[ok], observed[ok], marker="o", color="#b3261e", linewidth=1.5, label="observed")
    sizes = 20 + 180 * (counts[ok] / max(counts.max(), 1))
    ax.scatter(mean_pred[ok], observed[ok], s=sizes, color="#b3261e", alpha=0.35)
    for x, n in zip(mean_pred[ok], counts[ok]):
        ax.annotate(str(int(n)), (x, 0.02), ha="center", fontsize=7, color="#444444")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("predicted P(open), bin mean")
    ax.set_ylabel("observed frequency")
    ax.set_title(title)
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", type=Path, help="CSV with gap_id, p_open, outcome")
    ap.add_argument("--bins", type=int, default=10)
    ap.add_argument("--name", default="calibration", help="output file stem in eval/results/")
    ap.add_argument("--title", default="Reliability of P(open)")
    args = ap.parse_args(argv)

    try:
        ids, probs, outcomes = read_predictions(args.input)
        brier = brier_score(probs, outcomes)
        ece = expected_calibration_error(probs, outcomes, args.bins)
        centers, mean_pred, observed, counts = reliability_table(probs, outcomes, args.bins)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    base_rate = sum(outcomes) / len(outcomes)
    result = {
        "n": len(ids),
        "bins": args.bins,
        "brier": round(brier, 4),
        "brierBaseline": round(base_rate * (1 - base_rate), 4),
        "ece": round(ece, 4),
        "outcomeRate": round(base_rate, 4),
        "reliability": [
            {
                "center": round(float(c), 4),
                "meanPredicted": None if m != m else round(float(m), 4),
                "observed": None if o != o else round(float(o), 4),
                "count": int(k),
            }
            for c, m, o, k in zip(centers, mean_pred, observed, counts)
        ],
        "source": args.input.name,
        "date": date.today().isoformat(),
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    json_path = RESULTS / f"{args.name}.json"
    png_path = RESULTS / f"{args.name}.png"
    json_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    _plot(png_path, centers, mean_pred, observed, counts, args.title)
    print(f"wrote {json_path} and {png_path}")
    print(f"n={len(ids)} brier={brier:.4f} (baseline {result['brierBaseline']}) ece={ece:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
