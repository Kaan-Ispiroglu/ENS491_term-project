"""Coverage: how much of the relevant literature the two searches found, and extraction accuracy."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from backend.config import get_settings
from backend.pipeline.base import StageContext

ACCURACY_FILE = Path(__file__).resolve().parents[2] / "eval" / "results" / "extraction_accuracy.json"
Z95 = 1.96


def chapman(n1: int, n2: int, m: int) -> dict[str, Any]:
    """Chapman capture-recapture estimate with a 95% interval.

    n1, n2: relevant papers found by each channel; m: found by both.
    Returns population estimate (`estimate`, `low`, `high`), `union` and the
    coverage fraction with its bounds. With no overlap the estimate is
    undefined, so a conservative one is used and `conservative` is True.
    """
    m = min(m, n1, n2)
    union = n1 + n2 - m
    conservative = m == 0
    if conservative:
        est = float(n1 * n2 + 1)
        var = 0.0
        low_n = high_n = est
    else:
        est = (n1 + 1) * (n2 + 1) / (m + 1) - 1
        var = (n1 + 1) * (n2 + 1) * (n1 - m) * (n2 - m) / ((m + 1) ** 2 * (m + 2))
        half = Z95 * math.sqrt(var)
        low_n, high_n = est - half, est + half
    est, low_n, high_n = (max(float(union), x) for x in (est, low_n, high_n))

    def cov(n: float) -> float:
        return min(1.0, union / n) if n > 0 else 0.0

    return {
        "a": n1,
        "b": n2,
        "both": m,
        "union": union,
        "estimate": est,
        "low": low_n,
        "high": high_n,
        "coverage": cov(est),
        "coverageLow": cov(high_n),
        "coverageHigh": cov(low_n),
        "conservative": conservative,
    }


def extraction_accuracy() -> float:
    """Measured extraction accuracy from the last eval run, else the configured default."""
    try:
        return float(json.loads(ACCURACY_FILE.read_text())["overall"])
    except (OSError, ValueError, KeyError, TypeError):
        return get_settings().default_extraction_accuracy


def extraction_measured() -> bool:
    """Whether the accuracy comes from a hand-checked sample rather than the default."""
    try:
        return "overall" in json.loads(ACCURACY_FILE.read_text())
    except (OSError, ValueError, TypeError):
        return False


async def run(ctx: StageContext) -> None:
    relevant = ctx.relevant_papers()
    a = {p["_id"] for p in relevant if "A" in (p.get("channels") or [])}
    b = {p["_id"] for p in relevant if "B" in (p.get("channels") or [])}
    r = chapman(len(a), len(b), len(a & b))
    detail = {k: r[k] for k in ("a", "b", "both", "union", "estimate", "low", "high")}
    detail["n"] = r["union"]
    detail["coverageLow"] = r["coverageLow"]
    detail["coverageHigh"] = r["coverageHigh"]
    ctx.update_project(
        coverage=r["coverage"],
        coverageDetail=detail,
        extraction=extraction_accuracy(),
        extractionMeasured=extraction_measured(),
    )
    pct = round(r["coverage"] * 100)
    if r["conservative"]:
        await ctx.log(
            f"The two searches found no papers in common, so coverage is a cautious guess of about {pct}% of the relevant literature."
        )
    else:
        await ctx.log(
            f"The two searches overlap enough to estimate that they found about {pct}% of the relevant literature."
        )
