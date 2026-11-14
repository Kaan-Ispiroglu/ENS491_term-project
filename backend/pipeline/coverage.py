"""Coverage: how much of the relevant literature the two searches found, and extraction accuracy."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from backend.config import get_settings
from backend.pipeline.base import StageContext

MIN_LISTED = 20  # smallest citation list that gives a usable recall figure
NO_ESTIMATE_COVERAGE = 0.25  # deliberately low working value when nothing can be estimated
ACCURACY_FILE = Path(__file__).resolve().parents[2] / "eval" / "results" / "extraction_accuracy.json"
Z95 = 1.96


def chapman(n1: int, n2: int, m: int) -> dict[str, Any]:
    """Chapman capture-recapture estimate with a 95% interval.

    n1, n2: relevant papers found by each channel; m: found by both.
    Returns population estimate (`estimate`, `low`, `high`), `union` and the
    coverage fraction with its bounds. With no overlap the estimate is
    undefined: `conservative` is True and `coverage` is only a placeholder that
    callers must not report (see `run`, which treats it as "no estimate").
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


def wilson(k: int, n: int) -> tuple[float, float]:
    """Wilson 95% interval for a proportion k/n."""
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + Z95**2 / n
    centre = (p + Z95**2 / (2 * n)) / d
    half = Z95 * math.sqrt(p * (1 - p) / n + Z95**2 / (4 * n * n)) / d
    return max(0.0, centre - half), min(1.0, centre + half)


def stratified(papers: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Chapman estimated separately for the less and the more cited half of the papers found by
    A or B, then added. None when either half has no overlap between the two searches."""
    found = sorted(
        (p for p in papers if {"A", "B"} & set(p.get("channels") or [])),
        key=lambda p: (p.get("citations") or 0, p["_id"]),
    )
    half = len(found) // 2
    parts = []
    for group in (found[:half], found[half:]):
        a = {p["_id"] for p in group if "A" in (p.get("channels") or [])}
        b = {p["_id"] for p in group if "B" in (p.get("channels") or [])}
        r = chapman(len(a), len(b), len(a & b))
        if r["conservative"]:
            return None
        parts.append(r)
    union = sum(r["union"] for r in parts)
    est, low, high = (sum(r[k] for r in parts) for k in ("estimate", "low", "high"))
    cov = lambda n: min(1.0, union / n) if n > 0 else 0.0  # noqa: E731
    return {"union": union, "estimate": est, "low": low, "high": high,
            "coverage": cov(est), "coverageLow": cov(high), "coverageHigh": cov(low)}


async def run(ctx: StageContext) -> None:
    # Papers placed from their titles have no abstract, and the figure is about papers that do.
    relevant = [p for p in ctx.relevant_papers() if not p.get("titleOnly")]
    a = {p["_id"] for p in relevant if "A" in (p.get("channels") or [])}
    b = {p["_id"] for p in relevant if "B" in (p.get("channels") or [])}
    pooled = chapman(len(a), len(b), len(a & b))
    has_overlap = not pooled["conservative"]
    strat = stratified(relevant) if has_overlap else None
    cl = ctx.project.get("citationList") or None
    listed_rel = int((cl or {}).get("listedRelevant") or 0)
    recall = None
    if cl and listed_rel >= MIN_LISTED:
        recall = min(1.0, int(cl.get("foundBySearch") or 0) / listed_rel)

    # The figure is an upper bound, so the lowest available estimate is the one used.
    options = [(v, m) for v, m in ((recall, "citation-list"), (strat and strat["coverage"], "stratified"),
                                   (pooled["coverage"] if has_overlap else None, "pooled")) if v is not None]
    if options:
        coverage, method = min(options, key=lambda o: o[0])
    else:
        coverage, method = NO_ESTIMATE_COVERAGE, "none"

    detail: dict[str, Any] = {k: pooled[k] for k in ("a", "b", "both", "union")}
    for k in ("estimate", "low", "high"):
        detail[k] = pooled[k] if has_overlap else None
    detail["n"] = pooled["union"]
    if method == "citation-list":
        low, high = wilson(int(cl["foundBySearch"]), listed_rel)
    elif method == "stratified":
        low, high = strat["coverageLow"], strat["coverageHigh"]
    elif method == "pooled":
        low, high = pooled["coverageLow"], pooled["coverageHigh"]
    else:
        low = high = None
    detail.update(
        coverageLow=low,
        coverageHigh=high,
        method=method,
        recall=recall,
        stratified=strat["coverage"] if strat else None,
        pooled=pooled["coverage"] if has_overlap else None,
        estimated=method != "none",
        citationList=cl,
    )
    ctx.update_project(
        coverage=coverage,
        coverageDetail=detail,
        extraction=extraction_accuracy(),
        extractionMeasured=extraction_measured(),
    )
    if recall is not None:
        await ctx.log(
            f"Of the {listed_rel} papers this field cites most often, the searches found {cl['foundBySearch']} "
            f"({round(recall * 100)}%). Coverage of the whole field is probably lower."
        )
    if method in ("stratified", "pooled"):
        await ctx.log(
            f"The overlap between the two searches suggests they found at most about {round(coverage * 100)}% "
            "of the relevant papers that have an abstract."
        )
    elif method == "none" or not has_overlap:
        if not has_overlap:
            await ctx.log("The two searches found no papers in common, so how much of the field they cover could not be estimated.")
        if method == "none":
            await ctx.log("Coverage is therefore treated as low when judging whether a gap is still open.")
