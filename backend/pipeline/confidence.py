"""How likely each checked gap is still open, and the final ranking."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from backend.pipeline.base import StageContext

PRIORS: dict[str, float] = {"empty-cell": 0.5, "persistent": 0.4, "contradiction": 0.35, "bridge": 0.5}
PRIORS_FILE = Path(__file__).resolve().parents[2] / "eval" / "results" / "priors.json"
UNCHECKED_P = 0.2
DEFAULT_COVERAGE = 0.5
DEFAULT_EXTRACTION = 0.5


def load_priors(path: Path = PRIORS_FILE) -> dict[str, float]:
    """Built-in priors, overridden by values measured in the evaluation when that file exists."""
    priors = dict(PRIORS)
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return priors
    data = data.get("priors", data) if isinstance(data, dict) else {}
    for kind, v in data.items():
        if kind in priors and isinstance(v, (int, float)) and 0 < v < 1:
            priors[kind] = float(v)
    return priors


def p_open(prior: float, coverage: float, extraction: float) -> float:
    """Chance a gap is still open given that the prior-work check found nothing that closes it."""
    d = coverage * extraction
    return (1 - prior) / (1 - prior + prior * (1 - d))


def gap_probability(gap: dict[str, Any]) -> float | None:
    if gap.get("pOpenOverride") is not None:
        return float(gap["pOpenOverride"])
    c = gap.get("confidence")
    if not c:
        return None
    return p_open(c["prior"], c["coverage"], c["extraction"])


def rank(gap: dict[str, Any]) -> float:
    p = gap_probability(gap)
    p = UNCHECKED_P if p is None else p
    return gap.get("detectorScore", 0.0) * p * (0.5 + gap.get("feasibility", 0.0) / 2)


def was_checked(gap: dict[str, Any]) -> bool:
    return bool((gap.get("tribunal") or {}).get("checkedAt")) or gap.get("verdict", "unverified") != "unverified"


async def run(ctx: StageContext) -> None:
    priors = load_priors()
    coverage = ctx.project.get("coverage")
    extraction = ctx.project.get("extraction")
    coverage = DEFAULT_COVERAGE if coverage is None else float(coverage)
    extraction = DEFAULT_EXTRACTION if extraction is None else float(extraction)
    for gap in list(ctx.db.gaps.find({"projectId": ctx.project_id})):
        if was_checked(gap):
            gap["confidence"] = {
                "prior": priors.get(gap.get("kind", "empty-cell"), 0.5),
                "coverage": coverage,
                "extraction": extraction,
                "papersChecked": len((gap.get("tribunal") or {}).get("candidates") or []),
                "extractionMeasured": bool(ctx.project.get("extractionMeasured")),
            }
        ctx.db.gaps.update_one(
            {"_id": gap["_id"]},
            {"$set": {"confidence": gap["confidence"], "rank": rank(gap)}}
            if gap.get("confidence")
            else {"$set": {"rank": rank(gap)}},
        )
    await ctx.log("Estimated how likely each checked gap is still open")
