"""How likely each checked gap is still open, and the final ranking."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from backend.config import get_settings
from backend.pipeline.base import StageContext

PRIORS: dict[str, float] = {"empty-cell": 0.5, "persistent": 0.4, "contradiction": 0.35, "bridge": 0.5}
PRIORS_FILE = Path(__file__).resolve().parents[2] / "eval" / "results" / "priors.json"
UNCHECKED_P = 0.2
DEFAULT_COVERAGE = 0.5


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
    p = p_open(c["prior"], c["coverage"], c["extraction"])
    # "Partly open" must not rank level with "open".
    return p / 2 if gap.get("verdict") == "partial" else p


BAND_LABEL = {"likely": "Likely still open", "uncertain": "Uncertain", "unlikely": "Probably already studied"}
LIKELY_EXPECTED = 3.0  # papers a combination would hold by chance, from which an unclosed empty cell counts as likely open


def gap_band(gap: dict[str, Any]) -> str | None:
    """Plain-language band for "still open"; None while the gap has not been checked. Mirrored by gapBand in web/src/data/generate.ts."""
    verdict = gap.get("verdict", "unverified")
    if verdict == "closed":
        return "unlikely"
    if verdict == "partial":
        return "uncertain"
    if verdict == "open":
        return "likely" if float(gap.get("expected") or 0) >= LIKELY_EXPECTED else "uncertain"
    return None


CALIBRATION_NOTE = "The figure will be given as a percentage once it has been calibrated against the evaluation."
_FOUND = {
    "closed": "found a paper on both ideas together",
    "partial": "found work on one of the two ideas that refers to the other, but none that covers both",
    "open": "found none that covers both ideas or comes close",
}


def band_basis(gap: dict[str, Any]) -> str | None:
    """What the band rests on, in plain words; None while the gap has not been checked."""
    found = _FOUND.get(gap.get("verdict", "unverified"))
    if found is None:
        return None
    n_close = gap.get("closingPapers")
    if gap.get("verdict") == "closed" and n_close:
        found = f"found {n_close} papers on both ideas together" if n_close > 1 else "found a paper on both ideas together"
    n = (gap.get("confidence") or {}).get("papersChecked")
    out = f"The prior-work check read {n} papers and {found}." if n is not None else f"The prior-work check {found}."
    if gap.get("expected") is not None:
        out += f" By chance alone this combination would be expected to hold about {float(gap['expected']):.1f} papers."
    return f"{out} {CALIBRATION_NOTE}"


def band_label(gap: dict[str, Any]) -> str:
    return BAND_LABEL.get(gap_band(gap) or "", "Not checked yet")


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
    extraction = get_settings().default_extraction_accuracy if extraction is None else float(extraction)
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
    await ctx.log("Rated how open each checked gap still looks")
