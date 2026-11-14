"""How likely each checked gap is still open, and the final ranking."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from backend.config import get_settings
from backend.pipeline.base import StageContext

PRIORS: dict[str, float] = {"empty-cell": 0.5, "persistent": 0.4, "contradiction": 0.35, "bridge": 0.5}
PRIORS_FILE = Path(__file__).resolve().parents[2] / "eval" / "results" / "priors.json"
UNCHECKED_P = 0.2
DEFAULT_COVERAGE = 0.5

LIKELIHOOD_FILE = Path(__file__).resolve().parents[2] / "eval" / "results" / "likelihood.json"
# A percentage is shown only when its inputs rest on at least this much measurement.
MIN_BACKTEST_GAPS = 30
MIN_SENSITIVITY_CELLS = 20
MIN_PARTIAL = 20  # partly-open gaps needed before the likelihood ratio for that verdict is trusted
P_FLOOR_CLOSED = 0.01
_LOAD: Any = object()  # "read the parameters file" marker; None means "no measured parameters"


def _num(v: Any) -> float | None:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def load_likelihood(path: Path | None = None) -> dict[str, Any] | None:
    """Measured parameters for the per-gap likelihood, or None unless the file exists and qualifies.

    Qualifying: pi0, s and f are proper probabilities and the file records at least MIN_BACKTEST_GAPS backtest
    gaps and MIN_SENSITIVITY_CELLS sensitivity cells. `lambda` is kept only with at least MIN_PARTIAL
    partly-open gaps behind it. Mirrors the tolerant reading of load_priors.
    """
    try:
        data = json.loads((path or LIKELIHOOD_FILE).read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    pi0, s, f = _num(data.get("pi0")), _num(data.get("s")), _num(data.get("f"))
    n = data.get("n") if isinstance(data.get("n"), dict) else {}
    if pi0 is None or s is None or f is None or not (0 < pi0 < 1 and 0 <= s < 1 and 0 < f < 1):
        return None
    n_gaps = _num(n.get("backtestGaps")) or 0
    if n_gaps < MIN_BACKTEST_GAPS or (_num(n.get("sensitivityCells")) or 0) < MIN_SENSITIVITY_CELLS:
        return None
    lam = _num(data.get("lambda"))
    if lam is None or lam <= 0 or (_num(n.get("partial")) or 0) < MIN_PARTIAL:
        lam = None
    return {"pi0": pi0, "s": s, "lambda": lam, "f": f, "calibratedOn": int(n_gaps)}


def p_before_check(expected: float, pi0: float) -> float:
    """Chance an empty combination is truly unstudied, before any check (P0)."""
    return pi0 / (pi0 + (1 - pi0) * math.exp(-max(expected, 0.0)))


def p_after_open(p0: float, s: float) -> float:
    """After the check found nothing, given detection rate s."""
    return p0 / (p0 + (1 - p0) * (1 - s))


def p_after_partial(p0: float, lam: float) -> float:
    """After a partly open verdict, with likelihood ratio lam (at least 1)."""
    return p0 / (p0 + (1 - p0) * max(lam, 1.0))


def p_after_closed(p0: float, f: float, k: int) -> float:
    """After k confirmed closing papers, each wrong with chance f."""
    w = p0 * f**k
    return max(w / (w + (1 - p0)), P_FLOOR_CLOSED)


def probability_from_inputs(c: dict[str, Any], verdict: str) -> float | None:
    """The v2 likelihood from the inputs stored on a gap's confidence; None when the verdict has no measured formula."""
    p0 = p_before_check(float(c.get("expected") or 0), float(c["pi0"]))
    if verdict == "open":
        return p_after_open(p0, float(c["s"]))
    if verdict == "partial":
        return None if c.get("lambda") is None else p_after_partial(p0, float(c["lambda"]))
    if verdict == "closed":
        k = int(c.get("closingPapers") or 0)
        return p_after_closed(p0, float(c["f"]), k) if k >= 1 else None
    return None


def _v2_inputs(gap: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
    return {
        "expected": float(gap.get("expected") or 0),
        "pi0": params["pi0"],
        "s": params["s"],
        "lambda": params["lambda"],
        "f": params["f"],
        "closingPapers": gap.get("closingPapers"),
    }


def gap_probability_v2(gap: dict[str, Any], params: dict[str, Any]) -> float | None:
    """Measured likelihood that an unstudied-combination gap is still open; None when it does not apply."""
    if gap.get("kind", "empty-cell") != "empty-cell" or gap.get("userClosed"):
        return None
    return probability_from_inputs(_v2_inputs(gap, params), gap.get("verdict", "unverified"))


def measured_confidence(gap: dict[str, Any], params: dict[str, Any] | None) -> dict[str, Any] | None:
    """Fields stored on `confidence` when the likelihood is measured; the web recomputes `p` from the inputs."""
    p = gap_probability_v2(gap, params) if params else None
    if p is None:
        return None
    return {
        "model": "v2",
        **{k: v for k, v in _v2_inputs(gap, params).items() if v is not None},
        "calibratedOn": params["calibratedOn"],
        "verdict": gap["verdict"],
        "p": p,
        "measured": True,
    }


def measured_p(gap: dict[str, Any]) -> float | None:
    """The measured probability to display, recomputed from the stored inputs; None means show the band.

    Mirrored by measuredP in web/src/data/generate.ts. Ignored when the verdict changed since it was computed.
    """
    c = gap.get("confidence") or {}
    if not (c.get("measured") is True and c.get("model") == "v2" and c.get("verdict") == gap.get("verdict")):
        return None
    try:
        return probability_from_inputs(c, c["verdict"])
    except (KeyError, TypeError, ValueError):
        return None


def percent(p: float) -> int:
    return int(math.floor(p * 100 + 0.5))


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


def gap_probability(gap: dict[str, Any], params: Any = _LOAD) -> float | None:
    """Internal number for ranking and the backtest: measured v2 when parameters qualify, else the older formula."""
    params = load_likelihood() if params is _LOAD else params
    if params:
        p2 = gap_probability_v2(gap, params)
        if p2 is not None:
            return p2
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
    if measured_p(gap) is not None:
        return f"{out} Calibrated on {gap['confidence']['calibratedOn']} gaps from the backtest."
    return f"{out} {CALIBRATION_NOTE}"


def band_label(gap: dict[str, Any]) -> str:
    p = measured_p(gap)
    if p is not None:
        return f"About {percent(p)}% likely still open"
    return BAND_LABEL.get(gap_band(gap) or "", "Not checked yet")


def rank(gap: dict[str, Any], params: Any = _LOAD) -> float:
    p = gap_probability(gap, params)
    p = UNCHECKED_P if p is None else p
    return gap.get("detectorScore", 0.0) * p * (0.5 + gap.get("feasibility", 0.0) / 2)


def was_checked(gap: dict[str, Any]) -> bool:
    return bool((gap.get("tribunal") or {}).get("checkedAt")) or gap.get("verdict", "unverified") != "unverified"


async def run(ctx: StageContext) -> None:
    priors = load_priors()
    params = load_likelihood()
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
            gap["confidence"].update(measured_confidence(gap, params) or {})
        ctx.db.gaps.update_one(
            {"_id": gap["_id"]},
            {"$set": {"confidence": gap["confidence"], "rank": rank(gap, params)}}
            if gap.get("confidence")
            else {"$set": {"rank": rank(gap, params)}},
        )
    await ctx.log("Rated how open each checked gap still looks")
