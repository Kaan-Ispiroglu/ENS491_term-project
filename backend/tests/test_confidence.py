import asyncio

import pytest

from backend.pipeline import confidence
from backend.pipeline.base import StageContext


def ts_p_open(prior, coverage, extraction):
    d = coverage * extraction
    return (1 - prior) / (1 - prior + prior * (1 - d))


@pytest.mark.parametrize("args", [(0.5, 0.8, 0.9), (0.4, 0.74, 0.82), (0.35, 0.5, 0.5), (0.5, 1.0, 1.0), (0.5, 0.0, 0.9)])
def test_p_open_matches_web_formula(args):
    assert confidence.p_open(*args) == pytest.approx(ts_p_open(*args))


def test_rank_ordering_and_unchecked_default():
    base = {"detectorScore": 0.8, "feasibility": 0.6}
    unchecked = confidence.rank(base)
    assert unchecked == pytest.approx(0.8 * 0.2 * 0.8)
    open_gap = {**base, "confidence": {"prior": 0.5, "coverage": 0.8, "extraction": 0.9, "papersChecked": 5}}
    closed = {**base, "pOpenOverride": 0.08}
    assert confidence.rank(open_gap) > unchecked > confidence.rank(closed)


def test_priors_file_override(tmp_path):
    f = tmp_path / "priors.json"
    f.write_text('{"empty-cell": 0.3, "bogus": 0.9}')
    p = confidence.load_priors(f)
    assert p["empty-cell"] == 0.3 and p["persistent"] == 0.4 and "bogus" not in p
    assert confidence.load_priors(tmp_path / "missing.json")["empty-cell"] == 0.5


def test_run_sets_confidence_only_for_checked(db):
    pid = "p1"
    db.gaps.insert_many(
        [
            {"_id": "a", "projectId": pid, "kind": "empty-cell", "verdict": "open", "detectorScore": 0.5, "feasibility": 0.5,
             "tribunal": {"checkedAt": "2026-01-01", "candidates": [1, 2, 3]}},
            {"_id": "b", "projectId": pid, "kind": "empty-cell", "verdict": "unverified", "detectorScore": 0.5, "feasibility": 0.5},
            {"_id": "c", "projectId": pid, "kind": "persistent", "verdict": "closed", "pOpenOverride": 0.08,
             "detectorScore": 0.5, "feasibility": 0.5},
        ]
    )
    events = []

    async def emit(t, d):
        events.append((t, d))

    project = {"_id": pid, "coverage": 0.8, "extraction": 0.9, "dims": [], "window": [2020, 2026]}
    ctx = StageContext(project=project, db=db, llm=None, openalex=None, settings=None, emit=emit)  # type: ignore[arg-type]
    asyncio.run(confidence.run(ctx))
    a, b, c = (db.gaps.find_one({"_id": i}) for i in "abc")
    assert a["confidence"] == {"prior": 0.5, "coverage": 0.8, "extraction": 0.9, "papersChecked": 3, "extractionMeasured": False}
    assert a["rank"] == pytest.approx(confidence.rank(a))
    assert "confidence" not in b and b["rank"] == pytest.approx(0.5 * 0.2 * 0.75)
    assert c["pOpenOverride"] == 0.08 and c["confidence"]["prior"] == 0.4
    assert c["rank"] == pytest.approx(0.5 * 0.08 * 0.75)
    assert any("how open" in d["text"] for t, d in events if t == "log")


@pytest.mark.parametrize(
    "gap,band",
    [
        ({"verdict": "closed"}, "unlikely"),
        ({"verdict": "partial"}, "uncertain"),
        ({"verdict": "open", "expected": 3}, "likely"),
        ({"verdict": "open", "expected": 4.6}, "likely"),
        ({"verdict": "open", "expected": 2.9}, "uncertain"),
        ({"verdict": "open"}, "uncertain"),
        ({"verdict": "unverified", "kind": "empty-cell", "expected": 9}, None),
        ({"verdict": "unverified", "kind": "persistent"}, None),
        ({"kind": "empty-cell"}, None),
    ],
)
def test_gap_band(gap, band):
    assert confidence.gap_band(gap) == band


def test_partial_halves_probability_and_closed_override_holds():
    conf = {"prior": 0.5, "coverage": 0.8, "extraction": 0.9, "papersChecked": 5}
    full = confidence.gap_probability({"verdict": "open", "confidence": conf})
    assert full == pytest.approx(confidence.p_open(0.5, 0.8, 0.9))
    assert confidence.gap_probability({"verdict": "partial", "confidence": conf}) == pytest.approx(full / 2)
    assert confidence.gap_probability({"verdict": "closed", "pOpenOverride": 0.03, "confidence": conf}) == 0.03
    assert confidence.gap_probability({"verdict": "unverified"}) is None


def test_run_default_extraction_is_the_configured_one(db):
    from backend.config import get_settings

    db.gaps.insert_one({"_id": "a", "projectId": "p", "kind": "empty-cell", "verdict": "open", "detectorScore": 0.5,
                        "feasibility": 0.5, "tribunal": {"checkedAt": "x", "candidates": []}})

    async def emit(t, d):
        pass

    ctx = StageContext(project={"_id": "p", "dims": []}, db=db, llm=None, openalex=None, settings=None, emit=emit)  # type: ignore[arg-type]
    asyncio.run(confidence.run(ctx))
    assert db.gaps.find_one({"_id": "a"})["confidence"]["extraction"] == get_settings().default_extraction_accuracy


# ── Measured likelihood per gap (P7) ─────────────────────────────────────────

import json
from pathlib import Path

CASES = json.loads((Path(__file__).parent / "fixtures" / "likelihood_cases.json").read_text())["cases"]
GOOD = {"pi0": 0.5, "s": 0.6, "lambda": 3.0, "f": 0.1,
        "n": {"backtestGaps": 30, "sensitivityCells": 20, "partial": 20, "closersRead": 30}}


def write_params(tmp_path, **over):
    d = {**GOOD, **over}
    f = tmp_path / "likelihood.json"
    f.write_text(json.dumps(d))
    return f


@pytest.fixture
def measured(tmp_path, monkeypatch):
    f = write_params(tmp_path)
    monkeypatch.setattr(confidence, "LIKELIHOOD_FILE", f)
    return f


def _case_gap(c):
    g = {"kind": "empty-cell", "verdict": c["verdict"], "expected": c["expected"]}
    if "closingPapers" in c:
        g["closingPapers"] = c["closingPapers"]
    return g


@pytest.mark.parametrize("c", CASES, ids=[c["name"] for c in CASES])
def test_shared_cases(c):
    params = {**c["params"], "calibratedOn": 30}
    assert confidence.p_before_check(c["expected"], c["params"]["pi0"]) == pytest.approx(c["p0"], abs=1e-6)
    assert confidence.gap_probability_v2(_case_gap(c), params) == pytest.approx(c["p"], abs=1e-6)
    stored = confidence.measured_confidence(_case_gap(c), params)
    assert stored["p"] == pytest.approx(c["p"], abs=1e-6) and stored["measured"] is True and stored["model"] == "v2"
    assert confidence.percent(stored["p"]) == c["percent"]
    # what the web recomputes from the stored inputs
    assert confidence.probability_from_inputs(stored, c["verdict"]) == pytest.approx(stored["p"])


def test_monotonicity():
    p0 = confidence.p_before_check
    assert p0(0.5, 0.4) < p0(2, 0.4) < p0(5, 0.4)
    assert confidence.p_after_open(0.5, 0.2) < confidence.p_after_open(0.5, 0.8)
    assert confidence.p_after_closed(0.5, 0.2, 1) > confidence.p_after_closed(0.5, 0.2, 2) >= confidence.p_after_closed(0.5, 0.2, 3)
    assert confidence.p_after_partial(0.5, 1) > confidence.p_after_partial(0.5, 4)


def test_qualifying_thresholds(tmp_path):
    assert confidence.load_likelihood(tmp_path / "missing.json") is None
    assert confidence.load_likelihood(write_params(tmp_path))["calibratedOn"] == 30
    assert confidence.load_likelihood(write_params(tmp_path, n={**GOOD["n"], "backtestGaps": 29})) is None
    assert confidence.load_likelihood(write_params(tmp_path, n={**GOOD["n"], "sensitivityCells": 19})) is None
    assert confidence.load_likelihood(write_params(tmp_path, pi0=0.0)) is None
    assert confidence.load_likelihood(write_params(tmp_path, s=None)) is None
    # lambda needs 20 partly-open gaps behind it
    assert confidence.load_likelihood(write_params(tmp_path, n={**GOOD["n"], "partial": 19}))["lambda"] is None
    assert confidence.load_likelihood(write_params(tmp_path, **{"lambda": None}))["lambda"] is None


def test_partial_without_lambda_has_no_number(tmp_path):
    params = confidence.load_likelihood(write_params(tmp_path, **{"lambda": None}))
    gap = {"kind": "empty-cell", "verdict": "partial", "expected": 1}
    assert confidence.gap_probability_v2(gap, params) is None
    assert confidence.measured_confidence(gap, params) is None
    assert confidence.gap_probability({**gap, "confidence": {"prior": 0.5, "coverage": 0.8, "extraction": 0.9}}, params) == pytest.approx(
        confidence.p_open(0.5, 0.8, 0.9) / 2
    )


def test_other_kinds_and_user_closed_keep_old_path(tmp_path):
    params = confidence.load_likelihood(write_params(tmp_path))
    assert confidence.gap_probability_v2({"kind": "persistent", "verdict": "open"}, params) is None
    user = {"kind": "empty-cell", "verdict": "closed", "closingPapers": 2, "userClosed": True, "pOpenOverride": 0.08}
    assert confidence.gap_probability(user, params) == 0.08


def test_run_stores_measured_confidence_and_band_otherwise(db, measured, tmp_path, monkeypatch):
    pid = "p1"
    gap = {"projectId": pid, "kind": "empty-cell", "verdict": "open", "expected": 2, "detectorScore": 0.5, "feasibility": 0.5,
           "tribunal": {"checkedAt": "2026-01-01", "candidates": [1, 2]}}
    db.gaps.insert_one({"_id": "a", **gap})
    project = {"_id": pid, "coverage": 0.8, "extraction": 0.9, "dims": [], "window": [2020, 2026]}
    ctx = StageContext(project=project, db=db, llm=None, openalex=None, settings=None, emit=lambda *_: asyncio.sleep(0))  # type: ignore[arg-type]
    asyncio.run(confidence.run(ctx))
    a = db.gaps.find_one({"_id": "a"})
    c = a["confidence"]
    assert c["measured"] is True and c["model"] == "v2" and c["calibratedOn"] == 30 and c["verdict"] == "open"
    assert c["p"] == pytest.approx(0.948646, abs=1e-6) and c["pi0"] == 0.5 and c["s"] == 0.6 and c["expected"] == 2
    assert a["rank"] == pytest.approx(0.5 * c["p"] * 0.75)
    assert confidence.band_label(a) == "About 95% likely still open"
    assert "Calibrated on 30 gaps from the backtest." in confidence.band_basis(a)
    assert "expected to hold about 2.0 papers" in confidence.band_basis(a)
    # a changed verdict makes the stored figure stale: back to the band
    assert confidence.band_label({**a, "verdict": "closed", "closingPapers": 1}) == "Probably already studied"
    # below the thresholds: the band, no measured fields
    monkeypatch.setattr(confidence, "LIKELIHOOD_FILE", write_params(tmp_path, n={**GOOD["n"], "backtestGaps": 10}))
    asyncio.run(confidence.run(ctx))
    a = db.gaps.find_one({"_id": "a"})
    assert "measured" not in a["confidence"]
    assert confidence.band_label(a) == "Uncertain" and "will be given as a percentage" in confidence.band_basis(a)
