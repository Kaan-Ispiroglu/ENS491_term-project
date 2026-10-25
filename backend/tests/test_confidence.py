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
    assert any("how likely" in d["text"] for t, d in events if t == "log")
