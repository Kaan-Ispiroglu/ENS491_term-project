import asyncio

import pytest

from backend.config import get_settings
from backend.llm.router import get_router
from backend.pipeline import coverage
from backend.pipeline.base import StageContext
from backend.sources.openalex import get_openalex


def test_chapman_known_values():
    r = coverage.chapman(100, 80, 40)
    assert r["union"] == 140
    assert r["estimate"] == pytest.approx(101 * 81 / 41 - 1)
    var = 101 * 81 * 60 * 40 / (41**2 * 42)
    assert r["high"] == pytest.approx(r["estimate"] + 1.96 * var**0.5)
    assert r["coverage"] == pytest.approx(140 / r["estimate"])
    assert r["coverageLow"] < r["coverage"] <= r["coverageHigh"] <= 1


def test_chapman_full_overlap_and_no_overlap():
    full = coverage.chapman(50, 50, 50)
    assert full["estimate"] == pytest.approx(50)
    assert full["coverage"] == 1.0
    none = coverage.chapman(10, 10, 0)
    assert none["conservative"] and none["coverage"] == pytest.approx(20 / 101)
    assert coverage.chapman(0, 0, 0)["coverage"] == 0.0


def test_extraction_accuracy_default_and_file(tmp_path, monkeypatch):
    monkeypatch.setattr(coverage, "ACCURACY_FILE", tmp_path / "none.json")
    assert coverage.extraction_accuracy() == get_settings().default_extraction_accuracy
    f = tmp_path / "acc.json"
    f.write_text('{"overall": 0.91}')
    monkeypatch.setattr(coverage, "ACCURACY_FILE", f)
    assert coverage.extraction_accuracy() == 0.91


def test_run_writes_project(db, monkeypatch, tmp_path):
    monkeypatch.setattr(coverage, "ACCURACY_FILE", tmp_path / "none.json")
    db.projects.insert_one({"_id": "p1", "topic": "t", "dims": [], "window": [2020, 2024]})
    for i in range(10):
        ch = ["A"] * (i < 7) + ["B"] * (i >= 4)
        db.papers.insert_one({"_id": f"p1:{i}", "projectId": "p1", "relevant": True, "channels": ch})
    db.papers.insert_one({"_id": "p1:x", "projectId": "p1", "relevant": False, "channels": ["A", "B"]})
    logs = []

    async def emit(kind, data):
        logs.append((kind, data))

    ctx = StageContext(
        project=db.projects.find_one({"_id": "p1"}), db=db, llm=get_router(), openalex=get_openalex(),
        settings=get_settings(), emit=emit,
    )
    asyncio.run(coverage.run(ctx))
    p = db.projects.find_one({"_id": "p1"})
    assert p["coverageDetail"]["a"] == 7 and p["coverageDetail"]["b"] == 6 and p["coverageDetail"]["both"] == 3
    assert 0 < p["coverage"] <= 1
    assert p["extraction"] == get_settings().default_extraction_accuracy
    text = next(d["text"] for k, d in logs if k == "log")
    assert "capture" not in text.lower() and "%" in text
