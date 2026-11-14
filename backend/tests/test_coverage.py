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


# ---- which estimate supplies `coverage` ------------------------------------------------


def _run(db, monkeypatch, tmp_path, channels_by_i, citation_list=None):
    """channels_by_i: list of channel lists; paper i has i citations and id p1:NN."""
    monkeypatch.setattr(coverage, "ACCURACY_FILE", tmp_path / "none.json")
    proj = {"_id": "p1", "topic": "t", "dims": [], "window": [2020, 2024]}
    if citation_list:
        proj["citationList"] = citation_list
    db.projects.insert_one(proj)
    for i, ch in enumerate(channels_by_i):
        db.papers.insert_one({"_id": f"p1:{i:02d}", "projectId": "p1", "relevant": True, "channels": ch, "citations": i})
    logs = []

    async def emit(kind, data):
        logs.append(data.get("text"))

    ctx = StageContext(project=db.projects.find_one({"_id": "p1"}), db=db, llm=get_router(),
                       openalex=get_openalex(), settings=get_settings(), emit=emit)
    asyncio.run(coverage.run(ctx))
    return db.projects.find_one({"_id": "p1"}), [t for t in logs if t]


def _stratified_case():
    # Low half (papers 0-9): A = 0-5, B = 4-9, both = 4,5 -> chapman(6, 6, 2): est 7*7/3-1 = 15.333, union 10.
    # High half (10-19): A = 10-16, B = 13-19, both = 13-16 -> chapman(7, 7, 4): est 8*8/5-1 = 11.8, union 10.
    # Stratified: 20 / 27.133 = 0.7371. Pooled: chapman(13, 13, 6): est 14*14/7-1 = 27, union 20 -> 0.7407.
    ch = [["A"]] * 4 + [["A", "B"]] * 2 + [["B"]] * 4
    ch += [["A"]] * 3 + [["A", "B"]] * 4 + [["B"]] * 3
    return ch


def test_coverage_stratified_is_chosen_when_lowest(db, monkeypatch, tmp_path):
    p, logs = _run(db, monkeypatch, tmp_path, _stratified_case())
    d = p["coverageDetail"]
    assert d["method"] == "stratified" and d["estimated"] is True and d["recall"] is None
    assert d["stratified"] == pytest.approx(20 / (7 * 7 / 3 - 1 + 8 * 8 / 5 - 1), rel=1e-6)
    assert d["pooled"] == pytest.approx(20 / 27)
    assert p["coverage"] == pytest.approx(d["stratified"]) and 0.737 < p["coverage"] < 0.738
    assert d["a"] == 13 and d["b"] == 13 and d["both"] == 6 and d["union"] == 20 and d["n"] == 20
    assert d["coverageLow"] < p["coverage"] <= d["coverageHigh"]
    assert any("at most" in t and "%" in t for t in logs)


def test_coverage_pooled_when_a_half_has_no_overlap(db, monkeypatch, tmp_path):
    # Low half: A = 0-4, B = 5-9, no overlap, so no stratified estimate.
    # High half: all ten papers found by both. Pooled: chapman(15, 15, 10): est 16*16/11-1 = 22.2727, union 20.
    ch = [["A"]] * 5 + [["B"]] * 5 + [["A", "B"]] * 10
    p, _ = _run(db, monkeypatch, tmp_path, ch)
    d = p["coverageDetail"]
    assert d["method"] == "pooled" and d["stratified"] is None
    assert p["coverage"] == pytest.approx(20 / (16 * 16 / 11 - 1))
    assert d["coverageLow"] == pytest.approx(coverage.chapman(15, 15, 10)["coverageLow"])


def test_coverage_recall_wins_when_lowest(db, monkeypatch, tmp_path):
    # 10 papers found by both: stratified and pooled are 1.0. Recall = 10 / 40 = 0.25.
    cl = {"k": 3, "listed": 50, "listedRelevant": 40, "foundBySearch": 10, "added": 5, "addedRelevant": 3, "noAbstract": 4}
    p, logs = _run(db, monkeypatch, tmp_path, [["A", "B"]] * 10, cl)
    d = p["coverageDetail"]
    assert d["method"] == "citation-list" and p["coverage"] == pytest.approx(0.25) and d["recall"] == pytest.approx(0.25)
    assert d["stratified"] == pytest.approx(1.0) and d["pooled"] == pytest.approx(1.0)
    assert d["citationList"] == cl
    # Wilson 95% for 10/40: about 0.142 to 0.403
    assert d["coverageLow"] == pytest.approx(0.1418, abs=2e-3) and d["coverageHigh"] == pytest.approx(0.4021, abs=2e-3)
    assert logs[0] == ("Of the 40 papers this field cites most often, the searches found 10 (25%). "
                       "Coverage of the whole field is probably lower.")


def test_coverage_recall_needs_twenty_listed(db, monkeypatch, tmp_path):
    cl = {"k": 3, "listed": 30, "listedRelevant": 19, "foundBySearch": 1, "added": 0, "addedRelevant": 0, "noAbstract": 0}
    p, _ = _run(db, monkeypatch, tmp_path, [["A", "B"]] * 10, cl)
    assert p["coverageDetail"]["recall"] is None and p["coverageDetail"]["method"] != "citation-list"


def test_coverage_no_overlap_means_no_estimate(db, monkeypatch, tmp_path):
    p, logs = _run(db, monkeypatch, tmp_path, [["A"]] * 5 + [["B"]] * 5)
    d = p["coverageDetail"]
    assert d["method"] == "none" and d["estimated"] is False and p["coverage"] == 0.25
    assert d["pooled"] is None and d["stratified"] is None and d["recall"] is None
    assert d["estimate"] is None and d["coverageLow"] is None
    assert logs[0] == "The two searches found no papers in common, so how much of the field they cover could not be estimated."
    assert not any("%" in t and "found" in t and "about" in t for t in logs)


def test_coverage_no_overlap_but_recall_available(db, monkeypatch, tmp_path):
    cl = {"k": 3, "listed": 30, "listedRelevant": 25, "foundBySearch": 5, "added": 0, "addedRelevant": 0, "noAbstract": 0}
    p, _ = _run(db, monkeypatch, tmp_path, [["A"]] * 5 + [["B"]] * 5, cl)
    d = p["coverageDetail"]
    assert d["method"] == "citation-list" and d["estimated"] is True and p["coverage"] == pytest.approx(0.2)
