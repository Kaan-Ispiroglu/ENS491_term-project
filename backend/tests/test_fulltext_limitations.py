"""Recurring limitations from full-text Limitations sections (FULL_TEXT=1)."""

from __future__ import annotations

import asyncio

import pytest

from backend.config import get_settings
from backend.pipeline import detect
from backend.tests.test_detect import make_ctx, make_papers

SENT = "Our evaluation covers only one laboratory dataset of cylindrical cells at room temperature."


@pytest.fixture
def full_text_on(monkeypatch):
    monkeypatch.setenv("FULL_TEXT", "1")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def cache_full_text(db, papers, idx):
    for i in idx:
        p = papers[i]
        db.fulltext.insert_one({"_id": f"p1:{p['id']}", "paperId": p["id"], "status": "ok", "sections": [
            {"section": "Methods", "text": "We train a network on the laboratory dataset."},
            {"section": "Limitations", "text": f"{SENT} Short one."},
        ]})


def test_limitations_sections_make_a_recurring_limitation(db, full_text_on):
    papers = make_papers()
    events = []
    ctx = make_ctx(db, papers, events)
    cache_full_text(db, papers, [0, 1, 2])
    asyncio.run(detect.run(ctx))
    lims = [g for g in db.gaps.find({"projectId": "p1", "kind": "persistent"})]
    assert lims, "three papers from different years state the same limitation"
    g = lims[0]
    assert all(q["section"] == "Limitations" and q["text"] == SENT for q in g["quotes"])
    assert sorted(g["paperIds"]) == sorted(papers[i]["id"] for i in (0, 1, 2))
    assert any("Limitations and Future work sections" in d["text"] for t, d in events if t == "log")


def test_other_sections_and_short_sentences_are_ignored(db):
    papers = make_papers()
    cache_full_text(db, papers, [0])
    items = detect.full_text_limitations(db, [papers[0]])
    assert [q["text"] for _, q in items] == [SENT]
    q = items[0][1]
    assert q["src"][q["span"][0] : q["span"][1]] == SENT


def test_flag_off_reads_no_full_text(db, monkeypatch):
    monkeypatch.delenv("FULL_TEXT", raising=False)
    get_settings.cache_clear()
    papers = make_papers()
    ctx = make_ctx(db, papers)
    cache_full_text(db, papers, [0, 1, 2])
    asyncio.run(detect.run(ctx))
    assert db.gaps.count_documents({"projectId": "p1", "kind": "persistent"}) == 0
