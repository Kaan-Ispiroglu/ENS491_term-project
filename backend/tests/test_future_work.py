"""Future-work suggestions grouped apart from limitations (FUTURE_WORK_GAPS=1)."""

from __future__ import annotations

import asyncio

import pytest

from backend.config import get_settings
from backend.pipeline import detect, textcheck
from backend.tests.test_detect import make_ctx, make_papers

LIM = "The method was tested only on laboratory cells."
FUT = "Future work should extend the method to vehicle data."


def with_statements(papers, idx, text):
    for i in idx:
        p = papers[i]
        p["abstract"] += " " + text
        start = len(p["title"]) + 1 + p["abstract"].index(text)
        p["limitations"] = (p.get("limitations") or []) + [{"text": text, "span": [start, start + len(text)]}]
    return papers


@pytest.fixture
def future_on(monkeypatch):
    monkeypatch.setenv("FUTURE_WORK_GAPS", "1")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_cue_detection():
    assert detect.is_future_work(FUT) and detect.is_future_work("We plan to release the code.")
    assert not detect.is_future_work(LIM)
    assert detect.is_future_work("Any sentence.", section="Future work")


def test_future_work_becomes_its_own_gap(db, future_on):
    papers = with_statements(with_statements(make_papers(), [0, 1, 2], LIM), [3, 4, 5], FUT)
    asyncio.run(detect.run(make_ctx(db, papers)))
    gaps = list(db.gaps.find({"projectId": "p1", "kind": "persistent"}))
    fut = [g for g in gaps if g.get("subtype") == "future-work"]
    lim = [g for g in gaps if not g.get("subtype")]
    assert fut and lim
    assert all(q["text"] == FUT for q in fut[0]["quotes"]) and all(q["text"] == LIM for q in lim[0]["quotes"])
    assert "keep suggesting the same next step" in fut[0]["claim"]
    assert fut[0]["id"] != lim[0]["id"]


def test_flag_off_groups_everything_together(db, monkeypatch):
    monkeypatch.delenv("FUTURE_WORK_GAPS", raising=False)
    get_settings.cache_clear()
    papers = with_statements(with_statements(make_papers(), [0, 1, 2], LIM), [3, 4, 5], FUT)
    asyncio.run(detect.run(make_ctx(db, papers)))
    assert not any(g.get("subtype") for g in db.gaps.find({"projectId": "p1"}))


def test_prior_work_question_for_future_work():
    g = {"kind": "persistent", "subtype": "future-work", "title": "x"}
    assert textcheck.issue_key(g) == "future-work"
    assert "carries out this suggested next step" in textcheck.ISSUE["future-work"][1]
    assert textcheck.issue_key({"kind": "persistent"}) == "persistent"
