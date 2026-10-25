"""Nightly watch: new papers close or strengthen watched gaps and leave events."""

from __future__ import annotations

import asyncio

from backend.jobs.scheduler import create_scheduler
from backend.pipeline.watch import check_watched
from backend.store.mongo import get_db
from backend.tests.test_tribunal import ABS_CLOSE, ABS_PARTIAL, paper, patch_extract, seed  # noqa: F401


def test_closing_paper_writes_event_and_closes_gap(patch_extract):
    seed([
        paper("W1", "New summarization work", ABS_CLOSE, 2025, date="2025-06-01"),
        paper("W2", "Old summarization work", ABS_CLOSE, 2019, date="2019-06-01"),
    ])
    patch_extract({"W1": {"method": "rag", "task": "summ"}, "W2": {"method": "rag", "task": "summ"}})
    assert asyncio.run(check_watched()) == 1
    db = get_db()
    ev = db.watch_events.find_one({"gapId": "g1"})
    assert ev["kind"] == "closed" and "Okafor (2025)" in ev["text"] and ev["seen"] is False
    gap = db.gaps.find_one({"_id": "g1"})
    assert gap["verdict"] == "closed" and gap["closedBy"]["paper"] == "New summarization work"
    assert gap["watch"]["lastCheckedAt"]
    assert db.projects.find_one({"_id": "p1"})["sinceLastVisit"]


def test_partial_paper_is_new_evidence_once(patch_extract):
    seed([paper("W3", "Nearly there", ABS_PARTIAL, 2025, date="2025-02-01")])
    patch_extract({"W3": {"method": "rag"}})
    assert asyncio.run(check_watched()) == 1
    assert get_db().watch_events.find_one({"gapId": "g1"})["kind"] == "new-evidence"
    assert get_db().gaps.find_one({"_id": "g1"})["verdict"] == "unverified"
    assert asyncio.run(check_watched()) == 0


def test_unwatched_gaps_are_ignored(patch_extract):
    seed([paper("W1", "New summarization work", ABS_CLOSE, 2025, date="2025-06-01")])
    patch_extract({"W1": {"method": "rag", "task": "summ"}})
    get_db().gaps.update_one({"_id": "g1"}, {"$set": {"watched": False}})
    assert asyncio.run(check_watched()) == 0


def test_scheduler_runs_nightly(monkeypatch):
    async def go():
        sched = create_scheduler()
        sched.start()
        try:
            trigger = str(sched.get_job("watch").trigger)
        finally:
            sched.shutdown(wait=False)
        return trigger

    assert "hour='3'" in asyncio.run(go())
    monkeypatch.setenv("WATCH_CRON", "30 5 * * *")
    assert "hour='5'" in asyncio.run(go())
