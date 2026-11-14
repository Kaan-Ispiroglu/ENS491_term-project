"""Build runner: stage order, event sequence, failure handling and resume after a crash."""

from __future__ import annotations

import asyncio
import sys
import types

import pytest

from backend.jobs import runner
from backend.store.mongo import get_db


def _stage(name: str, calls: list[str], fail: str | None = None) -> types.ModuleType:
    module = types.ModuleType(f"backend.pipeline.{name}")

    async def run(ctx):
        calls.append(name)
        await ctx.log(f"{name} working")
        if fail:
            raise RuntimeError(fail)

    module.run = run
    return module


@pytest.fixture
def project(db):
    db.projects.insert_one({"_id": "p1", "topic": "LLM hallucination", "window": [2019, 2024], "dims": [], "status": "scoping"})
    return "p1"


@pytest.fixture
def stages(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(runner, "STAGES", [("stage_one", "map"), ("stage_two", "detect")])
    monkeypatch.setitem(sys.modules, "backend.pipeline.stage_one", _stage("stage_one", calls))
    monkeypatch.setitem(sys.modules, "backend.pipeline.stage_two", _stage("stage_two", calls))
    return calls


def _events(db, build_id: str) -> list[dict]:
    return list(db.build_events.find({"buildId": build_id}).sort("seq", 1))


def test_build_runs_stages_in_order_with_increasing_seq(db, project, stages):
    async def main():
        build_id = runner.start_build(project)
        await runner._tasks[build_id]
        return build_id

    build_id = asyncio.run(main())

    assert stages == ["stage_one", "stage_two"]
    events = _events(db, build_id)
    assert [e["seq"] for e in events] == list(range(1, len(events) + 1))
    assert events[-1]["type"] == "done"
    stage_events = [(e["data"]["stage"], e["data"]["state"]) for e in events if e["type"] == "stage"]
    assert stage_events == [
        ("stage_one", "running"),
        ("stage_one", "done"),
        ("stage_two", "running"),
        ("stage_two", "done"),
    ]
    job = db.jobs.find_one({"_id": build_id})
    assert job["state"] == "done"
    assert db.projects.find_one({"_id": project})["status"] == "ready"


def test_failing_stage_fails_the_job_with_plain_error(db, project, monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(runner, "STAGES", [("stage_one", "map"), ("stage_two", "detect")])
    monkeypatch.setitem(sys.modules, "backend.pipeline.stage_one", _stage("stage_one", calls))
    monkeypatch.setitem(sys.modules, "backend.pipeline.stage_two", _stage("stage_two", calls, fail="boom"))

    async def main():
        build_id = runner.start_build(project)
        await runner._tasks[build_id]
        return build_id

    build_id = asyncio.run(main())

    job = db.jobs.find_one({"_id": build_id})
    assert job["state"] == "failed"
    assert "boom" not in job["error"] and job["error"].startswith("The build stopped")
    failed_stage = next(s for s in job["stages"] if s["name"] == "stage_two")
    assert failed_stage["state"] == "failed"

    events = _events(db, build_id)
    assert events[-1]["type"] == "error"
    message = events[-1]["data"]["message"]
    assert "boom" not in message
    assert message.startswith("The build stopped")
    assert db.projects.find_one({"_id": project})["status"] == "scoping"


def test_resume_runs_only_unfinished_stages(db, project, stages):
    get_db().jobs.insert_one(
        {
            "_id": "b-crashed",
            "projectId": project,
            "state": "running",
            "until": None,
            "stages": [
                {"name": "stage_one", "state": "done"},
                {"name": "stage_two", "state": "running"},
            ],
            "counters": {},
        }
    )

    async def main():
        resumed = runner.resume_unfinished()
        assert resumed == ["b-crashed"]
        await runner._tasks["b-crashed"]

    asyncio.run(main())

    assert stages == ["stage_two"]
    job = db.jobs.find_one({"_id": "b-crashed"})
    assert job["state"] == "done"
    assert [s["state"] for s in job["stages"]] == ["done", "done"]


def test_failed_rebuild_of_a_ready_map_leaves_it_ready(db, project, monkeypatch):
    db.projects.update_one({"_id": project}, {"$set": {"status": "ready"}})
    monkeypatch.setattr(runner, "STAGES", [("stage_one", "map")])
    monkeypatch.setitem(sys.modules, "backend.pipeline.stage_one", _stage("stage_one", [], fail="boom"))

    async def main():
        build_id = runner.start_build(project)
        await runner._tasks[build_id]
        return build_id

    build_id = asyncio.run(main())
    assert db.jobs.find_one({"_id": build_id})["statusBefore"] == "ready"
    assert db.projects.find_one({"_id": project})["status"] == "ready"
