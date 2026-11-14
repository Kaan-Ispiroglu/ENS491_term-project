"""Build runner: runs the pipeline stages in order as an in-process asyncio task.

Job state lives in the `jobs` collection and every progress event in
`build_events` (with a per-build sequence number), so the SSE endpoint can
replay a build from any point and a build interrupted by a crash or restart
resumes from its first unfinished stage (`resume_unfinished` at startup).
"""

from __future__ import annotations

import asyncio
import importlib
import logging
import uuid
from typing import Any

from backend.config import get_settings
from backend.llm.router import get_router
from backend.pipeline.base import StageContext, now, today
from backend.sources.openalex import get_openalex
from backend.store.mongo import get_db, save_snapshot

log = logging.getLogger(__name__)

# (stage module in backend.pipeline, the build screen's stage it belongs to)
STAGES: list[tuple[str, str]] = [
    ("harvest", "harvest"),
    ("screen", "map"),
    ("extract", "map"),
    ("coverage", "map"),
    ("detect", "detect"),
    ("tribunal", "tribunal"),
    ("confidence", "tribunal"),
    ("report", "argue"),
]

_tasks: dict[str, asyncio.Task] = {}
_wakeups: dict[str, asyncio.Event] = {}


def wakeup(build_id: str) -> asyncio.Event:
    return _wakeups.setdefault(build_id, asyncio.Event())


async def emit(build_id: str, project_id: str, type_: str, data: dict[str, Any]) -> None:
    db = get_db()
    last = db.build_events.find_one({"buildId": build_id}, sort=[("seq", -1)])
    if last:
        seq = last["seq"] + 1
    else:
        # Events are not in the in-memory store's snapshot, so after a restart numbering continues
        # from the job document; otherwise a reconnecting browser would skip the resumed build's events.
        seq = int((db.jobs.find_one({"_id": build_id}) or {}).get("lastSeq") or 0) + 1
    db.jobs.update_one({"_id": build_id}, {"$set": {"lastSeq": seq}})
    db.build_events.insert_one(
        {"buildId": build_id, "projectId": project_id, "seq": seq, "at": now(), "type": type_, "data": data}
    )
    ev = _wakeups.get(build_id)
    if ev:
        ev.set()


def start_build(project_id: str, *, until: str | None = None, stages: list[str] | None = None) -> str:
    """Create a job and start running it. Returns the build id."""
    db = get_db()
    project = db.projects.find_one({"_id": project_id})
    if project is None:
        raise KeyError(project_id)
    running = db.jobs.find_one({"projectId": project_id, "state": {"$in": ["queued", "running"]}})
    if running and running["_id"] in _tasks and not _tasks[running["_id"]].done():
        return running["_id"]
    # Unfinished jobs without a live task are stale; retire them so a restart does not resume two builds.
    db.jobs.update_many(
        {"projectId": project_id, "state": {"$in": ["queued", "running"]}},
        {"$set": {"state": "failed", "error": "replaced by a new build", "finishedAt": now()}},
    )
    build_id = uuid.uuid4().hex[:12]
    names = stages or [s for s, _ in STAGES]
    db.jobs.insert_one(
        {
            "_id": build_id,
            "projectId": project_id,
            "state": "queued",
            "until": until,
            "statusBefore": project.get("status"),
            "stages": [{"name": n, "state": "pending"} for n in names],
            "counters": {},
            "startedAt": now(),
        }
    )
    db.projects.update_one({"_id": project_id}, {"$set": {"status": "building", "lastBuildId": build_id}})
    _spawn(build_id)
    return build_id


def _spawn(build_id: str) -> None:
    task = asyncio.get_event_loop().create_task(run_job(build_id))
    _tasks[build_id] = task


async def run_job(build_id: str) -> None:
    db = get_db()
    job = db.jobs.find_one({"_id": build_id})
    project_id = job["projectId"]
    db.jobs.update_one({"_id": build_id}, {"$set": {"state": "running"}})

    async def _emit(type_: str, data: dict[str, Any]) -> None:
        await emit(build_id, project_id, type_, data)
        if type_ == "counters":
            db.jobs.update_one({"_id": build_id}, {"$set": {"counters": data}})

    ctx = StageContext(
        project=db.projects.find_one({"_id": project_id}),
        db=db,
        llm=get_router(),
        openalex=get_openalex(),
        settings=get_settings(),
        emit=_emit,
        build_id=build_id,
        until=job.get("until"),
        counters=dict(job.get("counters") or {}),
    )
    # Stages that only run in partial builds (map refinement) still need a build-screen step.
    ui_stage = dict(STAGES) | {"split": "map"}
    try:
        for i, stage in enumerate(job["stages"]):
            if stage["state"] == "done":
                continue
            name = stage["name"]
            db.jobs.update_one(
                {"_id": build_id}, {"$set": {f"stages.{i}.state": "running", f"stages.{i}.startedAt": now()}}
            )
            await _emit("stage", {"stage": name, "uiStage": ui_stage.get(name, name), "state": "running"})
            module = importlib.import_module(f"backend.pipeline.{name}")
            await module.run(ctx)
            db.jobs.update_one(
                {"_id": build_id}, {"$set": {f"stages.{i}.state": "done", f"stages.{i}.finishedAt": now()}}
            )
            await _emit("stage", {"stage": name, "uiStage": ui_stage.get(name, name), "state": "done"})
            save_snapshot()
        db.projects.update_one({"_id": project_id}, {"$set": {"status": "ready", "builtOn": today()}})
        await ctx.snapshot()
        # The event goes in before the job reads as finished, so the event stream always sees it.
        await _emit("done", {"projectId": project_id})
        db.jobs.update_one({"_id": build_id}, {"$set": {"state": "done", "finishedAt": now()}})
    except asyncio.CancelledError:
        # Server shutting down: leave the job "running" so it resumes on restart.
        raise
    except Exception as e:  # a failed stage ends the build; the user can start it again
        log.exception("build %s failed", build_id)
        current = db.jobs.find_one({"_id": build_id})
        idx = next((i for i, s in enumerate(current["stages"]) if s["state"] == "running"), None)
        message = _plain_error(e)  # raw exception text can hold provider responses; keep it in the log only
        update: dict[str, Any] = {"error": message}
        if idx is not None:
            update[f"stages.{idx}.state"] = "failed"
            update[f"stages.{idx}.error"] = message
        db.jobs.update_one({"_id": build_id}, {"$set": update})
        # A failed rebuild leaves a ready map ready; anything else goes back to scoping.
        before = current.get("statusBefore")
        db.projects.update_one({"_id": project_id}, {"$set": {"status": before if before in ("ready", "scoping") else "scoping"}})
        await _emit("error", {"message": message})
        db.jobs.update_one({"_id": build_id}, {"$set": {"state": "failed", "finishedAt": now()}})
    finally:
        save_snapshot()
        _tasks.pop(build_id, None)


def _plain_error(e: Exception) -> str:
    text = str(e)
    if "no LLM provider" in text:
        return "The build stopped: no language model is configured on the server."
    if "all providers failed" in text:
        return "The build stopped: the language model services are not answering. Try again in a few minutes."
    if "OpenAlex" in text:
        return "The build stopped: the paper search service is not answering. Try again in a few minutes."
    return "The build stopped because of an unexpected error. Try again; finished steps are kept."


def resume_unfinished() -> list[str]:
    """Restart builds that were running when the server stopped. Call once at startup."""
    db = get_db()
    resumed = []
    for job in db.jobs.find({"state": {"$in": ["queued", "running"]}}):
        if job["_id"] in _tasks:
            continue
        for i, s in enumerate(job["stages"]):
            if s["state"] == "running":
                db.jobs.update_one({"_id": job["_id"]}, {"$set": {f"stages.{i}.state": "pending"}})
        log.info("resuming build %s for project %s", job["_id"], job["projectId"])
        _spawn(job["_id"])
        resumed.append(job["_id"])
    return resumed


async def cancel_all() -> None:
    for task in list(_tasks.values()):
        task.cancel()
    for task in list(_tasks.values()):
        try:
            await task
        except (asyncio.CancelledError, Exception):
            pass


def is_running(build_id: str) -> bool:
    t = _tasks.get(build_id)
    return t is not None and not t.done()


def cancel_project(project_id: str) -> None:
    """Stop a project's running build (the project is being deleted)."""
    for job in get_db().jobs.find({"projectId": project_id, "state": {"$in": ["queued", "running"]}}):
        task = _tasks.pop(job["_id"], None)
        if task:
            task.cancel()
        get_db().jobs.update_one({"_id": job["_id"]}, {"$set": {"state": "failed", "error": "cancelled"}})
