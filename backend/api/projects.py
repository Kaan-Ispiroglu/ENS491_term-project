"""Projects: create, scope, build, stream build progress, browse the map's papers."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import secrets
from datetime import date
from typing import Any

from fastapi import APIRouter, Header, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pymongo.database import Database

from backend.api.auth import User
from backend.jobs import runner
from backend.pipeline.base import has_value, paper_values, today
from backend.store.models import CreateProject, Dimension, ScopeUpdate, dump
from backend.store.mongo import get_db
from backend.store.views import map_papers, paper_view, project_summary, project_view

log = logging.getLogger(__name__)
router = APIRouter()

NOT_FOUND = "This map does not exist."
HEARTBEAT_SECONDS = 15
ALPHABET = "0123456789abcdefghijklmnopqrstuvwxyz"


def owned_project(db: Database, project_id: str, user: str) -> dict[str, Any]:
    doc = db.projects.find_one({"_id": project_id, "userId": user})
    if doc is None:
        raise HTTPException(404, NOT_FOUND)
    return doc


def _new_project_id(topic: str) -> str:
    base = re.sub(r"[^a-z0-9]+", "-", topic.lower()).strip("-")[:24].rstrip("-") or "map"
    return base + "-" + "".join(secrets.choice(ALPHABET) for _ in range(4))


def new_project_doc(
    user: str, topic: str, goal: str, window: tuple[int, int], dims: list[dict[str, Any]]
) -> dict[str, Any]:
    return {
        "_id": _new_project_id(topic),
        "userId": user,
        "topic": topic,
        "goal": goal,
        "window": [window[0], window[1]],
        "status": "scoping",
        "dims": dims,
        "implausible": [],
        "createdOn": today(),
        "coverage": 0,
        "extraction": None,
        "seed": secrets.randbelow(2**31),
        "demo": False,
        "sinceLastVisit": [],
    }


def _check_dims(dims: list[Dimension]) -> None:
    if len({d.id for d in dims}) != len(dims):
        raise HTTPException(400, "Each dimension needs its own name. Two of them share an id.")
    for d in dims:
        if len(d.values) < 2:
            raise HTTPException(400, f"The dimension “{d.name}” needs at least two values.")
        if len({v.id for v in d.values}) != len(d.values):
            raise HTTPException(400, f"The dimension “{d.name}” has two values with the same id.")


def _buildable(dims: list[dict[str, Any]]) -> bool:
    return sum(1 for d in dims if len(d.get("values") or []) >= 2) >= 2


async def _propose(topic: str, goal: str, window: tuple[int, int]) -> list[dict[str, Any]]:
    """Dimensions proposed by the scope step; an empty list if the step fails."""
    try:
        from backend.llm.router import get_router
        from backend.pipeline.scope import propose_dimensions

        raw = await propose_dimensions(get_router(), topic, goal, window)
        return [dump(Dimension.model_validate(d)) for d in raw]
    except Exception:
        log.exception("dimension proposal failed for %r", topic)
        return []


@router.get("/api/projects")
def list_projects(user: str = User) -> list[dict[str, Any]]:
    db = get_db()
    docs = db.projects.find({"userId": user}).sort("createdOn", -1)
    return [project_summary(db, d) for d in docs]


@router.post("/api/projects")
async def create_project(body: CreateProject, user: str = User) -> dict[str, Any]:
    y0, y1 = body.window
    if not (1950 <= y0 <= y1 <= date.today().year + 1):
        raise HTTPException(
            400, f"The years must run from 1950 or later, end no later than {date.today().year + 1}, and start first."
        )
    db = get_db()
    dims = await _propose(body.topic, body.goal, (y0, y1))
    doc = new_project_doc(user, body.topic, body.goal, (y0, y1), dims)
    db.projects.insert_one(doc)
    return project_view(db, doc)


@router.get("/api/projects/{project_id}")
def get_project(project_id: str, user: str = User) -> dict[str, Any]:
    db = get_db()
    return project_view(db, owned_project(db, project_id, user))


@router.delete("/api/projects/{project_id}")
async def delete_project(project_id: str, user: str = User) -> dict[str, bool]:
    # async on purpose: cancelling the build task must happen on the event loop, not in a worker thread
    db = get_db()
    owned_project(db, project_id, user)
    runner.cancel_project(project_id)
    for name in ("papers", "candidates", "gaps", "jobs", "build_events", "watch_events", "challenges"):
        db[name].delete_many({"projectId": project_id})
    db.projects.delete_one({"_id": project_id})
    return {"ok": True}


@router.post("/api/projects/{project_id}/scope")
async def repropose_scope(project_id: str, user: str = User) -> dict[str, Any]:
    db = get_db()
    doc = owned_project(db, project_id, user)
    if doc["status"] != "scoping":
        raise HTTPException(409, "The dimensions can only be proposed again before the map is built.")
    try:
        from backend.llm.router import get_router
        from backend.pipeline.scope import propose_dimensions

        raw = await propose_dimensions(get_router(), doc["topic"], doc["goal"], tuple(doc["window"]))
        dims = [dump(Dimension.model_validate(d)) for d in raw]
    except Exception:
        log.exception("dimension proposal failed for project %s", project_id)
        raise HTTPException(503, "The dimensions could not be proposed just now. Try again, or add your own.")
    db.projects.update_one({"_id": project_id}, {"$set": {"dims": dims}})
    doc["dims"] = dims
    return project_view(db, doc)


@router.put("/api/projects/{project_id}/scope")
def save_scope(project_id: str, body: ScopeUpdate, user: str = User) -> dict[str, Any]:
    db = get_db()
    doc = owned_project(db, project_id, user)
    if doc["status"] == "building":
        raise HTTPException(409, "The map is being built. The dimensions can be changed once the build finishes.")
    _check_dims(body.dims)
    dims = [dump(d) for d in body.dims]
    db.projects.update_one({"_id": project_id}, {"$set": {"dims": dims}})
    doc["dims"] = dims
    return project_view(db, doc)


@router.post("/api/projects/{project_id}/build")
async def start_build(project_id: str, user: str = User) -> dict[str, str]:
    db = get_db()
    doc = owned_project(db, project_id, user)
    if not _buildable(doc.get("dims") or []):
        raise HTTPException(409, "Add at least two dimensions with two values each before building the map.")
    return {"buildId": runner.start_build(project_id)}


@router.get("/api/projects/{project_id}/build")
def build_status(project_id: str, user: str = User) -> dict[str, Any]:
    db = get_db()
    doc = owned_project(db, project_id, user)
    job = db.jobs.find_one({"_id": doc.get("lastBuildId")}) if doc.get("lastBuildId") else None
    if job is None:
        raise HTTPException(404, "This map has not been built yet.")
    out: dict[str, Any] = {
        "buildId": job["_id"],
        "state": job["state"],
        "stages": [{"name": s["name"], "state": s["state"]} for s in job["stages"]],
        "counters": job.get("counters") or {},
    }
    if job.get("error"):
        out["error"] = job["error"]
    return out


def _frame(event: dict[str, Any]) -> str:
    data = json.dumps(event["data"], default=str)
    return f"id: {event['seq']}\nevent: {event['type']}\ndata: {data}\n\n"


@router.get("/api/projects/{project_id}/build/events")
async def build_events(
    project_id: str,
    request: Request,
    after: int | None = Query(None),
    last_event_id: str | None = Header(None, alias="Last-Event-ID"),
    user: str = User,
) -> StreamingResponse:
    db = get_db()
    doc = owned_project(db, project_id, user)
    build_id = doc.get("lastBuildId")
    if not build_id or db.jobs.find_one({"_id": build_id}) is None:
        raise HTTPException(404, "This map has not been built yet.")
    try:
        cursor = after if after is not None else int(last_event_id or 0)
    except ValueError:
        cursor = 0

    async def stream():
        wake = runner.wakeup(build_id)
        seq = cursor
        while True:
            if await request.is_disconnected():
                return
            # Clear before reading: an event written after this point sets the flag again.
            wake.clear()
            job = db.jobs.find_one({"_id": build_id})
            terminal = job is None or job["state"] in ("done", "failed")
            fresh = list(db.build_events.find({"buildId": build_id, "seq": {"$gt": seq}}).sort("seq", 1))
            for event in fresh:
                seq = event["seq"]
                yield _frame(event)
                if event["type"] in ("done", "error"):
                    return
            if terminal:
                return
            if not fresh:
                try:
                    await asyncio.wait_for(wake.wait(), HEARTBEAT_SECONDS)
                except asyncio.TimeoutError:
                    yield ": ping\n\n"

    headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    return StreamingResponse(stream(), media_type="text/event-stream", headers=headers)


@router.get("/api/projects/{project_id}/papers", response_model=None)
def project_papers(
    project_id: str,
    x: str = Query(...),
    y: str = Query(...),
    cell: str | None = Query(None),
    user: str = User,
) -> dict[str, Any] | list[dict[str, Any]]:
    db = get_db()
    owned_project(db, project_id, user)
    papers = map_papers(db, project_id)
    if cell is None:
        counts: dict[str, int] = {}
        for p in papers:
            for vx in paper_values(p, x):
                for vy in paper_values(p, y):
                    key = f"{vx}|{vy}"
                    counts[key] = counts.get(key, 0) + 1
        return {"x": x, "y": y, "counts": counts}
    parts = cell.split("|")
    if len(parts) != 2:
        raise HTTPException(400, "A cell is written as the x value and the y value, joined by a bar.")
    cx, cy = parts
    in_cell = [p for p in papers if has_value(p, x, cx) and has_value(p, y, cy)]
    in_cell.sort(key=lambda p: -int(p.get("citations") or 0))
    return [paper_view(p) for p in in_cell]


@router.post("/api/projects/{project_id}/visit")
def visit_project(project_id: str, user: str = User) -> dict[str, bool]:
    db = get_db()
    owned_project(db, project_id, user)
    db.projects.update_one({"_id": project_id}, {"$set": {"sinceLastVisit": []}})
    return {"ok": True}
