"""Gaps: the ranked list, one gap's report, watch/dismiss, and user challenges (DOI checks)."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from pymongo.database import Database

from backend.api.auth import User
from backend.pipeline.base import has_value
from backend.store.models import ChallengeBody, DismissBody, WatchEvent, dump
from backend.store.mongo import get_db
from backend.store.views import gap_view, map_papers, paper_view, project_gaps

log = logging.getLogger(__name__)
router = APIRouter()

NOT_FOUND = "This map does not exist."
CHECK_FAILED = "We could not read that paper. Check the DOI and try again."
NEIGHBOUR_LIMIT = 20
_checks: set[asyncio.Task] = set()


class WatchBody(BaseModel):
    watched: bool


def owned_gap(db: Database, gap_id: str, user: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """The gap and its project, when the signed-in user owns the project."""
    gap = db.gaps.find_one({"_id": gap_id})
    project = db.projects.find_one({"_id": gap["projectId"], "userId": user}) if gap else None
    if gap is None or project is None:
        raise HTTPException(404, NOT_FOUND)
    return gap, project


def _owned_project_ids(db: Database, user: str) -> list[str]:
    return [p["_id"] for p in db.projects.find({"userId": user}, {"_id": 1})]


def _candidate(c: Any) -> dict[str, Any]:
    if not isinstance(c, dict):
        return {"paper": str(c), "year": 0, "authors": "Unknown", "match": ""}
    return {
        "paper": c.get("paper") or c.get("title") or c.get("id") or "",
        "year": int(c.get("year") or 0),
        "authors": c.get("authors") or "Unknown",
        "match": c.get("match") or c.get("why") or "",
    }


def _neighbour_papers(db: Database, gap: dict[str, Any]) -> list[dict[str, Any]]:
    """Mapped papers that share a dimension value with the gap's cell, most cited first."""
    cell = gap.get("cell") or {}
    if not cell:
        return []
    near = [
        p
        for p in map_papers(db, gap["projectId"])
        if any(has_value(p, d, v) for d, v in cell.items())
    ]
    near.sort(key=lambda p: -int(p.get("citations") or 0))
    return [paper_view(p) for p in near[:NEIGHBOUR_LIMIT]]


@router.get("/api/projects/{project_id}/gaps")
def list_gaps(project_id: str, user: str = User) -> list[dict[str, Any]]:
    db = get_db()
    if db.projects.find_one({"_id": project_id, "userId": user}) is None:
        raise HTTPException(404, NOT_FOUND)
    return [gap_view(g) for g in project_gaps(db, project_id)]


@router.get("/api/gaps/{gap_id}")
def get_gap(gap_id: str, user: str = User) -> dict[str, Any]:
    db = get_db()
    gap, _ = owned_gap(db, gap_id, user)
    candidates = (gap.get("tribunal") or {}).get("candidates") or []
    return {
        "gap": gap_view(gap),
        "projectId": gap["projectId"],
        "papers": _neighbour_papers(db, gap),
        "candidates": [_candidate(c) for c in candidates],
    }


@router.post("/api/gaps/{gap_id}/watch")
def watch_gap(gap_id: str, body: WatchBody, user: str = User) -> dict[str, bool]:
    db = get_db()
    owned_gap(db, gap_id, user)
    db.gaps.update_one({"_id": gap_id}, {"$set": {"watched": body.watched}})
    return {"watched": body.watched}


@router.post("/api/gaps/{gap_id}/dismiss")
def dismiss_gap(gap_id: str, body: DismissBody, user: str = User) -> dict[str, str]:
    db = get_db()
    owned_gap(db, gap_id, user)
    db.gaps.update_one({"_id": gap_id}, {"$set": {"dismissed": body.reason}})
    return {"dismissed": body.reason}


@router.post("/api/gaps/{gap_id}/restore")
def restore_gap(gap_id: str, user: str = User) -> dict[str, bool]:
    db = get_db()
    gap, project = owned_gap(db, gap_id, user)
    db.gaps.update_one({"_id": gap_id}, {"$set": {"dismissed": None}, "$unset": {"setAside": ""}})
    if gap.get("setAside"):
        # a restored gap is never set aside again by a later detect run
        db.projects.update_one({"_id": project["_id"]}, {"$addToSet": {"restored": gap_id}})
    return {"ok": True}


async def _run_check(gap: dict[str, Any], project: dict[str, Any], doi: str) -> None:
    db = get_db()
    try:
        from backend.pipeline.tribunal import check_challenge

        result = await check_challenge(project, gap, doi)
        update = {"state": "done", "outcome": result.get("text") or CHECK_FAILED}
    except Exception:
        log.exception("challenge check failed for gap %s", gap["_id"])
        update = {"state": "done", "outcome": CHECK_FAILED}
    db.challenges.update_one({"_id": gap["_id"]}, {"$set": update})


@router.post("/api/gaps/{gap_id}/challenge")
async def challenge_gap(gap_id: str, body: ChallengeBody, user: str = User) -> dict[str, str]:
    db = get_db()
    gap, project = owned_gap(db, gap_id, user)
    doc = {"projectId": gap["projectId"], "userId": user, "doi": body.doi, "state": "checking"}
    db.challenges.replace_one({"_id": gap_id}, {"_id": gap_id, **doc}, upsert=True)
    task = asyncio.create_task(_run_check(gap, project, body.doi))
    _checks.add(task)
    task.add_done_callback(_checks.discard)
    return {"state": "checking"}


@router.get("/api/gaps/{gap_id}/challenge")
def get_challenge(gap_id: str, user: str = User) -> dict[str, Any]:
    db = get_db()
    owned_gap(db, gap_id, user)
    doc = db.challenges.find_one({"_id": gap_id, "userId": user})
    if doc is None:
        raise HTTPException(404, "No check has been started for this gap.")
    return _challenge_view(doc)


def _challenge_view(doc: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"doi": doc["doi"], "state": doc["state"]}
    if doc.get("outcome"):
        out["outcome"] = doc["outcome"]
    return out


@router.get("/api/flags")
def flags(user: str = User) -> dict[str, Any]:
    db = get_db()
    gaps = db.gaps.find({"projectId": {"$in": _owned_project_ids(db, user)}})
    watched: dict[str, bool] = {}
    dismissed: dict[str, str] = {}
    for g in gaps:
        if g.get("watched"):
            watched[g["_id"]] = True
        if g.get("dismissed") is not None:
            dismissed[g["_id"]] = g["dismissed"]
    challenges = {d["_id"]: _challenge_view(d) for d in db.challenges.find({"userId": user})}
    return {"watched": watched, "dismissed": dismissed, "challenges": challenges}


@router.get("/api/watchlist")
def watchlist(user: str = User) -> dict[str, Any]:
    db = get_db()
    topics = {p["_id"]: p for p in db.projects.find({"userId": user})}
    gaps = [
        {"gap": gap_view(g), "projectId": g["projectId"], "topic": topics[g["projectId"]]["topic"]}
        for g in db.gaps.find({"projectId": {"$in": list(topics)}, "watched": True})
        if g["projectId"] in topics
    ]
    events = [
        dump(WatchEvent(gap_id=e["gapId"], date=e["date"], kind=e["kind"], text=e["text"]))
        for e in db.watch_events.find({"projectId": {"$in": list(topics)}}).sort("date", -1).limit(50)
    ]
    return {"gaps": gaps, "events": events}
