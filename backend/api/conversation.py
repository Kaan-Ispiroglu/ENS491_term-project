"""Scoping conversation: clickable questions before a map is built (docs/API.md)."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from fastapi import APIRouter, HTTPException

from backend.api.auth import User
from backend.api.projects import new_project_doc, owned_project
from backend.llm.router import get_router
from backend.pipeline import conversation as convo
from backend.sources.openalex import get_openalex
from backend.store.models import AnswerBody, Conversation, StartConversation, dump
from backend.store.mongo import get_db
from backend.store.views import project_view

log = logging.getLogger(__name__)
router = APIRouter()

# One lock per project: a second answer waits for the first, so neither is lost (single process).
_locks: dict[str, asyncio.Lock] = {}

NO_CONVERSATION = "This map has no scoping conversation."


def _state(doc: dict[str, Any]) -> dict[str, Any]:
    state = doc.get("conversation")
    if not state:
        raise HTTPException(404, NO_CONVERSATION)
    return state


def _view(project_id: str, state: dict[str, Any]) -> dict[str, Any]:
    out = dump(
        Conversation(
            project_id=project_id,
            questions=state["questions"],
            answers=state["answers"],
            next=convo.next_id(state),
            summary=state.get("summary"),
            sample=convo.sample_info(state["sample"]),
        )
    )
    out["next"] = convo.next_id(state)  # dump leaves out None, but the contract has `next: null`
    return out


@router.post("/api/conversations")
async def start_conversation(body: StartConversation, user: str = User) -> dict[str, Any]:
    topic = " ".join(body.topic.split())
    try:
        sample = await convo.take_sample(get_openalex(), topic)
    except Exception:
        log.exception("sample search failed for %r", topic)
        raise HTTPException(503, "The first search of the literature failed just now. Try again in a moment.")
    if not sample:
        raise HTTPException(400, "No papers with abstracts were found for this topic. Try other words.")
    state: dict[str, Any] = {"topic": topic, "sample": sample, "questions": [], "answers": {}, "skipped": [], "summary": None, "cache": {}}
    await convo.advance(get_router(), get_openalex(), state)
    year = convo.this_year()
    doc = new_project_doc(user, topic, "thesis", (year - 7, year), [])
    doc["conversation"] = state
    get_db().projects.insert_one(doc)
    return _view(doc["_id"], state)


@router.get("/api/projects/{project_id}/conversation")
def get_conversation(project_id: str, user: str = User) -> dict[str, Any]:
    doc = owned_project(get_db(), project_id, user)
    return _view(project_id, _state(doc))


@router.post("/api/projects/{project_id}/conversation/answer")
async def answer(project_id: str, body: AnswerBody, user: str = User) -> dict[str, Any]:
    db = get_db()
    owned_project(db, project_id, user)  # ownership first, so a stranger cannot make a lock
    async with _locks.setdefault(project_id, asyncio.Lock()):
        doc = owned_project(db, project_id, user)  # read inside the lock: it holds the earlier answer
        state = _state(doc)
        if doc["status"] == "building":
            raise HTTPException(409, "The map is being built. The scope can be changed once the build finishes.")
        try:
            convo.record_answer(state, body.question_id, body.answer)
        except convo.AnswerError as e:
            raise HTTPException(400, str(e))
        await convo.advance(get_router(), get_openalex(), state)
        db.projects.update_one({"_id": project_id}, {"$set": {"conversation": state}})
        return _view(project_id, state)


@router.post("/api/projects/{project_id}/conversation/finish")
def finish(project_id: str, user: str = User) -> dict[str, Any]:
    db = get_db()
    doc = owned_project(db, project_id, user)
    summary = _state(doc).get("summary")
    if not summary:
        raise HTTPException(409, "Answer the remaining questions first.")
    if doc["status"] == "building":
        raise HTTPException(409, "The map is being built. The scope can be changed once the build finishes.")
    update = {
        "topic": summary["topic"],
        "goal": summary["goal"],
        "window": list(summary["window"]),
        "dims": summary["dims"],
        "exclude": summary["exclude"],
    }
    db.projects.update_one({"_id": project_id}, {"$set": update})
    return project_view(db, {**doc, **update})
