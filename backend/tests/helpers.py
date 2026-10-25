"""Shared builders for stage tests."""

from __future__ import annotations

from backend.config import get_settings
from backend.llm.router import get_router
from backend.sources.openalex import get_openalex
from backend.pipeline.base import StageContext
from backend.store import mongo

DIMS = [
    {"id": "method", "name": "Method", "values": [{"id": "prompting", "label": "Prompting"}, {"id": "retrieval", "label": "Retrieval"}, {"id": "decoding", "label": "Decoding"}]},
    {"id": "task", "name": "Task", "values": [{"id": "qa", "label": "Question answering"}, {"id": "summarisation", "label": "Summarisation"}, {"id": "dialogue", "label": "Dialogue"}]},
]


def make_ctx(until: str | None = None, window=(2020, 2025), topic="LLM hallucination") -> tuple[StageContext, list]:
    project = {"_id": "p1", "userId": "u", "topic": topic, "goal": "find gaps", "window": list(window), "dims": DIMS, "status": "building"}
    db = mongo.get_db()
    db.projects.replace_one({"_id": "p1"}, project, upsert=True)
    events: list = []

    async def emit(kind, data):
        events.append((kind, data))

    ctx = StageContext(project=project, db=db, llm=get_router(), openalex=get_openalex(), settings=get_settings(), emit=emit, until=until)
    return ctx, events
