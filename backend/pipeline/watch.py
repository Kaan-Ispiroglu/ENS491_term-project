"""Nightly check of watched gaps: has anything been published since the last look that fills one?"""

from __future__ import annotations

import logging
from datetime import date
from typing import Any

from pymongo.database import Database

from backend.llm.router import get_router
from backend.pipeline import extract as extract_mod
from backend.pipeline import recheck
from backend.pipeline.base import today
from backend.pipeline.tribunal import (
    apply_verdict,
    cell_labels,
    explain,
    facts_for,
    fallback_queries,
    prior_work,
    store_candidates,
)
from backend.sources.openalex import get_openalex
from backend.store.mongo import get_db

log = logging.getLogger(__name__)


def _day(value: Any) -> str:
    return str(value or "")[:10]


async def _new_papers(gap: dict[str, Any], project: dict[str, Any], since: str) -> list[dict[str, Any]]:
    oa = get_openalex()
    labels = cell_labels(project["dims"], gap["cell"])
    queries = (gap.get("tribunal") or {}).get("queries") or fallback_queries(labels, project["topic"])
    years = (int(since[:4] or 0) or date.today().year, date.today().year)
    found: dict[str, dict[str, Any]] = {}
    failed = 0
    for q in queries:
        try:
            # fresh: the same search is repeated every night and must not be answered from the cache
            hits = await oa.search(q, years=years, per_page=25, sort="publication_date:desc", fresh=True)
        except Exception:
            failed += 1
            continue
        for p in hits:
            if (p.get("publicationDate") or "") > since and (p.get("abstract") or "").strip():
                found.setdefault(p["id"], p)
    if queries and failed == len(queries):
        raise RuntimeError("every search failed; the gap is checked again next time")
    seen = set((gap.get("watch") or {}).get("seen") or [])
    return [p for p in found.values() if p["id"] not in seen]


async def check_gap(db: Database, project: dict[str, Any], gap: dict[str, Any]) -> list[dict[str, Any]]:
    """Events for one watched gap; updates the gap when a new paper fills it."""
    since = _day((gap.get("watch") or {}).get("lastCheckedAt")) or _day(project.get("builtOn")) or today()
    papers = await _new_papers(gap, project, since)
    events: list[dict[str, Any]] = []
    seen = list((gap.get("watch") or {}).get("seen") or [])
    if papers:
        llm = get_router()
        dims, cell = project["dims"], gap["cell"]
        labels = cell_labels(dims, cell)
        extractions = await extract_mod.extract_papers(llm, dims, papers, project["topic"])
        kinds = await recheck.read_and_match(llm, dims, cell, papers, extractions, project["topic"], confirm=True)
        rows = list(zip(papers, extractions, kinds))
        store_candidates(db, project["_id"], gap["_id"], [r for r in rows if r[2] != "none"])
        seen += [p["id"] for p in papers]
        closers = [r for r in rows if r[2] == "closes"]
        partials = [r for r in rows if r[2] == "partial"]
        if closers and gap.get("verdict") != "closed":
            paper, e, _ = max(closers, key=lambda r: r[0].get("citations") or 0)
            why = await explain(llm, "closes", paper, facts_for(paper, e, cell, dims), labels)
            db.gaps.update_one({"_id": gap["_id"]}, apply_verdict(gap, "closed", prior_work(paper, why), None, len(closers)))
            events.append(
                {"kind": "closed", "text": f"{paper['authors']} ({paper['year']}) now cover “{labels[0]} × {labels[1]}”. {why}"}
            )
        elif partials and gap.get("verdict") != "closed":
            paper, e, _ = max(partials, key=lambda r: r[0].get("citations") or 0)
            why = await explain(llm, "partial", paper, facts_for(paper, e, cell, dims), labels)
            events.append(
                {"kind": "new-evidence", "text": f"A new paper by {paper['authors']} ({paper['year']}) comes close to “{labels[0]} × {labels[1]}”. {why}"}
            )
    db.gaps.update_one({"_id": gap["_id"]}, {"$set": {"watch": {"lastCheckedAt": today(), "seen": seen[-200:]}}})
    for ev in events:
        db.watch_events.insert_one(
            {"projectId": project["_id"], "gapId": gap["_id"], "date": today(), "seen": False, **ev}
        )
    return events


async def check_watched(db: Database | None = None) -> int:
    """Check every watched gap of every ready project. Returns the number of events written."""
    db = db if db is not None else get_db()
    total = 0
    for project in list(db.projects.find({"status": "ready"})):
        lines: list[str] = []
        for gap in db.gaps.find({"projectId": project["_id"], "watched": True}):
            if len(gap.get("cell") or {}) != 2 or gap.get("verdict") == "closed":
                continue
            try:
                events = await check_gap(db, project, gap)
            except Exception:
                log.exception("watch check failed for gap %s", gap["_id"])
                continue
            total += len(events)
            lines += [e["text"] for e in events]
        if lines:
            db.projects.update_one({"_id": project["_id"]}, {"$set": {"sinceLastVisit": (project.get("sinceLastVisit") or []) + lines}})
    return total
