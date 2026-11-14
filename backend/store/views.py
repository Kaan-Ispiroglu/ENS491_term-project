"""Stored documents -> API JSON (the shapes in web/src/data/types.ts)."""

from __future__ import annotations

from typing import Any

from pymongo.database import Database

from backend.store.models import Gap, Paper, Project, ProjectSummary, WatchEvent, dump

_GAP_FIELDS = set(Gap.model_fields) | {f.alias for f in Gap.model_fields.values() if f.alias}


def paper_view(doc: dict[str, Any]) -> dict[str, Any]:
    return dump(
        Paper(
            id=doc["id"],
            title=doc.get("title") or "",
            authors=doc.get("authors") or "Unknown",
            year=int(doc.get("year") or 0),
            venue=doc.get("venue") or "",
            citations=int(doc.get("citations") or 0),
            open_access=bool(doc.get("openAccess")),
            facets=doc.get("facets") or {},
            also_facets=doc.get("alsoFacets") or None,
            title_only=True if doc.get("titleOnly") else None,
        )
    )


def gap_view(doc: dict[str, Any]) -> dict[str, Any]:
    data = {k: v for k, v in doc.items() if k in _GAP_FIELDS}
    data["id"] = doc["_id"] if "id" not in doc else doc["id"]
    return dump(Gap.model_validate(data))


def map_papers(db: Database, project_id: str) -> list[dict[str, Any]]:
    """Papers shown on the map: relevant, with at least two facet values."""
    docs = db.papers.find({"projectId": project_id, "relevant": True})
    return [d for d in docs if len(d.get("facets") or {}) >= 2]


def project_gaps(db: Database, project_id: str) -> list[dict[str, Any]]:
    return list(db.gaps.find({"projectId": project_id}).sort("rank", -1))


def project_view(db: Database, doc: dict[str, Any]) -> dict[str, Any]:
    pid = doc["_id"]
    events = [
        dump(WatchEvent(gap_id=e["gapId"], date=e["date"], kind=e["kind"], text=e["text"]))
        for e in db.watch_events.find({"projectId": pid}).sort("date", -1).limit(50)
    ]
    project = Project(
        id=pid,
        topic=doc["topic"],
        goal=doc["goal"],
        window=tuple(doc["window"]),
        status=doc["status"],
        dims=doc.get("dims") or [],
        papers=[],
        gaps=[],
        implausible=doc.get("implausible") or [],
        created_on=doc["createdOn"],
        built_on=doc.get("builtOn"),
        coverage=float(doc.get("coverage") or 0),
        coverage_estimated=(doc.get("coverageDetail") or {}).get("estimated"),
        since_last_visit=doc.get("sinceLastVisit") or [],
        events=[],
        seed=int(doc.get("seed") or 0),
        demo=False,
    )
    out = dump(project)
    # Papers and gaps are already API-shaped; skip re-validating hundreds of models twice.
    out["papers"] = [paper_view(p) for p in map_papers(db, pid)]
    out["gaps"] = [gap_view(g) for g in project_gaps(db, pid)]
    out["events"] = events
    return out


def project_summary(db: Database, doc: dict[str, Any]) -> dict[str, Any]:
    pid = doc["_id"]
    gaps = list(db.gaps.find({"projectId": pid, "setAside": {"$exists": False}}, {"verdict": 1}))
    return dump(
        ProjectSummary(
            id=pid,
            topic=doc["topic"],
            goal=doc["goal"],
            window=tuple(doc["window"]),
            status=doc["status"],
            dims=doc.get("dims") or [],
            created_on=doc["createdOn"],
            built_on=doc.get("builtOn"),
            coverage=float(doc.get("coverage") or 0),
            coverage_estimated=(doc.get("coverageDetail") or {}).get("estimated"),
            paper_count=len(map_papers(db, pid)),
            gap_count=len(gaps),
            open_gap_count=sum(1 for g in gaps if g.get("verdict") == "open"),
            since_last_visit=doc.get("sinceLastVisit") or [],
            demo=False,
        )
    )
