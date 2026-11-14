"""MongoDB access.

With MONGODB_URI set, this talks to MongoDB (Atlas in production). Without it,
an in-memory mongomock database is used and snapshotted to a JSON file, so local
data survives restarts. Both expose the same pymongo API.

Collections (one document shape each; see COLLECTIONS below for fields):
  projects, papers, gaps, jobs, build_events, watch_events, challenges,
  llm_cache, source_cache, usage
"""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Any

from bson import json_util
from pymongo.database import Database

from backend.config import get_settings

log = logging.getLogger(__name__)

COLLECTIONS: dict[str, str] = {
    "projects": "_id=id, userId, topic, goal, window[2], status, dims[{id, name, values[{id, label, kind?}]}], implausible[] (legacy; converted to gaps with setAside), restored[] (gap ids never set aside again), createdOn, builtOn?, "
    "coverage (float), coverageDetail{a, b, both, union, estimate, low, high, n, coverageLow, coverageHigh, method, recall, stratified, pooled, estimated, citationList}, citationList{k, listed, listedRelevant, foundBySearch, added, addedRelevant, noAbstract, titleOnly}, extraction (r), seed, demo, sinceLastVisit[], lastBuildId?, exclude[], conversation{...}, "
    "pendingSplit{dimId, valueId, label, into[{id, label}]}",
    "papers": "_id='{projectId}:{workId}', projectId, id (OpenAlex W id), title, authors (display string), "
    "authorList[], year, publicationDate, venue, citations, openAccess, doi, abstract, referencedWorks[], channels[] "
    "('A' keyword, 'B' semantic, 'S' snowball), queries[], relevant (bool|None), relevanceWhy, "
    "facets{dimId: valueId}, facetEvidence{dimId: {text, span[2]}}, alsoFacets{dimId: [valueId]}, alsoEvidence{dimId: {valueId: {text, span[2]}}}, claims[{text, span}], "
    "limitations[{text, span}], extractedAt?, abstractSource (openalex|crossref|semanticscholar|none), titleOnly? (true: no abstract, placed from the title)",
    "gaps": "_id=id, projectId, + every field of the Gap model (camelCase), cells2d (bool), watched (bool), "
    "dismissed (reason|None), rank (float), scores{neighbour, factorization}, tribunal{queries[], candidates[{id, title, authors, year, doi, facets, match}], checkedAt}, "
    "report{writtenAt, evidenceCount}, watch{lastCheckedAt, seen[]}",
    "candidates": "_id='{projectId}:{workId}', projectId, gapIds[], the paper fields above, facets, facetEvidence "
    "(papers found while checking prior work; never shown on the map)",
    "jobs": "_id=buildId, projectId, state (queued|running|done|failed), stages[{name, state, startedAt, "
    "finishedAt, error?}], counters{found, mapped, gaps, checked}, startedAt, finishedAt?, error?",
    "build_events": "_id auto, buildId, projectId, seq (int, per build), at, type, data{}",
    "watch_events": "_id auto, projectId, gapId, date, kind, text, seen (bool)",
    "challenges": "_id=gapId, projectId, doi, state (checking|done), outcome?",
    "llm_cache": "_id=sha256 of request, task, provider, model, response, createdAt",
    "source_cache": "_id=sha256 of url+params, url, params, body, fetchedAt",
    "usage": "_id='{service}:{YYYY-MM-DD}', service, day, calls, costUsd",
}

_client: Any = None
_db: Database | None = None
_lock = threading.Lock()


def get_db() -> Database:
    global _client, _db
    if _db is not None:
        return _db
    with _lock:
        if _db is not None:
            return _db
        s = get_settings()
        if s.mongodb_uri:
            from pymongo import MongoClient

            _client = MongoClient(s.mongodb_uri, serverSelectionTimeoutMS=5000)
            _db = _client[s.mongodb_db]
        else:
            import mongomock

            _client = mongomock.MongoClient()
            _db = _client[s.mongodb_db]
            load_snapshot(_db, s.snapshot_path)
        ensure_indexes(_db)
    return _db


def use_db(db: Database) -> None:
    """Point the app at a given database (tests)."""
    global _db
    _db = db
    ensure_indexes(db)


def is_memory() -> bool:
    return not get_settings().mongodb_uri


def ensure_indexes(db: Database) -> None:
    db.papers.create_index([("projectId", 1), ("relevant", 1)])
    db.gaps.create_index([("projectId", 1), ("rank", -1)])
    db.jobs.create_index([("projectId", 1)])
    db.candidates.create_index([("projectId", 1)])
    db.build_events.create_index([("buildId", 1), ("seq", 1)])
    db.watch_events.create_index([("projectId", 1), ("date", -1)])
    db.projects.create_index([("userId", 1)])


def ping(db: Database | None = None) -> dict[str, Any]:
    db = db or get_db()
    try:
        db.command("ping")
        return {"ok": True, "kind": "memory" if is_memory() else "mongodb"}
    except Exception as e:  # pragma: no cover - depends on network
        return {"ok": False, "kind": "mongodb", "error": str(e)}


# ── Snapshot for the in-memory store ─────────────────────────────────────────

# Caches can be large and are cheap to lose; everything else is kept.
_SNAPSHOT_SKIP = {"build_events"}


def save_snapshot(db: Database | None = None, path: Path | None = None) -> None:
    if not is_memory():
        return
    db = db or get_db()
    path = path or get_settings().snapshot_path
    data = {name: list(db[name].find()) for name in db.list_collection_names() if name not in _SNAPSHOT_SKIP}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json_util.dumps(data))
    tmp.replace(path)


def load_snapshot(db: Database, path: Path) -> None:
    if not path.exists():
        return
    try:
        data = json_util.loads(path.read_text())
    except (OSError, json.JSONDecodeError, ValueError) as e:
        log.warning("snapshot %s unreadable, starting empty: %s", path, e)
        return
    for name, docs in data.items():
        if docs:
            db[name].insert_many(docs)
    log.info("loaded snapshot %s (%d collections)", path, len(data))
