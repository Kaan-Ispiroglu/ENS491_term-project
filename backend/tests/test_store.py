"""Snapshot of the in-memory store: save, load, and what is left out."""

from __future__ import annotations

from backend.store import mongo


def test_snapshot_round_trip(db, tmp_path):
    path = tmp_path / "snap" / "store.json"
    db.projects.insert_one({"_id": "p1", "topic": "LLM hallucination", "window": [2019, 2024], "dims": [{"id": "d1"}]})
    db.gaps.insert_one({"_id": "g1", "projectId": "p1", "rank": 0.5, "cell": {"d1": "v1"}})
    db.build_events.insert_one({"buildId": "b1", "seq": 1, "type": "log", "data": {}})

    mongo.save_snapshot(db, path)

    from mongomock import MongoClient

    restored = MongoClient()["fresh"]
    mongo.load_snapshot(restored, path)

    assert restored.projects.find_one({"_id": "p1"}) == db.projects.find_one({"_id": "p1"})
    assert restored.gaps.find_one({"_id": "g1"})["cell"] == {"d1": "v1"}
    assert restored.build_events.count_documents({}) == 0  # build events are not snapshotted


def _document_count(db) -> int:
    return sum(db[name].count_documents({}) for name in db.list_collection_names())


def test_load_missing_snapshot_is_a_no_op(db, tmp_path):
    mongo.load_snapshot(db, tmp_path / "absent.json")
    assert _document_count(db) == 0


def test_unreadable_snapshot_starts_empty(db, tmp_path):
    path = tmp_path / "broken.json"
    path.write_text("{not json")
    mongo.load_snapshot(db, path)
    assert _document_count(db) == 0
