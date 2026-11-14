"""Gaps API: ranked list, gap report, watch/dismiss/restore, challenges, flags, watchlist."""

from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

from backend.api.auth import current_user
from backend.app import create_app
from backend.pipeline import tribunal

CELL = {"method": "gan", "task": "qa"}


def _gap(gap_id: str, project_id: str, rank: float, **extra) -> dict:
    doc = {
        "_id": gap_id,
        "projectId": project_id,
        "id": gap_id,
        "kind": "empty-cell",
        "title": f"Gap {gap_id}",
        "claim": "No paper combines GANs with question answering.",
        "cell": CELL,
        "verdict": "open",
        "detectorScore": 0.7,
        "feasibility": 0.5,
        "grounds": ["Empty cell on the map."],
        "warrant": "Structured match found no paper in this cell.",
        "quotes": [],
        "question": "Does GAN-based QA exist?",
        "study": {"data": "d", "method": "m", "baseline": "b", "metric": "x"},
        "detectedOn": "2026-10-01",
        "cells2d": True,
        "watched": False,
        "dismissed": None,
        "rank": rank,
        "tribunal": {"queries": [], "candidates": [{"title": "Candidate paper", "year": 2024, "authors": "X. Y."}]},
    }
    doc.update(extra)
    return doc


@pytest.fixture
def user_box():
    return {"user": "alice"}


@pytest.fixture
def client(monkeypatch, user_box):
    app = create_app()
    app.dependency_overrides[current_user] = lambda: user_box["user"]
    with TestClient(app) as c:
        yield c


@pytest.fixture
def seeded(db):
    """Two projects: alice's map with three gaps and papers, and bob's map."""
    for pid, owner, topic in [("alice-map", "alice", "Alice topic"), ("bob-map", "bob", "Bob topic")]:
        db.projects.insert_one(
            {
                "_id": pid,
                "userId": owner,
                "topic": topic,
                "goal": "thesis",
                "window": [2020, 2025],
                "status": "ready",
                "dims": [],
                "createdOn": "2026-10-01",
                "coverage": 0.5,
                "sinceLastVisit": [],
                "seed": 1,
                "demo": False,
            }
        )
    db.gaps.insert_many(
        [
            _gap("g-top", "alice-map", 0.9),
            _gap("g-mid", "alice-map", 0.5, cell={"method": "vae", "task": "summ"}),
            _gap("g-bob", "bob-map", 0.8),
        ]
    )
    papers = [
        ("p1", "alice-map", {"method": "gan", "task": "dial"}, 10),
        ("p2", "alice-map", {"method": "vae", "task": "qa"}, 30),
        ("p3", "alice-map", {"method": "rag", "task": "summ"}, 5),
        ("p4", "alice-map", {"method": "rag", "task": "dial"}, 99),
    ]
    for pid_, project, facets, cites in papers:
        db.papers.insert_one(
            {
                "_id": f"{project}:{pid_}",
                "projectId": project,
                "id": f"W{pid_}",
                "title": f"Paper {pid_}",
                "authors": "A. Author",
                "year": 2023,
                "venue": "V",
                "citations": cites,
                "openAccess": False,
                "relevant": True,
                "facets": facets,
            }
        )
    return db


def test_ranked_list_is_scoped_to_owner(client, seeded, user_box):
    ids = [g["id"] for g in client.get("/api/projects/alice-map/gaps").json()]
    assert ids == ["g-top", "g-mid"]
    user_box["user"] = "bob"
    assert client.get("/api/projects/alice-map/gaps").status_code == 404


def test_gap_report_has_neighbour_papers_and_candidates(client, seeded):
    body = client.get("/api/gaps/g-top").json()
    assert body["projectId"] == "alice-map"
    assert body["gap"]["id"] == "g-top" and body["gap"]["verdict"] == "open"
    # Shares the gan or qa value: p1 (gan), p2 (qa); p4 and p3 do not match. Most cited first.
    assert [p["id"] for p in body["papers"]] == ["Wp2", "Wp1"]
    assert body["candidates"] == [{"paper": "Candidate paper", "year": 2024, "authors": "X. Y.", "match": ""}]


def test_other_users_gap_is_not_found(client, seeded, user_box):
    user_box["user"] = "bob"
    r = client.get("/api/gaps/g-top")
    assert r.status_code == 404
    assert r.json() == {"detail": "This map does not exist."}


def test_watch_round_trip(client, seeded):
    assert client.post("/api/gaps/g-top/watch", json={"watched": True}).json() == {"watched": True}
    flags = client.get("/api/flags").json()
    assert flags["watched"] == {"g-top": True}
    watchlist = client.get("/api/watchlist").json()
    assert [w["gap"]["id"] for w in watchlist["gaps"]] == ["g-top"]
    assert watchlist["gaps"][0]["topic"] == "Alice topic"
    assert watchlist["gaps"][0]["projectId"] == "alice-map"

    client.post("/api/gaps/g-top/watch", json={"watched": False})
    assert client.get("/api/flags").json()["watched"] == {}
    assert client.get("/api/watchlist").json()["gaps"] == []


def test_dismiss_and_restore_round_trip(client, seeded):
    r = client.post("/api/gaps/g-mid/dismiss", json={"reason": "Too broad for my thesis."})
    assert r.json() == {"dismissed": "Too broad for my thesis."}
    assert client.get("/api/flags").json()["dismissed"] == {"g-mid": "Too broad for my thesis."}
    assert client.post("/api/gaps/g-mid/restore").json() == {"ok": True}
    assert client.get("/api/flags").json()["dismissed"] == {}


def test_restore_set_aside_gap_is_remembered(client, seeded, db):
    db.gaps.update_one({"_id": "g-mid"}, {"$set": {"setAside": "implausible"}})
    listed = {g["id"]: g for g in client.get("/api/projects/alice-map/gaps").json()}
    assert listed["g-mid"]["setAside"] == "implausible"
    assert client.post("/api/gaps/g-mid/restore").json() == {"ok": True}
    assert "setAside" not in db.gaps.find_one({"_id": "g-mid"})
    assert db.projects.find_one({"_id": "alice-map"})["restored"] == ["g-mid"]
    # restoring a gap that was never set aside adds nothing
    client.post("/api/gaps/g-top/restore")
    assert db.projects.find_one({"_id": "alice-map"})["restored"] == ["g-mid"]


def test_watch_and_dismiss_are_owner_only(client, seeded, user_box):
    user_box["user"] = "bob"
    assert client.post("/api/gaps/g-top/watch", json={"watched": True}).status_code == 404
    assert client.post("/api/gaps/g-top/dismiss", json={"reason": "x"}).status_code == 404
    assert client.post("/api/gaps/g-top/restore").status_code == 404


def test_flags_only_cover_the_users_projects(client, seeded, user_box):
    client.post("/api/gaps/g-top/watch", json={"watched": True})
    user_box["user"] = "bob"
    assert client.get("/api/flags").json() == {"watched": {}, "dismissed": {}, "challenges": {}}


def test_challenge_closes_with_outcome(client, seeded, monkeypatch):
    seen = {}

    async def fake_check(project, gap, doi):
        seen["doi"] = doi
        seen["gap"] = gap["_id"]
        return {"outcome": "closes", "text": "A paper already studies this combination.", "priorWork": None}

    monkeypatch.setattr(tribunal, "check_challenge", fake_check, raising=False)
    r = client.post("/api/gaps/g-top/challenge", json={"doi": "10.1000/xyz123"})
    assert r.status_code == 200 and r.json() == {"state": "checking"}

    body = _wait_for_done(client, "/api/gaps/g-top/challenge")
    assert body == {
        "doi": "10.1000/xyz123",
        "state": "done",
        "outcome": "A paper already studies this combination.",
    }
    assert seen == {"doi": "10.1000/xyz123", "gap": "g-top"}
    assert client.get("/api/flags").json()["challenges"]["g-top"]["state"] == "done"


def test_challenge_failure_gives_plain_outcome(client, seeded, monkeypatch):
    async def broken(project, gap, doi):
        raise RuntimeError("paper service down")

    monkeypatch.setattr(tribunal, "check_challenge", broken, raising=False)
    client.post("/api/gaps/g-mid/challenge", json={"doi": "10.1000/abc999"})
    body = _wait_for_done(client, "/api/gaps/g-mid/challenge")
    assert body["state"] == "done"
    assert body["outcome"] == "We could not read that paper. Check the DOI and try again."


def test_challenge_read_before_any_check_is_404(client, seeded):
    assert client.get("/api/gaps/g-top/challenge").status_code == 404


def test_challenge_is_owner_only(client, seeded, user_box, monkeypatch):
    user_box["user"] = "bob"
    assert client.post("/api/gaps/g-top/challenge", json={"doi": "10.1000/xyz123"}).status_code == 404
    assert client.get("/api/gaps/g-top/challenge").status_code == 404


def _wait_for_done(client, url: str, timeout: float = 5.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        body = client.get(url).json()
        if body.get("state") == "done":
            return body
        time.sleep(0.02)
    raise AssertionError("the check did not finish")
