"""Projects API: create, scope, build, SSE progress, paper cells, ownership."""

from __future__ import annotations

import json
import sys
import types

import pytest
from fastapi.testclient import TestClient

from backend.api.auth import current_user
from backend.app import create_app
from backend.jobs import runner

DIMS = [
    {"id": "method", "name": "Method", "values": [{"id": "gan", "label": "GAN"}, {"id": "vae", "label": "VAE"}]},
    {"id": "task", "name": "Task", "values": [{"id": "qa", "label": "QA"}, {"id": "summ", "label": "Summarisation"}]},
]


@pytest.fixture
def user_box():
    """Lets a test switch which user the requests come from."""
    return {"user": "alice"}


@pytest.fixture
def client(monkeypatch, user_box):
    async def fake_propose(llm, topic, goal, window):
        return DIMS

    monkeypatch.setattr("backend.pipeline.scope.propose_dimensions", fake_propose, raising=False)
    app = create_app()
    app.dependency_overrides[current_user] = lambda: user_box["user"]
    with TestClient(app) as c:
        c.user_box = user_box
        yield c


def _create(client, topic="Hallucination detection in LLMs"):
    r = client.post("/api/projects", json={"topic": topic, "goal": "thesis", "window": [2020, 2025]})
    assert r.status_code == 200, r.text
    return r.json()


def test_create_get_scope_list(client):
    project = _create(client)
    assert project["status"] == "scoping"
    assert project["dims"] == DIMS
    assert project["id"].startswith("hallucination-detection-in-llms"[:24].rstrip("-"))
    assert len(project["id"].rsplit("-", 1)[1]) == 4

    got = client.get(f"/api/projects/{project['id']}").json()
    assert got["topic"] == "Hallucination detection in LLMs"
    assert got["papers"] == [] and got["gaps"] == []

    new_dims = [
        {"id": "method", "name": "Method", "values": [{"id": "rag", "label": "RAG"}, {"id": "ft", "label": "Fine-tuning"}]},
        {"id": "task", "name": "Task", "values": [{"id": "qa", "label": "QA"}, {"id": "dial", "label": "Dialogue"}]},
    ]
    put = client.put(f"/api/projects/{project['id']}/scope", json={"dims": new_dims})
    assert put.status_code == 200, put.text
    assert put.json()["dims"] == new_dims

    listed = client.get("/api/projects").json()
    assert [p["id"] for p in listed] == [project["id"]]
    assert listed[0]["paperCount"] == 0 and listed[0]["gapCount"] == 0


def test_scope_validation(client):
    project = _create(client)
    one_value = [
        {"id": "method", "name": "Method", "values": [{"id": "gan", "label": "GAN"}]},
        {"id": "task", "name": "Task", "values": [{"id": "qa", "label": "QA"}, {"id": "s", "label": "S"}]},
    ]
    r = client.put(f"/api/projects/{project['id']}/scope", json={"dims": one_value})
    assert r.status_code == 400
    assert "at least two values" in r.json()["detail"]

    dup = [DIMS[0], {**DIMS[0], "name": "Again"}]
    r = client.put(f"/api/projects/{project['id']}/scope", json={"dims": dup})
    assert r.status_code == 400


def test_repropose_only_while_scoping(client, monkeypatch):
    project = _create(client)
    async def other(llm, topic, goal, window):
        return DIMS[::-1]

    monkeypatch.setattr("backend.pipeline.scope.propose_dimensions", other, raising=False)
    r = client.post(f"/api/projects/{project['id']}/scope")
    assert r.status_code == 200 and r.json()["dims"] == DIMS[::-1]


def test_create_survives_failed_proposal(client, monkeypatch):
    async def broken(llm, topic, goal, window):
        raise RuntimeError("no LLM provider")

    monkeypatch.setattr("backend.pipeline.scope.propose_dimensions", broken, raising=False)
    project = _create(client)
    assert project["dims"] == []


def test_bad_window_is_rejected(client):
    r = client.post("/api/projects", json={"topic": "Something useful", "goal": "thesis", "window": [2025, 2020]})
    assert r.status_code == 400


def test_build_starts_then_scope_is_locked(client, db, fake_stage):
    project = _create(client)
    pid = project["id"]
    r = client.post(f"/api/projects/{pid}/build")
    assert r.status_code == 200 and "buildId" in r.json()
    db.projects.update_one({"_id": pid}, {"$set": {"status": "building"}})
    r = client.put(f"/api/projects/{pid}/scope", json={"dims": DIMS})
    assert r.status_code == 409


def test_build_refused_with_one_usable_dimension(client, db):
    project = _create(client)
    pid = project["id"]
    thin = [DIMS[0], {"id": "task", "name": "Task", "values": [{"id": "qa", "label": "QA"}]}]
    db.projects.update_one({"_id": pid}, {"$set": {"dims": thin}})
    r = client.post(f"/api/projects/{pid}/build")
    assert r.status_code == 409
    assert "two values each" in r.json()["detail"]


def test_build_status_before_any_build(client):
    project = _create(client)
    assert client.get(f"/api/projects/{project['id']}/build").status_code == 404


@pytest.fixture
def fake_stage(monkeypatch):
    """A one-stage pipeline that logs and counts, so a build runs fast and offline."""
    module = types.ModuleType("backend.pipeline.fakestage")

    async def run(ctx):
        await ctx.log("Fake stage is reading the papers.")
        await ctx.count(found=3, mapped=2)
        await ctx.snapshot()

    module.run = run
    monkeypatch.setitem(sys.modules, "backend.pipeline.fakestage", module)
    monkeypatch.setattr(runner, "STAGES", [("fakestage", "harvest")])


def _parse_sse(text: str) -> list[tuple[str, str, dict]]:
    events = []
    for block in text.split("\n\n"):
        if not block.strip() or block.startswith(":"):
            continue
        fields = dict(line.split(": ", 1) for line in block.splitlines() if ": " in line)
        events.append((fields["id"], fields["event"], json.loads(fields["data"])))
    return events


def test_build_streams_events_and_finishes(client, fake_stage):
    project = _create(client)
    pid = project["id"]
    build_id = client.post(f"/api/projects/{pid}/build").json()["buildId"]

    with client.stream("GET", f"/api/projects/{pid}/build/events") as r:
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        assert r.headers["cache-control"] == "no-cache"
        assert r.headers["x-accel-buffering"] == "no"
        body = "".join(r.iter_text())

    events = _parse_sse(body)
    types_seen = [t for _, t, _ in events]
    assert types_seen[0] == "stage"
    assert events[0][2] == {"stage": "fakestage", "uiStage": "harvest", "state": "running"}
    assert "log" in types_seen and "counters" in types_seen and "years" in types_seen
    assert types_seen[-1] == "done"
    seqs = [int(s) for s, _, _ in events]
    assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)

    status = client.get(f"/api/projects/{pid}/build").json()
    assert status["buildId"] == build_id and status["state"] == "done"
    assert status["stages"] == [{"name": "fakestage", "state": "done"}]
    assert status["counters"]["found"] == 3

    # Replay from a sequence number returns only the later events.
    last_seq = seqs[-2]
    with client.stream("GET", f"/api/projects/{pid}/build/events?after={last_seq}") as r:
        tail = _parse_sse("".join(r.iter_text()))
    assert [t for _, t, _ in tail] == ["done"]

    with client.stream("GET", f"/api/projects/{pid}/build/events", headers={"Last-Event-ID": str(seqs[0])}) as r:
        resumed = _parse_sse("".join(r.iter_text()))
    assert [int(s) for s, _, _ in resumed] == seqs[1:]

    project_now = client.get(f"/api/projects/{pid}").json()
    assert project_now["status"] == "ready"


def test_papers_counts_and_cell(client, db):
    project = _create(client)
    pid = project["id"]
    rows = [
        ("p1", "gan", "qa", 40, True),
        ("p2", "gan", "qa", 90, True),
        ("p3", "vae", "summ", 5, True),
        ("p4", "gan", "qa", 999, False),  # not relevant: not on the map
    ]
    for pid_, method, task, cites, relevant in rows:
        db.papers.insert_one(
            {
                "_id": f"{pid}:{pid_}",
                "projectId": pid,
                "id": f"W{pid_}",
                "title": f"Paper {pid_}",
                "authors": "A. Author",
                "year": 2023,
                "venue": "Venue",
                "citations": cites,
                "openAccess": True,
                "relevant": relevant,
                "facets": {"method": method, "task": task},
            }
        )
    counts = client.get(f"/api/projects/{pid}/papers", params={"x": "method", "y": "task"}).json()
    assert counts == {"x": "method", "y": "task", "counts": {"gan|qa": 2, "vae|summ": 1}}

    cell = client.get(f"/api/projects/{pid}/papers", params={"x": "method", "y": "task", "cell": "gan|qa"}).json()
    assert [p["id"] for p in cell] == ["Wp2", "Wp1"]


def test_visit_clears_since_last_visit(client, db):
    project = _create(client)
    db.projects.update_one({"_id": project["id"]}, {"$set": {"sinceLastVisit": ["gap-1"]}})
    assert client.post(f"/api/projects/{project['id']}/visit").json() == {"ok": True}
    assert client.get(f"/api/projects/{project['id']}").json()["sinceLastVisit"] == []


def test_other_users_see_nothing(client, user_box):
    project = _create(client)
    pid = project["id"]
    user_box["user"] = "bob"
    assert client.get("/api/projects").json() == []
    assert client.get(f"/api/projects/{pid}").status_code == 404
    assert client.delete(f"/api/projects/{pid}").status_code == 404
    assert client.put(f"/api/projects/{pid}/scope", json={"dims": DIMS}).status_code == 404
    assert client.post(f"/api/projects/{pid}/build").status_code == 404
    assert client.get(f"/api/projects/{pid}/papers", params={"x": "a", "y": "b"}).status_code == 404
    user_box["user"] = "alice"
    assert client.get(f"/api/projects/{pid}").status_code == 200


def test_delete_removes_project(client, db):
    project = _create(client)
    pid = project["id"]
    assert client.delete(f"/api/projects/{pid}").json() == {"ok": True}
    assert client.get(f"/api/projects/{pid}").status_code == 404
    assert db.projects.count_documents({"_id": pid}) == 0
