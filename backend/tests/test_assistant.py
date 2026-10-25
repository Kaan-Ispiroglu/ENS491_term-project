from __future__ import annotations

import re

from fastapi.testclient import TestClient

from backend.api.assistant import clean_text, validate_command
from backend.app import create_app
from backend.llm.router import LLMRouter, set_router
from backend.tests.fakes import FakeProvider

DIMS = [
    {"id": "method", "name": "Method", "values": [{"id": "rag", "label": "Retrieval"}, {"id": "ft", "label": "Fine-tuning"}]},
    {"id": "task", "name": "Task", "values": [{"id": "qa", "label": "Question answering"}, {"id": "sum", "label": "Summarisation"}]},
]


def seed(db):
    for pid, user in (("p1", "dev"), ("p2", "other")):
        db.projects.insert_one({"_id": pid, "userId": user, "topic": f"Hallucination {pid}", "goal": "thesis", "window": [2020, 2025],
                                "status": "ready", "dims": DIMS, "implausible": [], "createdOn": "2026-01-01", "coverage": 0.8})
    papers = [("w1", "rag", "qa"), ("w2", "rag", "sum"), ("w3", "ft", "qa")]
    for wid, m, t in papers:
        db.papers.insert_one({"_id": f"p1:{wid}", "projectId": "p1", "id": wid, "title": f"Retrieval paper {wid}", "authors": "Lee",
                              "year": 2023, "venue": "ACL", "citations": 10, "relevant": True, "facets": {"method": m, "task": t},
                              "facetEvidence": {"method": {"text": "We use retrieval to ground answers", "span": [0, 10]}}})
    db.gaps.insert_one({"_id": "g1", "projectId": "p1", "id": "g1", "kind": "empty-cell", "title": "Fine-tuning for summarisation",
                        "claim": "Nobody has combined them.", "cell": {"method": "ft", "task": "sum"}, "verdict": "open",
                        "confidence": {"prior": 0.3, "coverage": 0.8, "extraction": 0.9, "papersChecked": 20}, "detectorScore": 0.5,
                        "feasibility": 0.7, "grounds": ["Zero papers in the cell"], "warrant": "Both are common.", "quotes": [],
                        "question": "Does it work?", "study": {"data": "d", "method": "m", "baseline": "b", "metric": "x"},
                        "detectedOn": "2026-01-02", "rank": 1.0, "dismissed": None})


def ask(db, question, user_ok=True, **extra):
    seed(db)
    with TestClient(create_app()) as c:
        return c.post("/api/assistant", json={"question": question, **extra})


def test_reply_shape_and_markers_resolve(db):
    r = ask(db, "What is studied?", projectId="p1")
    assert r.status_code == 200
    d = r.json()
    assert set(d) <= {"text", "sources", "links", "command", "applied"}
    marks = {int(n) for n in re.findall(r"\[(\d+)\]", d["text"])}
    assert marks and marks <= set(range(1, len(d["sources"]) + 1))
    assert all(isinstance(s["label"], str) for s in d["sources"])
    assert d["sources"][0]["label"].startswith("Map counts: Method")


def test_command_from_show(db):
    d = ask(db, "Show task by method", projectId="p1").json()
    assert d["command"] == {"type": "axes", "x": "method", "y": "task"} or d["command"]["type"] == "axes"
    assert d["applied"].startswith("Map ")


def test_gap_context_links(db):
    d = ask(db, "Why was this flagged?", projectId="p1", gapId="g1").json()
    assert d["text"]


def test_other_users_project_hidden(db):
    assert ask(db, "hello", projectId="p2").status_code == 404


def test_home_lists_own_projects_only(db, fake_llm):
    r = ask(db, "Which map has most gaps?")
    labels = [s["label"] for s in r.json()["sources"]]
    assert labels == ["Your map: Hallucination p1"][: len(labels)]
    assert r.json()["links"][0]["to"] == "/p/p1"


def test_clean_text_renumbers_and_drops_unknown():
    text, order = clean_text("First fact [3]. Invented claim [9]. Second fact [1]. Again [3].", 4)
    assert text == "First fact [1]. Second fact [2]. Again [1]."
    assert order == [3, 1]


def test_clean_text_bullets_and_paragraphs():
    text, order = clean_text("Intro [2].\n\n- A [1]\n- B [7]\n\nOnly bad [8].", 3)
    assert text == "Intro [1].\n\n- A [2]"
    assert order == [2, 1]


def test_invalid_command_dropped():
    project = {"dims": DIMS}
    assert validate_command({"type": "axes", "x": "nope", "y": "nada"}, project) is None
    assert validate_command({"type": "filter", "kind": "weird"}, project) is None
    assert validate_command({"type": "none"}, project) is None
    assert validate_command({"type": "axes", "x": "nope", "y": "task"}, project) == ({"type": "axes", "y": "task"}, "Map rows set to Task.")
    assert validate_command({"type": "filter", "kind": "bridge"}, project)[1] == "Gap list filtered to missing links."


def test_model_output_with_unknown_sources_and_bad_command(db):
    out = {"text": "Real fact [1]. Made up fact [42].", "cites": [1, 42], "command": {"type": "filter", "kind": "bogus"}}
    set_router(LLMRouter([FakeProvider({"assistant": lambda s, p, sc: out})]))
    d = ask(db, "anything", projectId="p1").json()
    assert d["text"] == "Real fact [1]."
    assert "command" not in d and len(d["sources"]) == 1


def test_llm_failure_falls_back(db):
    set_router(LLMRouter([]))
    d = ask(db, "hello", projectId="p1").json()
    assert d["sources"] == [] and d["links"] == [] and "not available" in d["text"]
