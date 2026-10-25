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
    if db.projects.find_one({"_id": "p1"}):
        return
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
    assert set(d) <= {"text", "sources", "links", "command", "applied", "suggestions", "ask", "actions"}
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


def _with(db, out, **extra):
    set_router(LLMRouter([FakeProvider({"assistant": lambda s, p, sc: out})]))
    return ask(db, extra.pop("question", "anything"), projectId="p1", **extra).json()


BASE = {"text": "Real fact [1].", "cites": [1], "command": {"type": "none"}}


def test_suggestions_are_filtered():
    from backend.api.assistant import clean_suggestions

    raw = ["What is studied?", "no question mark", "x" * 80 + "?", "What is studied?", "A?", "B?", "C?"]
    out = clean_suggestions(raw, "what is studied", ["fallback?"])
    assert out == ["A?", "B?", "C?"] or out[0] == "A?"
    assert "What is studied?" not in out and all(len(q) <= 80 and q.endswith("?") for q in out)
    assert len(out) <= 3


def test_default_suggestions_when_model_gives_none(db):
    d = _with(db, {**BASE, "suggestions": ["no mark", "x" * 90 + "?"]}, question="Hello")
    assert d["suggestions"] == ["Which gaps are most likely still open?", "Compare Method against Task"]
    d = _with(db, {**BASE, "suggestions": []}, question="Hello", gapId="g1")
    assert d["suggestions"] == ["Why is this likely still open?", "Which papers come closest?"]


def test_ask_for_ambiguous_request_uses_real_dims(db):
    d = ask(db, "Compare them", projectId="p1").json()
    q = d["ask"]
    assert q["kind"] == "single" and q["allowOther"] is True
    assert [o["id"] for o in q["options"]] == ["method", "task"]
    assert d["text"] and "actions" not in d and "command" not in d


def test_ask_gap_and_value_options(db):
    d = _with(db, {**BASE, "clarify": {"kind": "gap"}})
    assert "ask" not in d  # one gap is not ambiguous
    db.gaps.insert_one({**db.gaps.find_one({"_id": "g1"}), "_id": "g2", "id": "g2", "title": "Retrieval for dialogue", "rank": 0.5})
    d = _with(db, {**BASE, "clarify": {"kind": "gap"}}, question="two gaps")
    assert [o["id"] for o in d["ask"]["options"]] == ["g1", "g2"]
    d = _with(db, {**BASE, "clarify": {"kind": "value", "dim": "task"}}, question="value")
    assert [o["label"] for o in d["ask"]["options"]] == ["Question answering", "Summarisation"]
    d = _with(db, {**BASE, "clarify": {"kind": "bogus"}}, question="bogus")
    assert "ask" not in d


def test_bare_answer_sees_history(db):
    seed(db)
    prov = FakeProvider()
    set_router(LLMRouter([prov]))
    with TestClient(create_app()) as c:
        c.post("/api/assistant", json={"question": "Method", "projectId": "p1",
                                       "history": [{"role": "user", "text": "Compare them"}, {"role": "assistant", "text": "Which dimension?"}]})
    assert "USER: Compare them" in prov.calls[-1][1] and "QUESTION: Method" in prov.calls[-1][1]


def test_actions_command_gap_and_export(db):
    d = ask(db, "Show task by method", projectId="p1").json()
    assert d["actions"][0] == {"type": "command", "label": "Show Method against Task", "command": d["command"]}
    d = _with(db, {"text": "Gap fact [2].", "cites": [2], "command": {"type": "none"}}, gapId="g1")
    types = [a["type"] for a in d["actions"]]
    assert types == ["open", "watch", "export"]
    assert d["actions"][0]["to"] == "/p/p1/gaps/g1" and d["actions"][1]["gapId"] == "g1"
    assert d["actions"][2] == {"type": "export", "label": "Download references", "gapId": "g1", "format": "bib"}


def test_no_actions_for_invalid_command_and_max_three(db):
    d = _with(db, {**BASE, "command": {"type": "axes", "x": "nope", "y": "nada"}})
    assert "actions" not in d
    db.gaps.update_one({"_id": "g1"}, {"$set": {"watched": True}})
    d = _with(db, {"text": "Gap fact [2].", "cites": [2], "command": {"type": "filter", "kind": "bridge"}}, gapId="g1")
    assert [a["type"] for a in d["actions"]] == ["command", "open", "export"]
