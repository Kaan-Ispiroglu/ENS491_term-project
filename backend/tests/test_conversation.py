"""Scoping conversation: questions, evidence counted from data, re-answering, finish, ownership."""

from __future__ import annotations

from backend.pipeline.detect import MIN_DIM_FILL
import sys
import types

import pytest
from fastapi.testclient import TestClient

from backend.api.auth import current_user
from backend.app import create_app
from backend.jobs import runner
from backend.llm.router import get_router
from backend.pipeline import conversation as convo
from backend.pipeline.base import tokens
from backend.pipeline.screen import _prompt as screen_prompt
from backend.store.mongo import get_db
from backend.tests.helpers import make_ctx

TOPIC = "Hallucination detection in large language models"


@pytest.fixture
def user_box():
    return {"user": "alice"}


@pytest.fixture
def client(user_box):
    app = create_app()
    app.dependency_overrides[current_user] = lambda: user_box["user"]
    with TestClient(app) as c:
        yield c


def _start(client, topic=TOPIC):
    r = client.post("/api/conversations", json={"topic": topic})
    assert r.status_code == 200, r.text
    return r.json()


def _answer(client, pid, qid, selected=(), **extra):
    r = client.post(f"/api/projects/{pid}/conversation/answer", json={"questionId": qid, "answer": {"selected": list(selected), **extra}})
    return r


def _opt(q, oid):
    return next(o for o in q["options"] if o["id"] == oid)


def _count(fake_openalex, query, years=None):
    return len(fake_openalex._all_match(query, years, None))


def _spec(conv_state, oid):
    """The phrases an option is counted with: the topic plus a narrower option's terms."""
    return conv_state["scopeQueries"][oid]


def _run_through(client, pid, conv):
    """Accept every preselection; returns the final conversation."""
    while conv["next"]:
        q = next(q for q in conv["questions"] if q["id"] == conv["next"])
        r = _answer(client, pid, q["id"], q.get("preselected") or [], **({"skipped": True} if q["id"] == "exclude" else {}))
        assert r.status_code == 200, r.text
        conv = r.json()
    return conv


def test_happy_path_and_evidence_is_counted(client, fake_openalex, db):
    conv = _start(client)
    pid = conv["projectId"]
    assert conv["next"] == "scope" and conv["sample"]["size"] > 10
    assert db.projects.find_one({"_id": pid})["status"] == "scoping"

    scope = conv["questions"][0]
    assert scope["preselected"] == ["keep"] and scope["allowOther"] and scope["kind"] == "single"
    assert 3 <= len(scope["options"]) <= 6
    state = db.projects.find_one({"_id": pid})["conversation"]
    keep_n = _count(fake_openalex, TOPIC)
    for o in scope["options"]:
        spec = _spec(state, o["id"])
        if o["id"].startswith("narrow"):
            assert spec[0] == TOPIC and len(spec) == 2  # topic AND the subfield's terms
        n = _count(fake_openalex, spec)
        assert o["evidence"] == f"≈ {n:,} paper" + ("" if n == 1 else "s")
        if o["id"].startswith("narrow"):
            assert n <= keep_n  # a narrower option never counts more than the topic
    narrow = next(o for o in scope["options"] if o["id"].startswith("narrow"))
    narrow_spec = _spec(state, narrow["id"])

    conv = _answer(client, pid, "scope", [narrow["id"]]).json()
    assert conv["next"] == "goal"
    goal = conv["questions"][-1]
    assert [o["id"] for o in goal["options"]] == ["thesis", "grant", "related-work"] and goal["preselected"] == ["thesis"]

    conv = _answer(client, pid, "goal", ["thesis"]).json()
    window = conv["questions"][-1]
    assert window["id"] == "window"
    last = convo.this_year()
    years = {str(y): _year(fake_openalex, narrow_spec, y) for y in range(last - 14, last + 1)}
    assert window["chart"]["counts"] == years
    for n in convo.WINDOW_YEARS:
        total = sum(years[str(y)] for y in range(last - n + 1, last + 1))
        assert _opt(window, f"last-{n}")["evidence"] == convo.count_evidence(total)
    assert len(window["preselected"]) == 1

    conv = _answer(client, pid, "window", ["last-5"]).json()
    dims_q = conv["questions"][-1]
    assert dims_q["id"] == "dims" and dims_q["kind"] == "multi" and dims_q["allowOther"]
    assert len(dims_q["preselected"]) >= 2
    for o in dims_q["options"]:
        assert o["evidence"].startswith("stated in ") and " of " in o["evidence"] and " · " in o["detail"]

    conv = _answer(client, pid, "dims", dims_q["preselected"]).json()
    exclude = conv["questions"][-1]
    assert exclude["id"] == "exclude" and exclude["allowSkip"]
    kinds = {o["label"]: o["evidence"] for o in exclude["options"]}
    assert kinds["Survey-style papers"] == "1 of 30 sampled papers" and kinds["Review articles"] == "1 of 30 sampled papers"

    picked = exclude["options"][0]["id"]
    conv = _answer(client, pid, "exclude", [picked]).json()
    assert conv["next"] is None
    s = conv["summary"]
    assert s["topic"] == narrow["label"] and s["goal"] == "thesis" and s["window"] == [last - 4, last]
    assert s["exclude"] == [exclude["options"][0]["label"]]
    assert [d["id"] for d in s["dims"]] == dims_q["preselected"]
    assert s["estimatedPapers"] == _count(fake_openalex, narrow_spec, (last - 4, last))
    assert set(s["dimFill"]) == {d["id"] for d in s["dims"]}
    assert all(0 <= v <= 1 for v in s["dimFill"].values())
    assert client.get(f"/api/projects/{pid}/conversation").json() == conv


def _year(fake, query, year):
    return _count(fake, query, (year, year))


def test_reanswering_scope_discards_later_questions(client):
    conv = _start(client)
    pid = conv["projectId"]
    conv = _run_through(client, pid, conv)
    assert conv["summary"] and len(conv["answers"]) == 5
    conv = _answer(client, pid, "scope", ["keep"]).json()
    assert [q["id"] for q in conv["questions"]] == ["scope", "goal"]
    assert list(conv["answers"]) == ["scope"] and conv["next"] == "goal" and "summary" not in conv


def test_invalid_answers_are_400(client):
    conv = _start(client)
    pid = conv["projectId"]
    r = _answer(client, pid, "scope", ["no-such-option"])
    assert r.status_code == 400 and "options" in r.json()["detail"]
    assert _answer(client, pid, "goal", ["thesis"]).status_code == 400  # not asked yet
    assert _answer(client, pid, "scope", []).status_code == 400
    assert _answer(client, pid, "scope", ["keep", "broad"]).status_code == 400
    assert _answer(client, pid, "scope", skipped=True).status_code == 400
    _answer(client, pid, "scope", ["keep"])
    _answer(client, pid, "goal", ["thesis"])
    r = _answer(client, pid, "window", other="sometime")
    assert r.status_code == 400 and "2015-2020" in r.json()["detail"]
    assert _answer(client, pid, "window", other="2030-2020").status_code == 400


def test_typed_scope_window_and_dimension(client, fake_openalex):
    conv = _start(client)
    pid = conv["projectId"]
    _answer(client, pid, "scope", other="Hallucination in summarisation")
    _answer(client, pid, "goal", ["grant"])
    conv = _answer(client, pid, "window", other="2022-2024").json()
    dims_q = conv["questions"][-1]
    conv = _answer(client, pid, "dims", dims_q["preselected"][:1], other="Retrieval stage").json()
    conv = _answer(client, pid, "exclude", skipped=True).json()
    s = conv["summary"]
    assert s["topic"] == "Hallucination in summarisation" and s["goal"] == "grant" and s["window"] == [2022, 2024]
    assert s["exclude"] == []
    ids = [d["id"] for d in s["dims"]]
    assert len(ids) == 2 and len(set(ids)) == 2 and "retrieval-stage" in ids
    assert all(len(d["values"]) >= 2 for d in s["dims"])


def test_notes_warn_about_thin_maps_and_rare_dimensions(client):
    conv = _start(client)
    pid = conv["projectId"]
    _answer(client, pid, "scope", ["keep"])
    _answer(client, pid, "goal", ["thesis"])
    conv = _answer(client, pid, "window", other="2000-2001").json()
    dims_q = conv["questions"][-1]
    conv = _answer(client, pid, "dims", [o["id"] for o in dims_q["options"]]).json()
    conv = _answer(client, pid, "exclude", skipped=True).json()
    s = conv["summary"]
    assert s["estimatedPapers"] == 0 and any("No papers match" in n for n in s["notes"])
    # the fake scope step marks "Other" as a catch-all value
    assert any("“Other” groups several cases, so it is shown on the map but not used to look for unstudied combinations." in n for n in s["notes"])
    assert any(v.get("kind") == "catchall" for d in s["dims"] for v in d["values"])
    for d in s["dims"]:
        if s["dimFill"][d["id"]] < MIN_DIM_FILL:
            assert any(f"“{d['name']}” is stated in only" in n for n in s["notes"])


def test_finish_applies_summary_and_a_build_can_start(client, db, monkeypatch):
    module = types.ModuleType("backend.pipeline.fakestage")

    async def run(ctx):
        await ctx.log("Fake stage is reading the papers.")

    module.run = run
    monkeypatch.setitem(sys.modules, "backend.pipeline.fakestage", module)
    monkeypatch.setattr(runner, "STAGES", [("fakestage", "harvest")])

    conv = _start(client)
    pid = conv["projectId"]
    assert client.post(f"/api/projects/{pid}/conversation/finish").status_code == 409
    conv = _run_through(client, pid, conv)
    s = conv["summary"]
    project = client.post(f"/api/projects/{pid}/conversation/finish").json()
    assert project["topic"] == s["topic"] and project["window"] == s["window"] and project["dims"] == s["dims"]
    assert project["status"] == "scoping"
    assert db.projects.find_one({"_id": pid})["exclude"] == s["exclude"]
    assert len(project["dims"]) >= 2
    r = client.post(f"/api/projects/{pid}/build")
    assert r.status_code == 200 and "buildId" in r.json()


def test_ownership_is_404_for_other_users(client, user_box):
    pid = _start(client)["projectId"]
    user_box["user"] = "bob"
    assert client.get(f"/api/projects/{pid}/conversation").status_code == 404
    assert _answer(client, pid, "scope", ["keep"]).status_code == 404
    assert client.post(f"/api/projects/{pid}/conversation/finish").status_code == 404


def test_topic_without_papers_creates_nothing(client, db):
    r = client.post("/api/conversations", json={"topic": "zzzz qqqq xxxx"})
    assert r.status_code == 400 and db.projects.count_documents({}) == 0


def test_request_budget(client, fake_openalex, fake_llm):
    conv = _start(client)
    pid = conv["projectId"]
    assert len(fake_openalex.queries) <= 2 + 6
    assert len([c for c in fake_llm.calls if c[0].startswith("conversation.")]) <= 3
    before = len(fake_openalex.queries)
    _answer(client, pid, "scope", ["keep"])
    _answer(client, pid, "goal", ["thesis"])
    assert len(fake_openalex.queries) - before <= 6


def test_exclusions_reach_the_screening_prompt():
    ctx, _ = make_ctx()
    batch = [{"title": "A survey of hallucination", "abstract": "We survey."}]
    assert "Not relevant" not in screen_prompt(ctx, batch)
    ctx.project["exclude"] = ["Review articles", "Benchmark-only studies"]
    prompt = screen_prompt(ctx, batch)
    assert "Not relevant" in prompt and "Review articles; Benchmark-only studies" in prompt
    assert prompt.index("Topic:") < prompt.index("Not relevant") < prompt.index("Papers:")


def test_parse_years():
    assert convo.parse_years("2015-2020") == (2015, 2020)
    assert convo.parse_years("since 2018") == (2018, convo.this_year())
    assert convo.parse_years("lately") is None


def test_two_answers_in_flight_are_handled_one_after_the_other(client, monkeypatch):
    import asyncio

    from backend.api import conversation as api

    conv = _start(client)
    pid = conv["projectId"]
    q = next(q for q in conv["questions"] if q["id"] == conv["next"])
    inflight = {"now": 0, "max": 0, "saw": []}
    real = convo.advance

    async def slow(llm, oa, state):
        inflight["now"] += 1
        inflight["max"] = max(inflight["max"], inflight["now"])
        inflight["saw"].append(sorted(state["answers"]))
        await asyncio.sleep(0.05)
        await real(llm, oa, state)
        inflight["now"] -= 1

    monkeypatch.setattr(convo, "advance", slow)
    body = api.AnswerBody(question_id=q["id"], answer={"selected": list(q.get("preselected") or [])})

    async def both():
        return await asyncio.gather(api.answer(pid, body, "alice"), api.answer(pid, body, "alice"))

    asyncio.run(both())
    assert inflight["max"] == 1
    assert get_db().projects.find_one({"_id": pid})["conversation"]["answers"].keys() >= {q["id"]}
