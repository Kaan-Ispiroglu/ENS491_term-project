import asyncio

from backend.llm.router import LLMRouter, get_router
from backend.pipeline import harvest, screen
from backend.pipeline.base import tokens
from backend.tests.fakes import FakeProvider
from backend.tests.fake_handlers import screen as fake_screen
from backend.tests.helpers import make_ctx


def test_screen_marks_relevance():
    ctx, events = make_ctx()
    asyncio.run(harvest.run(ctx))
    asyncio.run(screen.run(ctx))
    papers = ctx.papers()
    assert all(isinstance(p["relevant"], bool) and p["relevanceWhy"] for p in papers)
    assert any(p["relevant"] for p in papers)
    last = [d["text"] for k, d in events if k == "log"][-1]
    assert last == f"{sum(p['relevant'] for p in papers)} of {len(papers)} papers are about your topic"
    for p in papers:
        if p["relevant"]:
            assert {"hallucination", "llm"} <= tokens(p["title"] + " " + p["abstract"])


def test_screen_handles_omitted_ids():
    calls = []

    def flaky(system, prompt, schema):
        out = fake_screen.handle(system, prompt, schema)
        calls.append(len(out["results"]))
        if len(calls) == 1:  # first full batch omits W1 and W2
            out["results"] = [r for r in out["results"] if r["id"] not in (1, 2)]
        if len(calls) == 2:  # retry batch is [W1, W2]; W1 is omitted again
            out["results"] = [r for r in out["results"] if r["id"] != 0]
        return out

    ctx, _ = make_ctx()
    ctx.llm = LLMRouter([FakeProvider({"screen": flaky})], use_cache=False)
    for i in range(5):
        ctx.db.papers.insert_one(
            {"_id": f"p1:W{i}", "projectId": "p1", "id": f"W{i}", "title": "LLM hallucination", "abstract": "hallucination in an LLM", "relevant": None}
        )
    asyncio.run(screen.run(ctx))
    by_id = {p["id"]: p for p in ctx.papers()}
    assert len(calls) == 2
    assert by_id["W2"]["relevant"] is True
    assert by_id["W1"]["relevant"] is False and by_id["W1"]["relevanceWhy"] == "not screened"
