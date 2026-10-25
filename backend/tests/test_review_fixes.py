"""Regression tests for defects found in the backend correctness review."""

from __future__ import annotations

import asyncio

import pytest

from backend.llm.router import LLMError
from backend.pipeline import detect, report, screen, tribunal, watch
from backend.pipeline import extract as extract_mod
from backend.pipeline.base import StageContext
from backend.sources.openalex import OpenAlexError, set_openalex
from backend.store.mongo import get_db
from backend.tests.fakes import FakeOpenAlex
from backend.tests.test_tribunal import (
    ABS_CLOSE,
    DIMS,
    make_ctx,
    paper,
    patch_extract,  # noqa: F401  (fixture)
    run_stage,
    seed,
)

JARGON = ("partial", "classified", "verdict", "tribunal", "dossier", "facet")


def test_challenge_keeps_owner_so_the_result_can_be_read(patch_extract):
    project = seed([paper("W7", "A late summarization paper", ABS_CLOSE, 2024)])
    patch_extract({"W7": {"method": "rag", "task": "summ"}})
    db = get_db()
    db.challenges.insert_one({"_id": "g1", "projectId": "p1", "userId": "u", "doi": "10.1/w7", "state": "checking"})
    asyncio.run(tribunal.check_challenge(project, db.gaps.find_one({"_id": "g1"}), "10.1/w7"))
    doc = db.challenges.find_one({"_id": "g1", "userId": "u"})
    assert doc is not None and doc["state"] == "done" and doc["outcome"]


def test_explain_prompt_is_plain_and_jargon_answers_fall_back(fake_llm):
    seen: list[str] = []

    def answer(system, prompt, schema):
        seen.append(system + prompt)
        return {"text": "The paper is classified as partial because it misses the task."}

    fake_llm.overrides["tribunal.explain"] = answer
    from backend.llm.router import get_router

    p = paper("W1", "Title", "Abstract text here.")
    facts = [("Method", "retrieval augmentation", "Retrieval augmentation helps")]
    labels = ["retrieval augmentation", "summarization"]
    text = asyncio.run(tribunal.explain(get_router(), "partial", p, facts, labels))
    assert not any(w in text.lower() for w in JARGON)
    assert "Okafor (2023)" in text
    sent = seen[0].lower()
    assert "verdict:" not in sent and "relation:" in sent


def test_partial_wording_never_uses_internal_words(patch_extract):
    corpus = [paper("W1", "Summarization-style", "Retrieval augmentation for summarization-style outputs is studied here.")]
    gap, _ = run_stage(corpus, {"W1": {"method": "rag"}}, patch_extract)
    assert gap["verdict"] == "partial"
    assert not any(w in gap["rebuttal"]["why"].lower() for w in JARGON)


def test_extract_papers_raises_when_every_call_fails(fake_llm):
    def boom(s, p, sc):
        raise RuntimeError("down")

    fake_llm.overrides["extract.batch"] = boom
    from backend.llm.router import LLMRouter

    router = LLMRouter([fake_llm], use_cache=False)

    async def go():
        import backend.llm.router as r

        orig = asyncio.sleep
        r.asyncio.sleep = lambda *_: orig(0)  # no waiting between retry rounds
        try:
            return await extract_mod.extract_papers(router, DIMS, [paper("W1", "T", "Some abstract text here.")], "t")
        finally:
            r.asyncio.sleep = orig

    with pytest.raises(LLMError):
        asyncio.run(go())


def test_gap_stays_unchecked_when_models_fail(patch_extract, monkeypatch):
    project = seed([paper("W1", "Grounded summarization", ABS_CLOSE)])

    async def broken(llm, dims, papers, topic):
        raise LLMError("extract: all providers failed")

    monkeypatch.setattr(extract_mod, "extract_papers", broken, raising=False)
    ctx, events = make_ctx(project)
    asyncio.run(tribunal.run(ctx))
    assert get_db().gaps.find_one({"_id": "g1"})["verdict"] == "unverified"
    assert any("stays unchecked" in e[1].get("text", "") for e in events)


def test_gap_stays_unchecked_when_paper_search_is_down(patch_extract):
    class Down(FakeOpenAlex):
        async def search(self, *a, **k):
            raise OpenAlexError("OpenAlex daily budget used up")

        async def cited_by(self, *a, **k):
            raise OpenAlexError("OpenAlex daily budget used up")

    project = seed([paper("W1", "Grounded summarization", ABS_CLOSE)])
    set_openalex(Down([]))
    patch_extract({})
    ctx, events = make_ctx(project)
    ctx.openalex = Down([])
    asyncio.run(tribunal.run(ctx))
    assert get_db().gaps.find_one({"_id": "g1"})["verdict"] == "unverified"


def test_dismissed_gap_with_empty_reason_is_skipped(patch_extract):
    project = seed([paper("W1", "Grounded summarization", ABS_CLOSE)])
    patch_extract({"W1": {"method": "rag", "task": "summ"}})
    get_db().gaps.update_one({"_id": "g1"}, {"$set": {"dismissed": "", "verdict": "open"}})
    ctx, _ = make_ctx(project)
    asyncio.run(tribunal.run(ctx))
    assert get_db().gaps.find_one({"_id": "g1"})["verdict"] == "open"  # not rechecked
    asyncio.run(report.run(ctx))
    assert "report" not in get_db().gaps.find_one({"_id": "g1"})


def test_watch_does_not_advance_when_every_search_fails(monkeypatch):
    class Down(FakeOpenAlex):
        async def search(self, *a, **k):
            raise OpenAlexError("down")

    project = seed([])
    set_openalex(Down([]))
    db = get_db()
    gap = db.gaps.find_one({"_id": "g1"})
    with pytest.raises(RuntimeError):
        asyncio.run(watch.check_gap(db, project, gap))
    assert "watch" not in db.gaps.find_one({"_id": "g1"})


def test_persistent_quote_span_and_section_are_consistent():
    p = {"id": "W1", "title": "Short title here", "abstract": "We study things. Our method cannot handle long inputs well.", "year": 2022}
    text = p["title"] + "\n" + p["abstract"]
    lim = "Our method cannot handle long inputs well."
    s = text.index(lim)
    q = detect._verified_quote(p, {"text": lim, "span": [0, 5]})  # wrong span: re-found by exact search
    assert q and q["span"] == (s, s + len(lim)) and text[q["span"][0] : q["span"][1]] == lim


def test_no_relevant_papers_finishes_with_an_empty_map(fake_llm):
    project = seed([])
    db = get_db()
    db.gaps.delete_many({})
    db.papers.update_many({}, {"$set": {"relevant": None, "facets": {}}})
    fake_llm.overrides["screen.batch"] = lambda s, p, sc: {
        "results": [{"id": i, "relevant": False, "why": "off topic"} for i in range(20)]
    }
    ctx, events = make_ctx(project)
    import importlib

    for name in ("screen", "extract", "coverage", "detect", "tribunal", "confidence", "report"):
        asyncio.run(importlib.import_module(f"backend.pipeline.{name}").run(ctx))
    logs = [e[1]["text"] for e in events if e[0] == "log"]
    assert any("None of the papers" in t for t in logs)
    assert db.gaps.count_documents({}) == 0
    assert db.projects.find_one({"_id": "p1"})["coverage"] == 0
