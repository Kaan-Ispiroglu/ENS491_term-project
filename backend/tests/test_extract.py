import asyncio

from backend.config import get_settings
from backend.llm.router import LLMRouter, get_router, set_router
from backend.pipeline import extract
from backend.pipeline.base import StageContext
from backend.sources.openalex import get_openalex
from backend.tests.fakes import FakeProvider, load_corpus

DIMS = [
    {"id": "method", "name": "Method", "values": [
        {"id": "rag", "label": "retrieval augmented generation"},
        {"id": "ft", "label": "fine-tuning"},
    ]},
    {"id": "task", "name": "Task", "values": [
        {"id": "qa", "label": "question answering"},
        {"id": "sum", "label": "summarization"},
    ]},
]

PAPER = {
    "id": "W1",
    "title": "Retrieval augmented generation for question answering",
    "abstract": "We study hallucination in open domain models. Our method reduces errors by 20 percent. "
    "However, the approach is limited to English text.",
}


def _paper(i: int, **kw):
    return {**PAPER, "id": f"W{i}", "title": f"{PAPER['title']} {i}", **kw}


def _llm(handler):
    return LLMRouter([FakeProvider({"extract": handler})])


def test_fake_handler_end_to_end_and_spans():
    papers = [_paper(i) for i in range(25)]
    res = asyncio.run(extract.extract_papers(get_router(), DIMS, papers, "hallucination"))
    assert len(res) == 25
    for p, r in zip(papers, res):
        text = extract.evidence_text(p)
        for d, ev in r["facetEvidence"].items():
            s, e = ev["span"]
            assert text[s:e] == ev["text"] and r["facets"][d]
        for c in r["claims"] + r["limitations"]:
            s, e = c["span"]
            assert text[s:e] == c["text"]
        assert set(r["facets"]) == set(r["facetEvidence"])
    assert any(r["facets"].get("method") == "rag" for r in res)
    assert any("limited to English" in r["limitations"][0]["text"] for r in res if r["limitations"])


def test_altered_quotes_are_dropped():
    papers = [_paper(i) for i in range(60)]
    res, stats = asyncio.run(extract.extract_with_stats(get_router(), DIMS, papers, "t"))
    assert stats["dropped"] > 0  # the fake alters some quotes
    assert any(not r["facets"].get("method") for r in res)
    assert any(r["facets"].get("method") for r in res)


def test_invalid_value_ids_and_bad_quotes_dropped():
    def handler(system, prompt, schema):
        return {"papers": [{
            "n": 1,
            "facets": [
                {"dim": "method", "value": "bogus", "quote": "Retrieval augmented generation for"},
                {"dim": "task", "value": "qa", "quote": "question answering"},
                {"dim": "nodim", "value": "qa", "quote": "question answering"},
            ],
            "claims": [{"text": "Our method reduces errors by 30 percent."}, {"text": "Our method reduces errors by 20 percent."}],
            "limitations": [],
        }]}

    res = asyncio.run(extract.extract_papers(_llm(handler), DIMS, [PAPER], "t"))
    assert res[0]["facets"] == {"task": "qa"}
    assert "question answering" in res[0]["facetEvidence"]["task"]["text"]  # widened to its sentence
    assert [c["text"] for c in res[0]["claims"]] == ["Our method reduces errors by 20 percent."]


def test_omitted_papers_retried_once():
    calls = []

    def handler(system, prompt, schema):
        calls.append(prompt.count("### PAPER"))
        if len(calls) == 1:
            return {"papers": [{"n": 1, "facets": [], "claims": [], "limitations": []}]}
        return {"papers": [
            {"n": k, "facets": [{"dim": "task", "value": "qa", "quote": "question answering"}], "claims": [], "limitations": []}
            for k in range(1, prompt.count("### PAPER") + 1)
        ]}

    res = asyncio.run(extract.extract_papers(_llm(handler), DIMS, [_paper(i) for i in range(3)], "t"))
    assert calls == [3, 2]
    assert res[0]["facets"] == {} and res[1]["facets"] == {"task": "qa"} and res[2]["facets"] == {"task": "qa"}


def test_failed_papers_get_empty_result():
    res = asyncio.run(extract.extract_papers(_llm(lambda *a: {"papers": []}), DIMS, [PAPER], "t"))
    assert res == [{"facets": {}, "facetEvidence": {}, "alsoFacets": {}, "alsoEvidence": {}, "claims": [], "limitations": [], "readFailed": True}]


def test_run_saves_and_emits(db):
    corpus = load_corpus()[:23]
    db.projects.insert_one({"_id": "p1", "topic": "hallucination", "dims": DIMS, "window": [2020, 2025]})
    for i, p in enumerate(corpus):
        db.papers.insert_one({**p, "_id": f"p1:{p['id']}", "projectId": "p1", "relevant": i != 0, "channels": ["A"]})
    events = []

    async def emit(kind, data):
        events.append((kind, data))

    ctx = StageContext(
        project=db.projects.find_one({"_id": "p1"}), db=db, llm=get_router(), openalex=get_openalex(),
        settings=get_settings(), emit=emit,
    )
    asyncio.run(extract.run(ctx))
    saved = list(db.papers.find({"projectId": "p1", "relevant": True}))
    assert all("extractedAt" in p and "facets" in p for p in saved)
    assert "extractedAt" not in db.papers.find_one({"_id": f"p1:{corpus[0]['id']}"})
    for p in saved:
        text = extract.evidence_text(p)
        assert set(p["facets"]) == set(p["facetEvidence"])
        for ev in p["facetEvidence"].values():
            assert text[ev["span"][0] : ev["span"][1]] == ev["text"]
    kinds = [k for k, _ in events]
    assert kinds.count("counters") == 3 and "years" in kinds and "cells" in kinds
    assert ctx.counters["mapped"] == len([p for p in saved if len(p["facets"]) >= 2])
    assert events[-1][0] == "log" and events[-1][1]["text"].startswith(f"Placed ")
    asyncio.run(extract.run(ctx))  # idempotent
