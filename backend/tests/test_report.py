"""Gap reports: only cited sentences survive and every quote is an exact substring."""

from __future__ import annotations

import asyncio

from backend.pipeline import extract as extract_mod
from backend.pipeline import report
from backend.pipeline.base import find_span
from backend.store.mongo import get_db
from backend.tests.test_tribunal import evidence_text, make_ctx, patch_extract, seed  # noqa: F401


def prepare(patch_extract):
    project = seed([])
    patch_extract({})
    db = get_db()
    for p in db.papers.find({"projectId": "p1"}):
        src = evidence_text(p)
        quote = p["abstract"][:40]
        i = src.find(quote)
        db.papers.update_one(
            {"_id": p["_id"]},
            {"$set": {
                "facetEvidence": {"method": {"text": quote, "span": [i, i + 40]}},
                "claims": [{"text": p["abstract"][41:], "span": [src.find(p["abstract"][41:]), len(src)]}],
            }},
        )
    db.gaps.update_one({"_id": "g1"}, {"$set": {"verdict": "open"}})
    return project


def test_report_quotes_are_exact_and_warrant_is_cited(patch_extract):
    project = prepare(patch_extract)
    ctx, events = make_ctx(project)
    asyncio.run(report.run(ctx))
    gap = get_db().gaps.find_one({"_id": "g1"})
    assert gap["quotes"]
    papers = {p["title"]: p for p in get_db().papers.find({"projectId": "p1"})}
    for q in gap["quotes"]:
        src = evidence_text(papers[q["paper"]])
        assert src[q["span"][0] : q["span"][1]] == q["text"]
        assert q["section"] == "Abstract"
    assert "[" not in gap["warrant"] and gap["warrant"]
    assert gap["feasibility"] == 0.7
    assert gap["study"]["metric"].startswith("The measure")
    assert any(d["text"] == "Wrote reports for 1 gap" for k, d in events if k == "log")


def test_uncited_sentences_are_dropped(patch_extract, fake_llm):
    def handler(system, prompt, schema):
        return {
            "claim": "A claim.", "question": "A question?", "feasibility": 3,
            "study": {"data": "d", "method": "m", "baseline": "b", "metric": "x"},
            "warrant": [
                {"text": "Cited sentence [1].", "cites": [1]},
                {"text": "Sentence with no citation at all.", "cites": []},
                {"text": "Sentence citing a missing source.", "cites": [99]},
                {"text": "Inline marker only [2]", "cites": []},
            ],
        }

    fake_llm.overrides["report.write"] = handler
    project = prepare(patch_extract)
    ctx, _ = make_ctx(project)
    asyncio.run(report.run(ctx))
    gap = get_db().gaps.find_one({"_id": "g1"})
    assert gap["warrant"] == "Cited sentence. Inline marker only"
    assert len(gap["quotes"]) == 2
    assert gap["feasibility"] == 1.0


def test_no_citation_keeps_the_existing_text(patch_extract, fake_llm):
    fake_llm.overrides["report.write"] = lambda s, p, sc: {
        "claim": "New claim.", "question": "q?", "feasibility": 0.5,
        "study": {"data": "d", "method": "m", "baseline": "b", "metric": "x"},
        "warrant": [{"text": "Nothing cited.", "cites": []}],
    }
    project = prepare(patch_extract)
    ctx, _ = make_ctx(project)
    asyncio.run(report.run(ctx))
    gap = get_db().gaps.find_one({"_id": "g1"})
    assert gap["warrant"] == "w" and gap["claim"] == "c" and gap["quotes"] == []


def test_final_quotes_drop_text_not_in_source(monkeypatch):
    p = {"title": "T", "abstract": "A real sentence in the abstract.", "authors": "Okafor", "year": 2023}
    monkeypatch.setattr(extract_mod, "evidence_text", evidence_text, raising=False)
    ev = [
        {"paper": p, "text": "A real sentence in the abstract", "span": (0, 0)},
        {"paper": p, "text": "A sentence that was never written", "span": (0, 0)},
    ]
    quotes = report.final_quotes(ev, [1, 2])
    assert [q["text"] for q in quotes] == ["A real sentence in the abstract"]
    assert find_span(evidence_text(p), quotes[0]["text"]) == tuple(quotes[0]["span"])
