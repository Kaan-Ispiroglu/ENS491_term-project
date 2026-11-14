"""Prior-work check: verdicts come from facet matching; the model only words them."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from backend.config import get_settings
from backend.llm.router import get_router
from backend.pipeline import extract as extract_mod
from backend.pipeline import tribunal
from backend.pipeline.base import StageContext
from backend.sources.openalex import get_openalex, set_openalex
from backend.store.mongo import get_db
from backend.tests.fakes import FakeOpenAlex

DIMS = [
    {"id": "method", "name": "Method", "values": [{"id": "rag", "label": "retrieval augmentation"}, {"id": "rl", "label": "reinforcement learning"}]},
    {"id": "task", "name": "Task", "values": [{"id": "summ", "label": "summarization"}, {"id": "qa", "label": "question answering"}]},
]


def paper(wid: str, title: str, abstract: str, year: int = 2023, citations: int = 10, date: str | None = None) -> dict[str, Any]:
    return {
        "id": wid, "doi": f"10.1/{wid.lower()}", "title": title, "abstract": abstract, "year": year,
        "publicationDate": date or f"{year}-03-01", "venue": "", "authorList": ["Ann Okafor"], "authors": "Okafor",
        "citations": citations, "openAccess": True, "referencedWorks": [], "type": "article",
    }


def evidence_text(p: dict[str, Any]) -> str:
    return p["title"] + "\n" + p["abstract"]


def fake_extract(table: dict[str, dict[str, str]]):
    """extract_papers stand-in: facets per work id, each with a quote taken from the abstract."""

    async def extract_papers(llm, dims, papers, topic):
        out = []
        for p in papers:
            facets = table.get(p["id"], {})
            ev = {}
            for d, v in facets.items():
                label = next(x["label"] for dm in dims if dm["id"] == d for x in dm["values"] if x["id"] == v)
                i = p["abstract"].lower().find(label.split()[0].lower())
                if i >= 0:
                    start = len(p["title"]) + 1 + i
                    ev[d] = {"text": p["abstract"][i : i + 30], "span": [start, start + 30]}
            out.append({"facets": facets, "facetEvidence": ev, "claims": [], "limitations": []})
        return out

    return extract_papers


def second_look(system: str, prompt: str, schema: dict | None) -> dict:
    """Test answers for the second look: the value's label followed by "-style" is only a mention."""
    import re

    head, *blocks = prompt.split("### PAPER ")
    label = re.search(r"^VALUE: (.*)$", head, re.M).group(1).lower()
    out = []
    for block in blocks:
        n, rest = block.split("\n", 1)
        abstract = rest.partition("\nABSTRACT: ")[2].strip()
        low = abstract.lower()
        if label + "-style" in low:
            out.append({"n": int(n), "answer": "mentions", "quote": abstract})
        elif label in low:
            out.append({"n": int(n), "answer": "does", "quote": abstract})
        else:
            out.append({"n": int(n), "answer": "no", "quote": ""})
    return {"papers": out}


def all_relevant(system: str, prompt: str, schema: dict | None) -> dict:
    import re

    return {"results": [{"id": int(i), "relevant": True, "why": "on topic"} for i in re.findall(r"^\[(\d+)\] ", prompt, re.M)]}


@pytest.fixture
def patch_extract(monkeypatch, fake_llm):
    fake_llm.overrides.setdefault("recheck.value", second_look)
    fake_llm.overrides.setdefault("screen.batch", all_relevant)

    def apply(table):
        monkeypatch.setattr(extract_mod, "extract_papers", fake_extract(table), raising=False)
        monkeypatch.setattr(extract_mod, "evidence_text", evidence_text, raising=False)

    return apply


def seed(corpus: list[dict[str, Any]]) -> dict[str, Any]:
    db = get_db()
    set_openalex(FakeOpenAlex(corpus))
    project = {
        "_id": "p1", "userId": "u", "topic": "language model summarization", "goal": "thesis", "window": [2020, 2024],
        "status": "ready", "dims": DIMS, "implausible": [], "createdOn": "2024-01-01", "builtOn": "2024-01-01",
        "coverage": 0.8, "seed": 1, "demo": False, "sinceLastVisit": [],
    }
    db.projects.insert_one(project)
    map_papers = [
        ("W100", "rag", "qa", 90), ("W101", "rag", "qa", 50), ("W102", "rl", "summ", 70), ("W103", "rl", "summ", 20),
    ]
    for wid, m, t, c in map_papers:
        p = paper(wid, f"Map paper {wid}", f"We apply {DIMS[0]['values'][0 if m == 'rag' else 1]['label']} to {DIMS[1]['values'][0 if t == 'summ' else 1]['label']} tasks in a new setting.", citations=c)
        db.papers.insert_one({**p, "_id": f"p1:{wid}", "projectId": "p1", "relevant": True, "facets": {"method": m, "task": t}, "facetEvidence": {}, "claims": [], "limitations": []})
    db.gaps.insert_one({
        "_id": "g1", "projectId": "p1", "id": "g1", "kind": "empty-cell", "title": "retrieval augmentation × summarization",
        "claim": "c", "cell": {"method": "rag", "task": "summ"}, "verdict": "unverified", "detectorScore": 0.8, "feasibility": 0.5,
        "grounds": ["Row has 2 papers."], "warrant": "w", "quotes": [], "question": "q", "study": {"data": "d", "method": "m", "baseline": "b", "metric": "x"},
        "detectedOn": "2024-01-01", "rank": 0.3, "watched": True, "dismissed": None,
    })
    return project


def make_ctx(project: dict[str, Any]) -> tuple[StageContext, list[tuple[str, dict]]]:
    events: list[tuple[str, dict]] = []

    async def emit(kind, data):
        events.append((kind, data))

    ctx = StageContext(project=project, db=get_db(), llm=get_router(), openalex=get_openalex(), settings=get_settings(), emit=emit)
    return ctx, events


ABS_CLOSE = "Retrieval augmentation helps summarization of long documents with grounded sources."
ABS_PARTIAL = "Retrieval augmentation for summarization-style outputs is studied here without a task label."
ABS_OTHER = "Reinforcement learning for question answering agents."


def run_stage(corpus, table, patch_extract):
    project = seed(corpus)
    patch_extract(table)
    ctx, events = make_ctx(project)
    asyncio.run(tribunal.run(ctx))
    return get_db().gaps.find_one({"_id": "g1"}), events


def test_closes(patch_extract):
    corpus = [paper("W1", "Grounded summarization", ABS_CLOSE, 2019)]
    gap, events = run_stage(corpus, {"W1": {"method": "rag", "task": "summ"}}, patch_extract)
    assert gap["verdict"] == "closed"
    assert gap["pOpenOverride"] == 0.03
    assert gap["closedBy"]["paper"] == "Grounded summarization"
    assert gap["closedBy"]["year"] == 2019
    assert gap["tribunal"]["candidates"][0]["match"] == "closes"
    assert get_db().candidates.find_one({"_id": "p1:W1"})["gapIds"] == ["g1"]
    texts = [d["text"] for k, d in events if k == "log"]
    assert any("already studied by Okafor (2019)" in t for t in texts)
    assert events[-1][1]["checked"] == 1
    assert gap["rank"] < 0.1


def test_partial(patch_extract):
    corpus = [paper("W2", "Retrieval for summaries", ABS_PARTIAL)]
    gap, events = run_stage(corpus, {"W2": {"method": "rag"}}, patch_extract)
    assert gap["verdict"] == "partial"
    assert gap["rebuttal"]["paper"] == "Retrieval for summaries"
    assert "closedBy" not in gap and "pOpenOverride" not in gap
    assert any("partly open" in d["text"] for k, d in events if k == "log")


def test_open(patch_extract):
    corpus = [paper("W3", "RL agents for retrieval augmentation summarization", ABS_OTHER)]
    gap, events = run_stage(corpus, {"W3": {"method": "rl", "task": "qa"}}, patch_extract)
    assert gap["verdict"] == "open"
    assert "rebuttal" not in gap
    assert gap["tribunal"]["candidates"][0]["match"] == "none"
    assert gap["tribunal"]["queries"]
    assert any("still open" in d["text"] for k, d in events if k == "log")


def test_map_papers_and_dismissed_are_skipped(patch_extract):
    project = seed([paper("W100", "Map paper W100", ABS_CLOSE)])
    get_db().gaps.update_one({"_id": "g1"}, {"$set": {"dismissed": "outside my scope"}})
    patch_extract({})
    ctx, _ = make_ctx(project)
    asyncio.run(tribunal.run(ctx))
    assert "tribunal" not in get_db().gaps.find_one({"_id": "g1"})


def test_match_cell_needs_quoted_evidence_for_both_values():
    cell = {"method": "rag", "task": "summ"}
    p = paper("W9", "t", "About summarization only.")
    # A word in the text is not evidence: without a second look, one value alone matches nothing.
    assert tribunal.match_cell(p, {"method": "rag"}, cell, DIMS) == "none"
    assert tribunal.match_cell(p, {"method": "rag", "task": "summ"}, cell, DIMS) == "closes"
    mention = {"task": {"value": "summ", "answer": "mentions", "text": "About summarization only.", "span": [2, 27]}}
    does = {"task": {"value": "summ", "answer": "does", "text": "About summarization only.", "span": [2, 27]}}
    assert tribunal.match_cell(p, {"method": "rag"}, cell, DIMS, mention) == "partial"
    assert tribunal.match_cell(p, {"method": "rag"}, cell, DIMS, does) == "closes"
    # The single assigned value differs, but the paper also does the gap's value.
    assert tribunal.match_cell(p, {"method": "rag", "task": "qa"}, cell, DIMS, does) == "closes"
    assert tribunal.match_cell(p, {"method": "rl"}, cell, DIMS, does) == "none"


def test_second_look_closes_a_gap_the_extraction_left_half_matched(patch_extract):
    """METHOD_REVIEW finding 3: a paper that states both ideas but got only one value assigned."""
    corpus = [paper("W4", "Retrieval for long documents", ABS_CLOSE)]
    gap, _ = run_stage(corpus, {"W4": {"method": "rag"}}, patch_extract)
    assert gap["verdict"] == "closed"
    cand = gap["tribunal"]["candidates"][0]
    assert cand["match"] == "closes" and cand["also"]["task"]["value"] == "summ"
    quote = cand["also"]["task"]["text"]
    assert quote in "Retrieval for long documents\n" + ABS_CLOSE


def test_second_look_without_an_exact_quote_does_not_count(patch_extract, fake_llm):
    fake_llm.overrides["recheck.value"] = lambda s, p, sc: {
        "papers": [{"n": 1, "answer": "does", "quote": "This paper studies summarization in depth."}]
    }
    corpus = [paper("W4", "Retrieval for long documents", ABS_CLOSE)]
    gap, _ = run_stage(corpus, {"W4": {"method": "rag"}}, patch_extract)
    assert gap["verdict"] == "open"


def test_off_topic_candidate_cannot_close_a_gap(patch_extract, fake_llm):
    """METHOD_REVIEW finding 5: candidates pass the same relevance check as the map's papers."""
    fake_llm.overrides["screen.batch"] = lambda s, p, sc: {"results": [{"id": 0, "relevant": False, "why": "another topic"}]}
    corpus = [paper("W1", "Grounded summarization", ABS_CLOSE)]
    gap, _ = run_stage(corpus, {"W1": {"method": "rag", "task": "summ"}}, patch_extract)
    assert gap["verdict"] == "open" and gap["tribunal"]["candidates"] == []


def test_candidates_ranked_by_search_position_not_label_words():
    a = paper("WA", "Model model model", "retrieval augmentation summarization retrieval augmentation summarization.", citations=900)
    b = paper("WB", "Dense passages for abstractive digests", "We condense documents using fetched passages.", citations=1)
    labels = ["retrieval augmentation", "summarization"]
    assert tribunal.rank_candidates([a, b], labels, "x", set())[0]["id"] == "WA"  # words only
    ranked = tribunal.rank_candidates([a, b], labels, "x", set(), lists=[[b], [b, a]])
    assert [p["id"] for p in ranked] == ["WB", "WA"]


def test_explanation_cannot_change_the_verdict(patch_extract, fake_llm):
    fake_llm.overrides["tribunal.explain"] = lambda s, p, sc: {"text": "Nobody has studied this, so the gap is open."}
    corpus = [paper("W1", "Grounded summarization", ABS_CLOSE)]
    gap, _ = run_stage(corpus, {"W1": {"method": "rag", "task": "summ"}}, patch_extract)
    assert gap["verdict"] == "closed"
    assert gap["closedBy"]["why"] == "Nobody has studied this, so the gap is open."


def test_explanation_failure_falls_back_to_template(patch_extract, fake_llm):
    def boom(s, p, sc):
        raise RuntimeError("down")

    fake_llm.overrides["tribunal.explain"] = boom
    corpus = [paper("W1", "Grounded summarization", ABS_CLOSE)]
    gap, _ = run_stage(corpus, {"W1": {"method": "rag", "task": "summ"}}, patch_extract)
    assert gap["verdict"] == "closed"
    assert "Okafor (2023) study retrieval augmentation together with summarization" in gap["closedBy"]["why"]


def test_challenge_closes_gap(patch_extract):
    project = seed([paper("W7", "A late summarization paper", ABS_CLOSE, 2024)])
    patch_extract({"W7": {"method": "rag", "task": "summ"}})
    gap = get_db().gaps.find_one({"_id": "g1"})
    res = asyncio.run(tribunal.check_challenge(project, gap, "10.1/w7"))
    assert res["outcome"] == "closes"
    assert res["priorWork"]["paper"] == "A late summarization paper"
    g = get_db().gaps.find_one({"_id": "g1"})
    assert g["verdict"] == "closed" and g["closedBy"]["year"] == 2024 and g["pOpenOverride"] == 0.03
    ch = get_db().challenges.find_one({"_id": "g1"})
    assert ch["state"] == "done" and ch["doi"] == "10.1/w7" and ch["outcome"]


def test_challenge_partial_unrelated_and_missing(patch_extract):
    project = seed([paper("W8", "Partial", ABS_PARTIAL), paper("W9", "Other", ABS_OTHER)])
    patch_extract({"W8": {"method": "rag"}, "W9": {"method": "rl", "task": "qa"}})
    gap = get_db().gaps.find_one({"_id": "g1"})
    assert asyncio.run(tribunal.check_challenge(project, gap, "10.1/w8"))["outcome"] == "partial"
    assert asyncio.run(tribunal.check_challenge(project, gap, "10.1/w9"))["outcome"] == "unrelated"
    assert asyncio.run(tribunal.check_challenge(project, gap, "10.1/nope"))["outcome"] == "not-found"
    assert get_db().gaps.find_one({"_id": "g1"})["verdict"] == "unverified"


def test_set_aside_gap_is_not_checked(patch_extract):
    corpus = [paper("W1", "Grounded summarization", ABS_CLOSE, 2019)]
    project = seed(corpus)
    get_db().gaps.update_one({"_id": "g1"}, {"$set": {"setAside": "implausible"}})
    patch_extract({"W1": {"method": "rag", "task": "summ"}})
    ctx, _ = make_ctx(project)
    asyncio.run(tribunal.run(ctx))
    gap = get_db().gaps.find_one({"_id": "g1"})
    assert gap["verdict"] == "unverified" and "tribunal" not in gap
