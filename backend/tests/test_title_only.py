"""Papers without an abstract, placed from their titles (docs/IMPLEMENTATION_SPEC.md P5)."""

import asyncio
import math
from datetime import date

from backend.config import get_settings
from backend.llm.router import get_router
from backend.pipeline import coverage, detect, extract, harvest, report, screen, tribunal
from backend.pipeline.base import StageContext
from backend.sources.openalex import get_openalex
from backend.sources.crossref import Crossref, set_crossref
from backend.sources.semantic_scholar import SemanticScholar, set_semantic_scholar
from backend.store import views
from backend.tests.helpers import make_ctx
from backend.tests.test_harvest import FakeCrossref
from backend.tests.test_screen import ScriptedWorks, _cl, _seed, _work
from eval import backtest

TWO = "Prompting for question answering in LLM hallucination detection"  # states two values
ONE = "Prompting methods for LLM hallucination detection"  # states one value
NONE = "LLM hallucination detection: a survey of open problems"


def _bare(pid, title, citations=0, doi="10.1/x", channels=("A",)):
    return {"id": pid, "title": title, "authors": "A", "authorList": [], "year": 2023, "publicationDate": "2023-02-01",
            "venue": "", "citations": citations, "openAccess": False, "doi": doi, "abstract": "", "referencedWorks": []}


def _store(ctx, pid, title, **extra):
    doc = harvest.paper_doc("p1", _bare(pid, title), "A", "q", title_only=True)
    doc.update(extra)
    ctx.db.papers.update_one({"_id": doc["_id"]}, {"$set": doc}, upsert=True)
    return doc


# ---- harvest ----------------------------------------------------------------------------


def test_harvest_keeps_most_cited_abstractless_results_as_title_only(monkeypatch):
    monkeypatch.setenv("TITLE_ONLY_MAX", "2")
    ctx, events = make_ctx()
    h = harvest.Harvest(ctx)
    for pid, cites, doi in (("T1", 5, "10.1/a"), ("T2", 50, ""), ("T3", 20, "10.1/c"), ("T4", 1, "10.1/d")):
        h.add(_bare(pid, f"Title {pid} about hallucination", cites, doi), "A", "q1")
    h.add(_bare("T3", "Title T3 about hallucination", 20, "10.1/c"), "B", "q2")
    assert h.keep_title_only() == 2
    assert set(h.papers) == {"T2", "T3"}  # most cited first, with or without a DOI
    d = h.papers["T3"]
    assert d["abstract"] == "" and d["abstractSource"] == "none" and d["titleOnly"] is True
    assert d["channels"] == ["A", "B"] and d["queries"] == ["q1", "q2"] and d["relevant"] is None


def test_a_later_abstract_replaces_the_title_only_candidate():
    ctx, _ = make_ctx()
    h = harvest.Harvest(ctx)
    h.add(_bare("T1", "Title T1 about hallucination", 5, ""), "A", "q")
    h.add({**_bare("T1", "Title T1 about hallucination", 5, ""), "abstract": "An abstract. " * 30}, "B", "q")
    assert h.keep_title_only() == 0 and "titleOnly" not in h.papers["T1"] and h.papers["T1"]["abstract"]


def test_harvest_run_logs_and_stores_title_only(fake_openalex):
    set_crossref(FakeCrossref())
    set_semantic_scholar(SemanticScholar(api_key="", use_cache=False))
    fake_openalex.corpus[0]["abstract"] = ""
    gone = fake_openalex.corpus[0]["id"]
    ctx, events = make_ctx()
    asyncio.run(harvest.run(ctx))
    doc = ctx.db.papers.find_one({"id": gone})
    assert doc["titleOnly"] is True and doc["abstract"] == ""
    logs = [d["text"] for k, d in events if k == "log"]
    assert any(t.startswith("Kept 1 frequently cited papers that have no abstract; they will be placed from their titles") for t in logs)
    n = ctx.db.papers.count_documents({"projectId": "p1", "titleOnly": {"$ne": True}})
    assert f"Collected {n} papers with abstracts" in logs


# ---- prompts ----------------------------------------------------------------------------


def test_prompts_do_not_print_an_empty_abstract():
    ctx, _ = make_ctx()
    assert "(no abstract available)" in screen._prompt(ctx, [_store(ctx, "T1", TWO)])
    assert "ABSTRACT: (no abstract available)" in extract._prompt(ctx.dims, [_store(ctx, "T1", TWO)], "t")


# ---- screen + extract -------------------------------------------------------------------


def test_title_stating_two_values_lands_on_the_map_with_title_quotes():
    ctx, _ = make_ctx()
    _store(ctx, "T2v", TWO)
    asyncio.run(screen.run(ctx))
    asyncio.run(extract.run(ctx))
    p = ctx.db.papers.find_one({"id": "T2v"})
    assert p["relevant"] is True and set(p["facets"]) == {"method", "task"}
    text = extract.evidence_text(p)
    assert text == TWO + "\n"
    for ev in p["facetEvidence"].values():
        assert text[ev["span"][0] : ev["span"][1]] == ev["text"] and ev["text"] in TWO
    assert p["claims"] == [] and p["limitations"] == []
    assert [x["id"] for x in ctx.mapped_papers()] == ["T2v"]


def test_title_stating_one_value_is_not_relevant_with_the_reason():
    ctx, events = make_ctx()
    _store(ctx, "T1v", ONE)
    _store(ctx, "T0v", NONE)
    asyncio.run(screen.run(ctx))
    asyncio.run(extract.run(ctx))
    for pid in ("T1v", "T0v"):
        p = ctx.db.papers.find_one({"id": pid})
        assert p["relevant"] is False and p["relevanceWhy"] == "title only, not enough to place"
    assert ctx.mapped_papers() == []
    logs = [d["text"] for k, d in events if k == "log"]
    assert "0 papers without an abstract were placed from their titles; 2 more were left out because the title did not say enough" in logs


def test_abstract_papers_are_unchanged_by_the_title_rule():
    ctx, _ = make_ctx()
    ctx.db.papers.insert_one({"_id": "p1:A1", "projectId": "p1", "id": "A1", "title": ONE, "relevant": True,
                              "abstract": "We evaluate it. However, the evaluation is limited to one dataset."})
    asyncio.run(extract.run(ctx))
    p = ctx.db.papers.find_one({"id": "A1"})
    assert p["relevant"] is True and set(p["facets"]) == {"method"} and p["limitations"]


# ---- detect, coverage -------------------------------------------------------------------


def _paper(i, facets, **extra):
    return {"id": f"P{i}", "year": 2023, "citations": i, "facets": facets, **extra}


def test_title_only_papers_do_not_change_the_fill_share():
    ctx, _ = make_ctx()
    base = [_paper(i, {"method": "prompting"}) for i in range(4)] + [_paper(i, {"method": "prompting", "task": "qa"}) for i in range(4, 8)]
    titles = [_paper(100 + i, {"method": "prompting", "task": "qa"}, titleOnly=True) for i in range(8)]
    assert detect.split_by_fill(base + titles, ctx.dims) == detect.split_by_fill(base, ctx.dims)
    only_titles = detect.split_by_fill(titles, ctx.dims)
    assert only_titles[0] == [] and all(share == 0.0 for _, share in only_titles[1])  # nothing to base a share on


def test_title_only_papers_count_toward_cells_but_are_not_reread(monkeypatch):
    ctx, _ = make_ctx()
    asked = []

    async def spy(llm, dims, d, v, papers, topic):
        asked.extend(p["id"] for p in papers)
        return [None] * len(papers)

    monkeypatch.setattr(detect, "ask_value", spy)
    cell = {"dimA": "method", "valA": "prompting", "dimB": "task", "valB": "qa", "score": 1.0}
    papers = [_paper(1, {"method": "prompting"}), _paper(2, {"method": "prompting"}, titleOnly=True),
              _paper(3, {"task": "qa"}, titleOnly=True), _paper(4, {"task": "qa"})]
    asyncio.run(detect.reread_cells(ctx, [dict(cell)], papers, {}))
    assert sorted(asked) == ["P1", "P4"]
    # They do count as evidence that a combination has been studied.
    rest = [_paper(i, {"method": m, "task": t}) for i, (m, t) in enumerate(
        [(m, t) for m in ("prompting", "retrieval", "decoding") for t in ("qa", "summarisation", "dialogue")
         if (m, t) != ("prompting", "qa")] * 2, 10)]
    zero = lambda ps: {(c["valA"], c["valB"]) for c in detect.find_cells(ps, ctx.dims, 2023, [])}  # noqa: E731
    assert ("prompting", "qa") in zero(rest)
    assert ("prompting", "qa") not in zero(rest + [_paper(5, {"method": "prompting", "task": "qa"}, titleOnly=True)])


def test_coverage_ignores_title_only_papers(db, monkeypatch, tmp_path):
    monkeypatch.setattr(coverage, "ACCURACY_FILE", tmp_path / "none.json")
    db.projects.insert_one({"_id": "p1", "topic": "t", "dims": [], "window": [2020, 2024],
                            "citationList": {"k": 3, "listed": 30, "listedRelevant": 25, "foundBySearch": 10, "titleOnly": 5}})
    for i in range(10):
        db.papers.insert_one({"_id": f"p1:{i}", "projectId": "p1", "relevant": True, "citations": i,
                              "channels": ["A"] * (i < 7) + ["B"] * (i >= 4)})
    for i in range(10, 16):  # found by both searches, but placed from their titles
        db.papers.insert_one({"_id": f"p1:{i}", "projectId": "p1", "relevant": True, "titleOnly": True,
                              "citations": 99, "channels": ["A", "B"]})

    async def emit(kind, data):
        pass

    ctx = StageContext(project=db.projects.find_one({"_id": "p1"}), db=db, llm=get_router(), openalex=get_openalex(),
                       settings=get_settings(), emit=emit)
    asyncio.run(coverage.run(ctx))
    d = db.projects.find_one({"_id": "p1"})["coverageDetail"]
    assert (d["a"], d["b"], d["both"]) == (7, 6, 3) and d["recall"] == 10 / 25


# ---- citation list ----------------------------------------------------------------------


def test_citation_list_keeps_abstractless_works_as_title_only_within_the_cap(monkeypatch):
    monkeypatch.setenv("TITLE_ONLY_MAX", "1")
    ctx, events = make_ctx()
    ctx.openalex = ScriptedWorks([_work("OK"), _work("B1", abstract=""), _work("B2", abstract="")])
    _seed(ctx, 3, [["OK", "B1", "B2"]] * 3)
    asyncio.run(screen.add_cited_works(ctx))
    kept = ctx.db.papers.find_one({"_id": "p1:B1"})
    assert kept["titleOnly"] is True and kept["abstract"] == "" and kept["channels"] == ["C"] and kept["relevant"] is True
    assert ctx.db.papers.find_one({"_id": "p1:B2"}) is None
    cl = _cl(ctx)
    # Recall figures refer to papers with abstracts; the list itself counts all three.
    assert cl["listed"] == 3 and cl["listedRelevant"] == 1 and cl["foundBySearch"] == 0
    assert cl["added"] == 1 and cl["addedRelevant"] == 1 and cl["noAbstract"] == 1 and cl["titleOnly"] == 1
    first = cl
    asyncio.run(screen.add_cited_works(ctx))  # a resumed build gives the same list and no new rows
    assert _cl(ctx) == first and ctx.db.papers.count_documents({"projectId": "p1"}) == 5
    logs = [d["text"] for k, d in events if k == "log"]
    assert "1 frequently cited papers have no abstract available and could not be read" in logs


def test_title_only_papers_do_not_cite_into_the_citation_list():
    ctx, _ = make_ctx()
    ctx.openalex = ScriptedWorks([_work("X1")])
    _seed(ctx, 3, [["X1"]] * 3)
    for i in range(5):
        _store(ctx, f"T{i}", TWO, relevant=True, referencedWorks=["X1"])
    asyncio.run(screen.add_cited_works(ctx))
    assert _cl(ctx)["k"] == 3  # five more relevant papers would not change K, but they must not count either way
    assert _cl(ctx)["listed"] == 1


# ---- API, quotes downstream, planner ---------------------------------------------------


def test_paper_view_carries_the_flag_only_when_set():
    ctx, _ = make_ctx()
    on = views.paper_view(_store(ctx, "T1", TWO, facets={"method": "prompting", "task": "qa"}))
    off = views.paper_view({"id": "A1", "title": "t", "facets": {}})
    assert on["titleOnly"] is True and "titleOnly" not in off


def test_title_quotes_are_labelled_title_in_reports():
    p = {"id": "T1", "title": TWO, "abstract": "", "authors": "A", "year": 2023}
    src = extract.evidence_text(p)
    quote = "Prompting for question answering"
    out = report.final_quotes([{"paper": p, "text": quote}], [1])
    assert out[0]["section"] == "Title" and src[out[0]["span"][0] : out[0]["span"][1]] == quote


def test_prior_work_check_still_reads_abstracts_only():
    papers = [{"id": "a", "title": "Prompting question answering", "abstract": "", "citations": 9},
              {"id": "b", "title": "Prompting question answering", "abstract": "Prompting for question answering.", "citations": 1}]
    got = tribunal.rank_candidates(papers, ["Prompting", "Question answering"], "t", set())
    assert [p["id"] for p in got] == ["b"]


def test_dry_run_plan_counts_the_title_only_calls(monkeypatch):
    ep = backtest.Episode("e", "t", "", [], (2019, 2025), date(2024, 1, 1))
    monkeypatch.setenv("TITLE_ONLY_MAX", "0")
    without = backtest.plan(ep, 12, [], [])["parts"]["pipeline build"]["llm"]
    monkeypatch.setenv("TITLE_ONLY_MAX", "200")
    with_titles = backtest.plan(ep, 12, [], [])["parts"]["pipeline build"]["llm"]
    assert with_titles - without == math.ceil(200 / 20) + math.ceil(200 / 10)
