import asyncio
import json

import httpx
import pytest
import respx

from backend.pipeline import harvest
from backend.sources.crossref import Crossref, CrossrefError, set_crossref
from backend.sources.semantic_scholar import SemanticScholar, set_semantic_scholar
from backend.tests.helpers import make_ctx

LONG = "Battery cells lose capacity as they age, and estimating their state of health from voltage curves is hard." + " " + "Capacity fade is gradual. " * 3
LONG = (LONG * 2).strip()


class FakeCrossref(Crossref):
    """Serves abstracts from a dict; DOIs in `broken` raise like an exhausted retry."""

    def __init__(self, texts=None, broken=()):
        super().__init__(mailto="", use_cache=False)
        self.texts, self.broken, self.calls = texts or {}, set(broken), []

    async def abstract(self, doi):
        self.calls.append(doi)
        if doi in self.broken:
            raise CrossrefError("down")
        return self.texts.get(doi, "")


@pytest.fixture(autouse=True)
def offline_sources():
    set_crossref(FakeCrossref())
    set_semantic_scholar(SemanticScholar(api_key="", use_cache=False))
    yield
    set_crossref(Crossref())
    set_semantic_scholar(SemanticScholar())


def blank_harvested(fake_openalex, n, monkeypatch=None):
    """Run a harvest, then make OpenAlex return n of the harvested papers without an abstract.
    Returns their ids (most cited first); the corpus still holds the real abstracts so search keeps matching."""
    ctx, _ = make_ctx()
    asyncio.run(harvest.run(ctx))
    ids = [p["id"] for p in sorted(stored(ctx).values(), key=lambda p: -p["citations"]) if "A" in p["channels"]][:n]

    def wrap(name):
        original = getattr(fake_openalex, name)

        async def call(*args, **kwargs):
            return [{**p, "abstract": ""} if p["id"] in ids else p for p in await original(*args, **kwargs)]

        setattr(fake_openalex, name, call)

    for name in ("search", "works", "cited_by"):
        wrap(name)
    return ids


def stored(ctx):
    return {p["id"]: p for p in ctx.db.papers.find({"projectId": "p1"})}


def test_harvest_channels_and_shape(fake_openalex):
    ctx, events = make_ctx()
    asyncio.run(harvest.run(ctx))
    papers = stored(ctx)
    assert papers
    assert len(papers) <= int(1.5 * ctx.settings.target_papers)
    chans = {frozenset(p["channels"]) for p in papers.values()}
    assert frozenset("A") in chans and frozenset("B") in chans
    assert frozenset("AB") in chans  # overlap between the two searches
    s_only = [p for p in papers.values() if p["channels"] == ["S"]]
    assert s_only and all(not p["queries"] for p in s_only)
    for p in papers.values():
        assert p["_id"] == f"p1:{p['id']}" and p["abstract"] and p["relevant"] is None
        assert 2020 <= p["year"] <= 2025
        if "A" in p["channels"] or "B" in p["channels"]:
            assert p["queries"]
    assert any(k == "counters" for k, _ in events) and any(k == "years" for k, _ in events)
    logs = [d["text"] for k, d in events if k == "log"]
    assert logs[0].startswith("Generated ") and any("Keyword search" in t for t in logs)
    assert any("Followed citations" in t for t in logs)
    assert len(fake_openalex.queries) <= 2 * 6 * 3


def test_harvest_respects_window_and_until():
    ctx, _ = make_ctx(until="2024-12-31", window=(2021, 2025))
    asyncio.run(harvest.run(ctx))
    papers = stored(ctx)
    assert papers and all(2021 <= p["year"] <= 2024 for p in papers.values())


def test_harvest_skips_missing_abstracts_when_title_only_is_off(fake_openalex, monkeypatch):
    monkeypatch.setenv("TITLE_ONLY_MAX", "0")
    fake_openalex.corpus[0]["abstract"] = ""
    gone = fake_openalex.corpus[0]["id"]
    ctx, events = make_ctx()
    asyncio.run(harvest.run(ctx))
    assert gone not in stored(ctx)


def test_harvest_is_idempotent():
    ctx, _ = make_ctx()
    asyncio.run(harvest.run(ctx))
    first = stored(ctx)
    ctx.db.papers.insert_one({"_id": "p1:stale", "projectId": "p1", "id": "stale"})
    asyncio.run(harvest.run(ctx))
    second = stored(ctx)
    assert "stale" not in second
    assert set(first) == set(second)
    assert all(first[k]["channels"] == second[k]["channels"] for k in first)


def test_year_bands():
    assert harvest.year_bands((2020, 2025)) == [(2020, 2021), (2022, 2023), (2024, 2025)]
    assert harvest.year_bands((2024, 2024)) == [(2024, 2024)]


def test_fill_keeps_exact_text_and_source(fake_openalex, monkeypatch):
    monkeypatch.setenv("TITLE_ONLY_MAX", "0")  # the old behaviour: what stays unfilled is set aside
    ids = blank_harvested(fake_openalex, 5)
    dois = {i: fake_openalex.by_id[i]["doi"] for i in ids}
    set_crossref(FakeCrossref({dois[i]: f"{LONG} Paper {i}." for i in ids[:4]}))  # the fifth has none
    ctx, events = make_ctx()
    asyncio.run(harvest.run(ctx))
    papers = stored(ctx)
    for i in ids[:4]:
        assert papers[i]["abstract"] == f"{LONG} Paper {i}." and papers[i]["abstractSource"] == "crossref"
        assert papers[i]["channels"] and papers[i]["queries"]
    assert ids[4] not in papers
    assert {p["abstractSource"] for k, p in papers.items() if k not in ids} == {"openalex"}
    logs = [d["text"] for k, d in events if k == "log"]
    assert any(t.startswith("Found abstracts for 4 of 5 papers that lacked one") for t in logs)
    assert any(t == "Set aside 1 results that have no abstract" for t in logs)


def test_fill_rejects_short_abstracts(fake_openalex, monkeypatch):
    monkeypatch.setenv("TITLE_ONLY_MAX", "0")  # the old behaviour: what stays unfilled is set aside
    ids = blank_harvested(fake_openalex, 2)
    set_crossref(FakeCrossref({fake_openalex.by_id[i]["doi"]: "Too short." for i in ids}))
    ctx, _ = make_ctx()
    asyncio.run(harvest.run(ctx))
    assert not set(ids) & set(stored(ctx))


def test_fill_respects_the_lookup_cap(fake_openalex, monkeypatch):
    ids = blank_harvested(fake_openalex, 6)
    crossref = FakeCrossref({fake_openalex.by_id[i]["doi"]: LONG for i in ids})
    set_crossref(crossref)
    monkeypatch.setenv("ABSTRACT_FILL_MAX", "2")
    monkeypatch.setenv("TITLE_ONLY_MAX", "0")
    ctx, events = make_ctx()
    asyncio.run(harvest.run(ctx))
    assert len(crossref.calls) == 2
    assert len(set(ids) & set(stored(ctx))) == 2
    assert any(d["text"] == "Set aside 4 results that have no abstract" for k, d in events if k == "log")


def test_fill_failures_do_not_break_harvest(fake_openalex, monkeypatch):
    monkeypatch.setenv("TITLE_ONLY_MAX", "0")  # the old behaviour: what stays unfilled is set aside
    ids = blank_harvested(fake_openalex, 3)
    dois = [fake_openalex.by_id[i]["doi"] for i in ids]
    set_crossref(FakeCrossref({dois[0]: LONG}, broken=dois[1:]))
    ctx, events = make_ctx()
    asyncio.run(harvest.run(ctx))
    papers = stored(ctx)
    assert ids[0] in papers and not set(ids[1:]) & set(papers)
    assert any(d["text"].startswith("Collected ") for k, d in events if k == "log")


def test_fill_skips_papers_without_doi(fake_openalex):
    ids = blank_harvested(fake_openalex, 2)
    fake_openalex.by_id[ids[0]]["doi"] = ""
    crossref = FakeCrossref({fake_openalex.by_id[i]["doi"]: LONG for i in ids})
    set_crossref(crossref)
    ctx, _ = make_ctx()
    asyncio.run(harvest.run(ctx))
    got = stored(ctx)
    # No DOI, nothing to look up: the paper is kept for its title instead of an abstract.
    assert got[ids[0]]["titleOnly"] and got[ids[0]]["abstract"] == "" and got[ids[1]].get("titleOnly") is None
    assert "" not in crossref.calls


def test_fill_is_idempotent(fake_openalex):
    ids = blank_harvested(fake_openalex, 3)
    set_crossref(FakeCrossref({fake_openalex.by_id[i]["doi"]: LONG for i in ids}))
    ctx, _ = make_ctx()
    asyncio.run(harvest.run(ctx))
    first = stored(ctx)
    asyncio.run(harvest.run(ctx))
    second = stored(ctx)
    assert set(first) == set(second) and set(ids) <= set(second)
    assert all(first[k]["abstract"] == second[k]["abstract"] for k in first)


def test_fill_uses_semantic_scholar_first_then_crossref(fake_openalex):
    ids = blank_harvested(fake_openalex, 3)
    dois = [fake_openalex.by_id[i]["doi"] for i in ids]
    crossref = FakeCrossref({d: LONG for d in dois})
    set_crossref(crossref)
    set_semantic_scholar(SemanticScholar(api_key="k", use_cache=False))
    ctx, _ = make_ctx()
    def answer(request):
        sent = json.loads(request.content)["ids"]
        return httpx.Response(200, json=[{"paperId": "x", "abstract": "S2 " + LONG} if i == f"DOI:{dois[0]}" else None for i in sent])

    with respx.mock(assert_all_called=False) as mock:
        route = mock.post("https://api.semanticscholar.org/graph/v1/paper/batch").mock(side_effect=answer)
        asyncio.run(harvest.run(ctx))
    assert route.called
    papers = stored(ctx)
    assert {papers[i]["abstractSource"] for i in ids} == {"semanticscholar", "crossref"}
    assert papers[ids[0]]["abstractSource"] == "semanticscholar" and papers[ids[0]]["abstract"] == "S2 " + LONG
    assert dois[0] not in crossref.calls  # only the rest went to Crossref


def test_semantic_search_receives_descriptions(fake_openalex):
    ctx, _ = make_ctx()
    asyncio.run(harvest.run(ctx))
    keyword = [q for m, q in fake_openalex.queries if m == "keyword"]
    semantic = [q for m, q in fake_openalex.queries if m == "semantic"]
    assert keyword and semantic
    assert all(q.startswith("Studies of ") for q in semantic)
    assert {q.removeprefix("Studies of ") for q in semantic} == set(keyword)
    assert not any(q.startswith("Studies of ") for q in keyword)


def test_descriptions_fall_back_to_the_keyword_query(fake_llm):
    from backend.llm.router import LLMRouter, set_router
    from backend.tests.fakes import FakeProvider
    from backend.tests.fake_handlers import harvest as fake_harvest

    def partial(system, prompt, schema):
        if "TASK: harvest.descriptions" in system:
            return {"descriptions": ["Only the first sentence."]}
        return fake_harvest.handle(system, prompt, schema)

    set_router(LLMRouter([FakeProvider({"harvest": partial})]))
    ctx, _ = make_ctx()
    out = asyncio.run(harvest.write_descriptions(ctx, ["one query", "two query"]))
    assert out == ["Only the first sentence.", "two query"]


def test_channels_search_same_bands_and_depth(fake_openalex, monkeypatch):
    seen = []
    original = fake_openalex.search

    async def spy(query, **kw):
        seen.append((kw["mode"], kw["years"], kw["per_page"]))
        return await original(query, **kw)

    monkeypatch.setattr(fake_openalex, "search", spy)
    ctx, _ = make_ctx()
    asyncio.run(harvest.run(ctx))
    by_mode = {m: {(y, n) for mm, y, n in seen if mm == m} for m in ("keyword", "semantic")}
    assert by_mode["keyword"] == by_mode["semantic"]


def test_snowball_mark_recorded_on_searched_paper():
    from backend.pipeline.harvest import Harvest

    ctx, _ = make_ctx()
    h = Harvest(ctx)
    p = {"id": "W1", "title": "t", "authors": "A", "year": 2022, "abstract": "x" * 50, "citations": 1}
    assert h.add(p, "A", "q") is True
    assert h.add(p, "S") is False
    assert h.papers["W1"]["channels"] == ["A", "S"]
    h.flush()
    assert ctx.db.papers.find_one({"id": "W1"})["channels"] == ["A", "S"]


def test_undated_paper_from_the_cutoff_year_is_dropped_with_until():
    undated = {"id": "W1", "year": 2024, "publicationDate": ""}
    assert not harvest._in_window(undated, (2020, 2025), "2024-06-01")
    assert not harvest._in_window({**undated, "year": 2025}, (2020, 2025), "2024-06-01")
    assert harvest._in_window({**undated, "year": 2023}, (2020, 2025), "2024-06-01")
    assert harvest._in_window(undated, (2020, 2025), None)  # no cutoff, nothing changes
    assert harvest._in_window({**undated, "publicationDate": "2024-03-01"}, (2020, 2025), "2024-06-01")


def test_citations_as_of():
    from backend.pipeline.base import citations_as_of

    paper = {"citations": 100, "citationsByYear": {"2025": 30, "2024": 20, "2023": 10}}
    assert citations_as_of(paper, "2024-06-01") == 50
    assert citations_as_of(paper, None) == 100
    assert citations_as_of({"citations": 7}, "2024-06-01") == 7  # no yearly counts: treated as empty
    assert citations_as_of({"citations": 10, "citationsByYear": {"2024": 30}}, "2024-06-01") == 0


def test_harvest_add_stores_citations_as_of_the_cutoff_and_drops_undated():
    paper = {"id": "W9", "title": "t", "authors": "A", "year": 2023, "publicationDate": "2023-01-01", "abstract": "x " * 50,
             "citations": 100, "citationsByYear": {"2024": 30, "2023": 10}}
    ctx, _ = make_ctx(until="2024-06-01", window=(2020, 2025))
    h = harvest.Harvest(ctx)
    assert h.add(paper, "A", "q") and h.papers["W9"]["citations"] == 70
    assert paper["citations"] == 100  # the caller's dict is untouched
    assert not h.add({**paper, "id": "W10", "year": 2024, "publicationDate": ""}, "A", "q")
    ctx2, _ = make_ctx(window=(2020, 2025))
    h2 = harvest.Harvest(ctx2)
    h2.add(paper, "A", "q")
    assert h2.papers["W9"]["citations"] == 100  # without a cutoff nothing changes
