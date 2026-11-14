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


# ---- citation list (add_cited_works) -------------------------------------------------

ON_TOPIC = "LLM hallucination in language models, studied with an LLM benchmark"


def _work(wid, *, year=2022, abstract=ON_TOPIC, date="2022-05-01", title=None):
    return {"id": wid, "title": title or "LLM hallucination " + wid, "authors": "A", "authorList": [], "year": year,
            "publicationDate": date, "venue": "", "citations": 5, "openAccess": False, "doi": "",
            "abstract": abstract, "referencedWorks": []}


class ScriptedWorks:
    def __init__(self, works=None, fail=False):
        self.by_id = {w["id"]: w for w in works or []}
        self.fail = fail
        self.requested: list[list[str]] = []

    async def works(self, ids):
        self.requested.append(list(ids))
        if self.fail:
            raise RuntimeError("down")
        return [dict(self.by_id[i]) for i in ids if i in self.by_id]


def _seed(ctx, n, refs, channels=("A",)):
    """n relevant papers; paper i cites every work in refs[i] (a list per paper, or one list for all)."""
    for i in range(n):
        r = refs[i] if isinstance(refs[0], list) and len(refs) == n else refs
        ctx.db.papers.insert_one({"_id": f"p1:P{i}", "projectId": "p1", "id": f"P{i}", "title": "t", "abstract": "a",
                                  "relevant": True, "channels": list(channels), "referencedWorks": r})


def _cl(ctx):
    return ctx.db.projects.find_one({"_id": "p1"})["citationList"]


def test_citation_list_k_threshold_cap_and_fetch():
    ctx, events = make_ctx()
    ctx.openalex = ScriptedWorks([_work("X1"), _work("X2")])
    # 10 relevant papers -> K = max(3, round(10/50)) = 3. X1 cited by 4, X2 by 3, X3 by 2 (below K).
    refs = [["X1", "X2", "X3"], ["X1", "X2", "X3"], ["X1", "X2"], ["X1"]] + [[]] * 6
    _seed(ctx, 10, refs)
    asyncio.run(screen.add_cited_works(ctx))
    assert ctx.openalex.requested == [["X1", "X2"]]
    cl = _cl(ctx)
    assert cl["k"] == 3 and cl["listed"] == 2 and cl["added"] == 2 and cl["addedRelevant"] == 2
    assert cl["listedRelevant"] == 2 and cl["foundBySearch"] == 0 and cl["noAbstract"] == 0
    added = ctx.db.papers.find_one({"_id": "p1:X1"})
    assert added["channels"] == ["C"] and added["relevant"] is True and added["relevanceWhy"]
    logs = [d["text"] for k, d in events if k == "log"]
    assert logs == ["Added 2 papers that the papers on your topic cite often and the searches had missed; 2 of them are about your topic"]


def test_citation_list_k_grows_and_is_capped():
    ctx, _ = make_ctx()
    ids = [f"W{i}" for i in range(400)]
    ctx.openalex = ScriptedWorks([_work(i) for i in ids])
    # 200 relevant papers -> K = round(200/50) = 4. Every paper cites all 400 works, so all qualify; cap keeps 300.
    _seed(ctx, 200, ids)
    asyncio.run(screen.add_cited_works(ctx))
    assert sum(len(b) for b in ctx.openalex.requested) == 300
    assert _cl(ctx)["k"] == 4 and _cl(ctx)["listed"] == 300


def test_citation_list_skips_known_window_and_missing_abstract(monkeypatch):
    monkeypatch.setenv("TITLE_ONLY_MAX", "0")
    ctx, events = make_ctx(until="2025-06-30")
    ctx.openalex = ScriptedWorks([
        _work("OLD", year=2015, date="2015-01-01"),
        _work("LATE", date="2025-09-01"),
        _work("NOABS", abstract=""),
        _work("OK"),
    ])
    refs = [["KNOWN", "OLD", "LATE", "NOABS", "OK"]] * 3
    _seed(ctx, 3, refs)
    # KNOWN is already a project paper found by search B: not fetched, counted as found by search.
    ctx.db.papers.insert_one({"_id": "p1:KNOWN", "projectId": "p1", "id": "KNOWN", "title": "t", "abstract": "a",
                              "relevant": True, "channels": ["B", "S"], "referencedWorks": []})
    asyncio.run(screen.add_cited_works(ctx))
    assert sorted(ctx.openalex.requested[0]) == ["LATE", "NOABS", "OK", "OLD"]
    assert ctx.db.papers.find_one({"_id": "p1:OLD"}) is None
    assert ctx.db.papers.find_one({"_id": "p1:LATE"}) is None
    assert ctx.db.papers.find_one({"_id": "p1:NOABS"}) is None
    cl = _cl(ctx)
    # listed: KNOWN + OK in window with abstract + NOABS (in window, unreadable) = 3
    assert cl == {"k": 3, "listed": 3, "listedRelevant": 2, "foundBySearch": 1, "added": 1, "addedRelevant": 1, "noAbstract": 1, "titleOnly": 0}
    logs = [d["text"] for k, d in events if k == "log"]
    assert "1 frequently cited papers have no abstract available and could not be read" in logs


def test_citation_list_added_papers_are_screened():
    ctx, _ = make_ctx()
    ctx.openalex = ScriptedWorks([_work("ON"), _work("OFF", abstract="Soil chemistry of alpine meadows", title="Alpine soils")])
    _seed(ctx, 3, [["ON", "OFF"]] * 3)
    asyncio.run(screen.add_cited_works(ctx))
    assert ctx.db.papers.find_one({"_id": "p1:ON"})["relevant"] is True
    off = ctx.db.papers.find_one({"_id": "p1:OFF"})
    assert off["relevant"] is False and off["channels"] == ["C"]
    cl = _cl(ctx)
    assert cl["added"] == 2 and cl["addedRelevant"] == 1 and cl["listedRelevant"] == 1


def test_citation_list_is_idempotent(monkeypatch):
    monkeypatch.setenv("TITLE_ONLY_MAX", "0")
    ctx, _ = make_ctx()
    ctx.openalex = ScriptedWorks([_work("X1"), _work("NOABS", abstract="")])
    _seed(ctx, 3, [["X1", "NOABS"]] * 3)
    asyncio.run(screen.add_cited_works(ctx))
    first = _cl(ctx)
    n = ctx.db.papers.count_documents({"projectId": "p1"})
    asyncio.run(screen.add_cited_works(ctx))  # a resumed build runs the step again
    assert _cl(ctx) == first
    assert ctx.db.papers.count_documents({"projectId": "p1"}) == n == 4
    assert first["added"] == 1 and first["noAbstract"] == 1


def test_citation_list_survives_lookup_failure():
    ctx, events = make_ctx()
    ctx.openalex = ScriptedWorks(fail=True)
    _seed(ctx, 3, [["X1"]] * 3)
    asyncio.run(screen.add_cited_works(ctx))
    assert "citationList" not in ctx.db.projects.find_one({"_id": "p1"})
    assert not [d for k, d in events if k == "log"]
    # and the whole stage still finishes
    asyncio.run(screen.run(ctx))
    assert ctx.db.papers.find_one({"_id": "p1:P0"})["relevant"] is not None
