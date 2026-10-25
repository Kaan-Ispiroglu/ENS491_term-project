import asyncio

from backend.pipeline import harvest
from backend.tests.helpers import make_ctx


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


def test_harvest_skips_missing_abstracts(fake_openalex):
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
