import asyncio

import numpy as np

from backend.llm.router import get_router
from backend.pipeline import detect
from backend.pipeline.base import StageContext
from backend.pipeline.factorize import factorization_scores

DIMS = [
    {"id": "m", "name": "Method", "values": [{"id": f"m{i}", "label": f"Method {i}"} for i in range(4)]},
    {"id": "t", "name": "Task", "values": [{"id": f"t{i}", "label": f"Task {i}"} for i in range(4)]},
    {"id": "d", "name": "Domain", "values": [{"id": f"d{i}", "label": f"Domain {i}"} for i in range(3)]},
]


def make_papers():
    """m0..m2 x t0..t2 filled except (m0,t0); d facet follows m; m3 and t3 are sparse (2 papers each)."""
    papers, n = [], 0

    def add(m, t, d, year, lims=()):
        nonlocal n
        n += 1
        abstract = f"Abstract number {n}. " + " ".join(lims)
        facets = {"m": m, "t": t, "d": d}
        L = []
        for s in lims:
            i = abstract.index(s)
            L.append({"text": s, "span": [len("Paper %d\n" % n) + i, len("Paper %d\n" % n) + i + len(s)]})
        papers.append(
            {"_id": f"p1:{n}", "projectId": "p1", "id": f"W{n}", "title": f"Paper {n}", "authors": "A. Author", "year": year,
             "abstract": abstract, "openAccess": n % 2 == 0, "relevant": True, "facets": facets, "limitations": L}
        )

    for mi in range(3):
        for ti in range(3):
            if (mi, ti) == (0, 0):
                continue
            for k in range(3):
                add(f"m{mi}", f"t{ti}", f"d{mi}", 2020 + (k + mi + ti) % 7)
    add("m3", "t1", "d0", 2025)
    add("m3", "t1", "d0", 2026)
    add("m1", "t3", "d1", 2025)
    add("m1", "t3", "d1", 2026)
    return papers


def make_ctx(db, papers, events=None):
    db.papers.insert_many(papers)
    project = {"_id": "p1", "topic": "demo", "dims": DIMS, "window": [2020, 2026], "implausible": []}
    db.projects.insert_one(dict(project))

    async def emit(t, d):
        if events is not None:
            events.append((t, d))

    return StageContext(project=project, db=db, llm=get_router(), openalex=None, settings=None, emit=emit)  # type: ignore[arg-type]


def test_factorization_ranks_structural_zero_above_sparse_zero():
    c = np.array([[0, 5, 5, 0], [5, 5, 5, 1], [5, 5, 5, 0], [0, 0, 0, 1]], dtype=float)
    s = factorization_scores(c)
    assert s.shape == c.shape
    assert s[0, 0] > s[3, 0] and s[0, 0] > s[0, 3]
    assert np.array_equal(s, factorization_scores(c))


def test_detects_holes_in_several_pairs_and_skips_sparse(db):
    ctx = make_ctx(db, make_papers())
    asyncio.run(detect.run(ctx))
    gaps = list(db.gaps.find({"projectId": "p1"}))
    cells = [g["cell"] for g in gaps if g["kind"] == "empty-cell"]
    assert {"m": "m0", "t": "t0"} in cells
    assert any(set(c) == {"m", "d"} for c in cells) and any(set(c) == {"t", "d"} for c in cells)
    # m3 has two papers (allowed) but the (m3, t0) cell exists as zero; a value with <2 papers never appears
    assert all(g["id"].startswith("g-") and g["verdict"] == "unverified" for g in gaps)
    top = max(gaps, key=lambda g: g["detectorScore"])
    assert set(top["scores"]) == {"neighbour", "factorization"} and 0 <= top["detectorScore"] <= 1
    assert all(0 <= g["rank"] <= 1 for g in gaps)
    assert ctx.counters["gaps"] == len(gaps) <= detect.MAX_STORED


def test_detector_modes(db, monkeypatch):
    monkeypatch.setenv("DETECTOR", "neighbour")
    ctx = make_ctx(db, make_papers())
    asyncio.run(detect.run(ctx))
    for g in db.gaps.find({"kind": "empty-cell"}):
        assert g["detectorScore"] == g["scores"]["neighbour"]


def test_rerun_keeps_ids_and_user_state(db):
    ctx = make_ctx(db, make_papers())
    asyncio.run(detect.run(ctx))
    first = {g["id"] for g in db.gaps.find()}
    gid = next(g["id"] for g in db.gaps.find() if g["kind"] == "empty-cell")
    db.gaps.update_one({"_id": gid}, {"$set": {"watched": True, "dismissed": "not interesting"}})
    asyncio.run(detect.run(ctx))
    again = list(db.gaps.find())
    assert {g["id"] for g in again} == first and len(again) == len(first)
    g = db.gaps.find_one({"_id": gid})
    assert g["watched"] is True and g["dismissed"] == "not interesting"


def test_plausibility_filtering(db, fake_llm):
    def handler(system, prompt, schema):
        # Flag the first listed combination as impossible.
        return {"implausible": [1]}

    fake_llm.overrides["detect.plausibility"] = handler
    ctx = make_ctx(db, make_papers())
    asyncio.run(detect.run(ctx))
    assert len(ctx.project["implausible"]) == 1
    bad = ctx.project["implausible"][0]
    assert db.projects.find_one({"_id": "p1"})["implausible"] == [bad]
    assert not any(g.get("cell") == bad for g in db.gaps.find())


def test_plausibility_failure_keeps_all(db, fake_llm):
    def handler(system, prompt, schema):
        raise RuntimeError("down")

    fake_llm.overrides["detect.plausibility"] = handler
    ctx = make_ctx(db, make_papers())
    asyncio.run(detect.run(ctx))
    assert not ctx.project["implausible"]
    assert db.gaps.count_documents({"kind": "empty-cell"}) > 0


def test_recurring_limitations(db):
    papers = make_papers()
    lim = "Evaluation relies on a single proprietary benchmark."
    for i, p in enumerate(papers[:4]):  # years vary across these papers
        text = p["abstract"] + " " + lim
        base = len(p["title"]) + 1
        p["abstract"] = text
        p["limitations"] = [{"text": lim, "span": [base + text.index(lim), base + text.index(lim) + len(lim)]}]
    # Three papers from one year only must not form a group on their own.
    events = []
    ctx = make_ctx(db, papers, events)
    asyncio.run(detect.run(ctx))
    pers = list(db.gaps.find({"kind": "persistent"}))
    assert len(pers) == 1
    g = pers[0]
    assert len({q["paper"] for q in g["quotes"]}) >= 3
    for q in g["quotes"]:
        src = next(p for p in papers if p["title"] == q["paper"])
        assert (src["title"] + "\n" + src["abstract"])[q["span"][0] : q["span"][1]] == q["text"]
        assert q["section"] == "Abstract"
    assert len({q["year"] for q in g["quotes"]}) >= 2
    assert any(t == "log" and "1 recurring limitation" in d["text"] for t, d in events)


def test_limitations_same_year_not_grouped(db):
    papers = make_papers()
    lim = "Evaluation relies on a single proprietary benchmark."
    for p in papers[:4]:
        p["year"] = 2022
        p["abstract"] += " " + lim
        base = len(p["title"]) + 1
        s = p["abstract"].index(lim)
        p["limitations"] = [{"text": lim, "span": [base + s, base + s + len(lim)]}]
    ctx = make_ctx(db, papers)
    asyncio.run(detect.run(ctx))
    assert db.gaps.count_documents({"kind": "persistent"}) == 0


def test_rarely_stated_dimension_is_left_out_of_gap_search():
    from backend.pipeline.detect import split_by_fill

    dims = [{"id": "a", "name": "A", "values": []}, {"id": "b", "name": "B", "values": []}, {"id": "c", "name": "C", "values": []}]
    papers = [{"facets": {"a": "x", "b": "y", "c": "z"}}] * 2 + [{"facets": {"a": "x", "b": "y"}}] * 8
    usable, sparse = split_by_fill(papers, dims)
    assert [d["id"] for d in usable] == ["a", "b"]
    assert sparse[0][0]["id"] == "c" and abs(sparse[0][1] - 0.2) < 1e-9
