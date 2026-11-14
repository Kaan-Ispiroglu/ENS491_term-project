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


def _flag_first(fake_llm):
    fake_llm.overrides["detect.plausibility"] = lambda system, prompt, schema: {"implausible": [1]}


def _aside(db):
    return [g for g in db.gaps.find() if g.get("setAside")]


def test_plausibility_filtering_sets_aside_instead_of_deleting(db, fake_llm):
    _flag_first(fake_llm)
    ctx = make_ctx(db, make_papers())
    asyncio.run(detect.run(ctx))
    aside = _aside(db)
    assert len(aside) == 1
    g = aside[0]
    assert g["setAside"] == "implausible" and g["verdict"] == "unverified" and g["kind"] == "empty-cell"
    assert not ctx.project["implausible"]  # nothing is written to the legacy list
    # set-aside gaps are stored after the kept ones and do not count
    assert ctx.counters["gaps"] == db.gaps.count_documents({}) - 1
    # survives a rerun even if the model no longer flags it
    fake_llm.overrides["detect.plausibility"] = lambda system, prompt, schema: {"implausible": []}
    asyncio.run(detect.run(ctx))
    assert [x["id"] for x in _aside(db)] == [g["id"]]


def test_set_aside_gap_is_skipped_by_prior_work_check_and_stays_restored(db, fake_llm):
    _flag_first(fake_llm)
    ctx = make_ctx(db, make_papers())
    asyncio.run(detect.run(ctx))
    gid = _aside(db)[0]["id"]
    # (the prior-work check skipping it is tested in test_tribunal.py)
    # restore (as the route does), then rerun with the model flagging the same cell again
    db.gaps.update_one({"_id": gid}, {"$unset": {"setAside": ""}})
    db.projects.update_one({"_id": "p1"}, {"$addToSet": {"restored": gid}})
    ctx.project["restored"] = [gid]
    _flag_first(fake_llm)
    asyncio.run(detect.run(ctx))
    assert gid in {g["id"] for g in db.gaps.find()}
    assert not db.gaps.find_one({"_id": gid}).get("setAside")


def test_legacy_implausible_list_is_converted(db):
    ctx = make_ctx(db, make_papers())
    ctx.project["implausible"] = [{"m": "m0", "t": "t0"}]
    asyncio.run(detect.run(ctx))
    aside = _aside(db)
    assert [g["cell"] for g in aside] == [{"m": "m0", "t": "t0"}]
    assert ctx.project["implausible"] == []


def test_non_choice_values_never_form_cells_but_still_count(db):
    dims = [
        {"id": "m", "name": "Method", "values": [
            {"id": "m0", "label": "Method 0"}, {"id": "m1", "label": "Method 1"},
            {"id": "m2", "label": "Method 2", "kind": "catchall"}]},
        {"id": "t", "name": "Task", "values": [
            {"id": "t0", "label": "Task 0"}, {"id": "t1", "label": "Task 1"},
            {"id": "t2", "label": "Simulation only"}, {"id": "t3", "label": "Task 3", "kind": "absence"}]},
    ]
    papers = [p for p in make_papers() if p["facets"]["m"] in {"m0", "m1", "m2"} and p["facets"]["t"] in {"t0", "t1", "t2"}]
    cells = detect.find_cells(papers, dims, 2024, [])
    assert cells
    assert all(c["valA"] != "m2" and c["valB"] not in {"t2", "t3"} for c in cells)
    assert {"m", "t"} == {cells[0]["dimA"], cells[0]["dimB"]}
    # the papers of the excluded values stay in the totals
    assert cells[0]["pairTotal"] == len(papers)
    assert any(p["facets"]["m"] == "m2" for p in papers) and any(p["facets"]["t"] == "t2" for p in papers)


NON_CHOICE_LABELS = {
    "Simulation only": "absence", "Multiple chemistries": "catchall", "Other domain": "catchall",
    "Not evaluated": "absence", "No data": "absence",
}
CHOICE_LABELS = [
    "Hybrid physics-informed", "Mixed methods", "Non-IID across sites", "Unsupervised clustering",
    "Multi-state joint estimation",  # a judgement call: only the model's proposal or the user's toggle catches it
    "Human Annotation Study", "Hybrid with other learning", "LCO or other cathodes", "Multimodal (text+image)",
    "Small (<1B)", "Zero-Shot Generalization Test",
]


def test_value_kind_rule_on_known_labels():
    from backend.pipeline.base import value_kind

    for label, kind in NON_CHOICE_LABELS.items():
        assert value_kind({"label": label}) == kind, label
    for label in CHOICE_LABELS:
        assert value_kind({"label": label}) == "choice", label
    assert value_kind({"label": "Simulation only", "kind": "choice"}) == "choice"  # a stored kind wins
    assert value_kind({"label": "Retrieval", "kind": "bogus"}) == "choice"


def test_plausibility_failure_keeps_all(db, fake_llm):
    def handler(system, prompt, schema):
        raise RuntimeError("down")

    fake_llm.overrides["detect.plausibility"] = handler
    ctx = make_ctx(db, make_papers())
    asyncio.run(detect.run(ctx))
    assert not ctx.project["implausible"]
    assert db.gaps.count_documents({"kind": "empty-cell"}) > 0
    assert not _aside(db)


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


# ── docs/METHOD_REVIEW.md findings 2, 6, 11, 12 ──────────────────────────────


def test_fill_is_measured_over_relevant_papers_not_mapped_ones(db):
    """On a two-dimension map every mapped paper states both, so the share must use all relevant papers."""
    dims = DIMS[:2]
    papers = make_papers()
    for p in papers:
        p["facets"] = {k: v for k, v in p["facets"].items() if k in ("m", "t")}
    n = len(papers)
    # Three times as many relevant papers that state the method only: "Task" is now stated in 25%.
    for k in range(3 * n):
        papers.append({"_id": f"p1:x{k}", "projectId": "p1", "id": f"X{k}", "title": f"Extra {k}", "authors": "A",
                       "year": 2022, "abstract": "Nothing about the other dimension here.", "relevant": True,
                       "facets": {"m": "m1"}, "limitations": []})
    events = []
    ctx = make_ctx(db, papers, events)
    ctx.project["dims"] = dims
    asyncio.run(detect.run(ctx))
    assert db.gaps.count_documents({"kind": "empty-cell"}) == 0
    assert any(t == "log" and "“Task” is stated in only 25%" in d["text"] for t, d in events)


def test_thin_pairs_and_chance_cells_are_not_reported(db, monkeypatch):
    papers = make_papers()
    monkeypatch.setenv("MIN_CELL_PAPERS", "3")  # 28 papers on 16 cells: under 3 per cell
    thin = []
    assert detect.find_cells(papers, DIMS[:2], 2024, [], thin) == []
    assert thin[0][0]["id"] == "m" and thin[0][1]["id"] == "t" and thin[0][2] == 28 / 16
    monkeypatch.setenv("MIN_CELL_PAPERS", "0")
    monkeypatch.setenv("MIN_EXPECTED", "1.0")
    cells = detect.find_cells(papers, DIMS[:2], 2024, [])
    # (m0, t0) expects 6 * 6 / 28 = 1.29 papers by chance; cells of the two-paper values expect under 1.
    assert [(c["valA"], c["valB"]) for c in cells] == [("m0", "t0")]
    assert abs(cells[0]["expected"] - 36 / 28) < 1e-9
    monkeypatch.setenv("MIN_EXPECTED", "1.5")
    assert detect.find_cells(papers, DIMS[:2], 2024, []) == []


def test_default_thresholds():
    import os

    saved = {k: os.environ.pop(k) for k in ("MIN_EXPECTED", "MIN_CELL_PAPERS")}
    try:
        assert detect.min_expected() == 1.5 and detect.min_cell_papers() == 3
    finally:
        os.environ.update(saved)


def test_unstated_papers_are_read_again_before_a_gap_is_reported(db, fake_llm):
    """A paper that states one value and leaves the other dimension unassigned can fill the cell."""
    papers = make_papers()
    hidden = {"_id": "p1:h", "projectId": "p1", "id": "WH", "title": "A hidden combination", "authors": "B. Author",
              "year": 2024, "abstract": "We study the first method. It is evaluated on Task 0 with strong results.",
              "relevant": True, "facets": {"m": "m0", "d": "d0"}, "limitations": [], "citations": 5}
    other = {**hidden, "_id": "p1:o", "id": "WO", "title": "No combination", "abstract": "We study the first method on something else entirely."}
    events = []
    ctx = make_ctx(db, papers + [hidden, other], events)
    asyncio.run(detect.run(ctx))
    cells = [g["cell"] for g in db.gaps.find({"kind": "empty-cell"})]
    assert {"m": "m0", "t": "t0"} not in cells
    stored = db.papers.find_one({"_id": "p1:h"})
    assert stored["facets"]["t"] == "t0" and stored["facetSource"]["t"] == "second-look"
    quote = stored["facetEvidence"]["t"]
    text = stored["title"] + "\n" + stored["abstract"]
    assert text[quote["span"][0] : quote["span"][1]] == quote["text"] == "It is evaluated on Task 0 with strong results."
    assert "t" not in db.papers.find_one({"_id": "p1:o"})["facets"]
    assert any(t == "log" and "abstracts again" in d["text"] for t, d in events)


def test_second_look_failure_keeps_the_gap(db, fake_llm):
    def boom(s, p, sc):
        raise RuntimeError("down")

    fake_llm.overrides["recheck.value"] = boom
    papers = make_papers()
    papers.append({"_id": "p1:h", "projectId": "p1", "id": "WH", "title": "A hidden combination", "authors": "B", "year": 2024,
                   "abstract": "It is evaluated on Task 0.", "relevant": True, "facets": {"m": "m0", "d": "d0"}, "limitations": []})
    ctx = make_ctx(db, papers)
    asyncio.run(detect.run(ctx))
    assert {"m": "m0", "t": "t0"} in [g["cell"] for g in db.gaps.find({"kind": "empty-cell"})]


def test_grounds_say_what_is_counted(db):
    ctx = make_ctx(db, make_papers())
    asyncio.run(detect.run(ctx))
    g = next(g for g in db.gaps.find({"kind": "empty-cell"}) if g["cell"] == {"m": "m0", "t": "t0"})
    assert g["claim"] == "None of the 28 papers that state both method and task combine method 0 with task 0."
    assert g["grounds"][0] == "6 papers on the map use method 0; 6 of them also state task."
    assert g["grounds"][2] == "0 of 28 papers that state both method and task combine the two."
    assert g["grounds"][3] == "If the two were unrelated, about 1.3 of those papers would combine them."
    assert abs(g["expected"] - 36 / 28) < 1e-9
