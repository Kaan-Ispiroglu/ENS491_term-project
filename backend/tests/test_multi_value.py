"""P4: a paper can state more than one value of a dimension (primary in `facets`, others in `alsoFacets`)."""

import asyncio

from backend.llm.router import LLMRouter, get_router
from backend.pipeline import detect, extract, recheck
from backend.pipeline.base import StageContext, has_value, paper_values
from backend.pipeline.tribunal import facts_for
from backend.tests.fakes import FakeProvider
from backend.tests.test_detect import DIMS as DETECT_DIMS
from backend.tests.test_detect import make_ctx, make_papers
from backend.tests.test_api_projects import client, user_box  # noqa: F401  (fixtures)
from backend.tests.test_extract import DIMS as EXTRACT_DIMS
from eval import sensitivity
from eval.score_gold import with_secondary

AB = [
    {"id": "a", "name": "Alpha", "values": [{"id": "a1", "label": "Alpha 1"}, {"id": "a2", "label": "Alpha 2"}]},
    {"id": "b", "name": "Beta", "values": [{"id": "b1", "label": "Beta 1"}, {"id": "b2", "label": "Beta 2"}]},
]


def _p(n, a, b, also=None, year=2024):
    return {"_id": f"p1:{n}", "projectId": "p1", "id": f"W{n}", "title": f"Paper {n}", "authors": "A", "year": year,
            "abstract": f"Abstract {n}.", "relevant": True, "facets": {"a": a, "b": b}, "limitations": [],
            **({"alsoFacets": also} if also else {})}


def _hand_built():
    # P1 (a1,b1); P2 (a2,b2); P3 main (a2,b2) and also a1 -> cells (a2,b2) and (a1,b2).
    return [_p(1, "a1", "b1"), _p(2, "a2", "b2"), _p(3, "a2", "b2", {"a": ["a1"]})]


def test_helpers_put_primary_first():
    p = _p(1, "a1", "b1", {"a": ["a2", "a1"]})
    assert paper_values(p, "a") == ["a1", "a2"] and paper_values(p, "zzz") == []
    assert has_value(p, "a", "a2") and not has_value(p, "b", "b2")


def test_extraction_returns_main_and_second_value_with_own_quotes():
    paper = {"id": "W1", "title": "Retrieval augmented generation for question answering",
             "abstract": "Summarization is covered as well. [also]"}
    res = asyncio.run(extract.extract_papers(get_router(), EXTRACT_DIMS, [paper], "t"))[0]
    text = extract.evidence_text(paper)
    assert res["facets"]["task"] == "qa" and res["alsoFacets"] == {"task": ["sum"]}
    ev = res["alsoEvidence"]["task"]["sum"]
    assert text[ev["span"][0] : ev["span"][1]] == ev["text"] == "Summarization is covered as well."
    assert ev["text"] != res["facetEvidence"]["task"]["text"]
    # without the marker the fake extractor behaves as before
    plain = asyncio.run(extract.extract_papers(get_router(), EXTRACT_DIMS, [{**paper, "abstract": paper["abstract"][:-8]}], "t"))[0]
    assert plain["alsoFacets"] == {}


def test_extraction_drops_unverified_or_unknown_second_value_and_caps_at_two():
    paper = {"id": "W1", "title": "Retrieval augmented generation for question answering",
             "abstract": "Summarization is covered as well. We also use fine-tuning on it."}
    dims = [{"id": "task", "name": "Task", "values": [{"id": v, "label": v} for v in ("qa", "sum", "x", "y")]}]

    def handler(system, prompt, schema):
        q = "Summarization is covered as well."
        return {"papers": [{"n": 1, "claims": [], "limitations": [], "facets": [
            {"dim": "task", "value": "qa", "quote": "Retrieval augmented generation for question answering"},
            {"dim": "task", "value": "sum", "quote": "Summarization is invented here"},  # not in text
            {"dim": "task", "value": "nope", "quote": q},  # unknown id
            {"dim": "task", "value": "x", "quote": q},
            {"dim": "task", "value": "y", "quote": "We also use fine-tuning on it."},
            {"dim": "task", "value": "sum", "quote": q},  # third secondary: over the cap
        ]}]}

    llm = LLMRouter([FakeProvider({"extract": handler})])
    res, totals = asyncio.run(extract.extract_with_stats(llm, dims, [paper], "t"))
    assert res[0]["facets"] == {"task": "qa"} and res[0]["alsoFacets"] == {"task": ["x", "y"]}
    assert totals["dropped"] == 2


def test_pair_papers_versus_pair_total_and_expected(monkeypatch):
    monkeypatch.setattr(detect, "MIN_VALUE_PAPERS", 1)
    cells = detect.find_cells(_hand_built(), AB, 2023, [])
    # table: (a1,b1)=1 (a2,b2)=1 (a2,b2)=1 (a1,b2)=1 -> total 4 from 3 papers; only (a2,b1) is empty
    assert len(cells) == 1
    c = cells[0]
    assert (c["valA"], c["valB"]) == ("a2", "b1")
    assert c["pairTotal"] == 4 and c["pairPapers"] == 3
    assert c["rowCount"] == 3 - 1 and c["colCount"] == 1  # row a2 = 2 (P2, P3), column b1 = 1 (P1)
    assert abs(c["expected"] - 2 * 1 / 4) < 1e-9  # chance-expected count from the table total, 4
    assert c["totA"] == 2 and c["totB"] == 1


def test_gap_text_counts_papers_not_table_entries(db, monkeypatch):
    monkeypatch.setattr(detect, "MIN_VALUE_PAPERS", 1)
    ctx = make_ctx(db, _hand_built())
    ctx.project["dims"] = AB
    asyncio.run(detect.run(ctx))
    g = next(g for g in db.gaps.find({"kind": "empty-cell"}) if g["cell"] == {"a": "a2", "b": "b1"})
    assert g["claim"].startswith("None of the 3 papers that state both alpha and beta")
    assert "0 of 3 papers that state both" in g["grounds"][2]


def test_cell_filled_only_by_a_secondary_value_is_not_reported(monkeypatch):
    monkeypatch.setattr(detect, "MIN_VALUE_PAPERS", 1)
    papers = _hand_built() + [_p(4, "a2", "b2", {"b": ["b1"]})]
    cells = detect.find_cells(papers, AB, 2023, [])
    assert cells == []


def test_api_cell_counts_follow_the_same_rule(client, db):
    from backend.tests.test_api_projects import _create

    pid = _create(client)["id"]
    dims = client.get(f"/api/projects/{pid}").json()["dims"]
    x, y = dims[0]["id"], dims[1]["id"]
    xs, ys = [v["id"] for v in dims[0]["values"]], [v["id"] for v in dims[1]["values"]]
    rows = [
        {"facets": {x: xs[0], y: ys[0]}},
        {"facets": {x: xs[0], y: ys[0]}, "alsoFacets": {y: [ys[1]]}},
        {"facets": {x: xs[1], y: ys[1]}},
    ]
    for i, r in enumerate(rows):
        db.papers.insert_one({"_id": f"{pid}:{i}", "projectId": pid, "id": f"W{i}", "title": f"P{i}", "authors": "A", "year": 2023,
                              "venue": "V", "citations": i, "openAccess": True, "relevant": True, **r})
    got = client.get(f"/api/projects/{pid}/papers", params={"x": x, "y": y}).json()["counts"]
    assert got == {f"{xs[0]}|{ys[0]}": 2, f"{xs[0]}|{ys[1]}": 1, f"{xs[1]}|{ys[1]}": 1}
    cell = client.get(f"/api/projects/{pid}/papers", params={"x": x, "y": y, "cell": f"{xs[0]}|{ys[1]}"}).json()
    assert [p["id"] for p in cell] == ["W1"] and cell[0]["alsoFacets"] == {y: [ys[1]]}


def _hidden_paper(abstract="It is evaluated on Task 0 with strong results."):
    return {"_id": "p1:h", "projectId": "p1", "id": "WH", "title": "A hidden combination", "authors": "B", "year": 2024,
            "abstract": abstract, "relevant": True, "facets": {"m": "m0", "t": "t1", "d": "d0"}, "limitations": [], "citations": 5}


def test_second_round_adds_a_secondary_value_and_never_replaces_the_primary(db):
    ctx = make_ctx(db, make_papers() + [_hidden_paper()])
    relevant = ctx.relevant_papers()
    cell = {"dimA": "m", "valA": "m0", "dimB": "t", "valB": "t0"}
    # the first round only asks papers whose other dimension is unassigned: nobody here
    assert asyncio.run(detect.reread_cells(ctx, [dict(cell)], relevant, {})) == 0
    asked: dict = {}
    c = dict(cell)
    placed = asyncio.run(detect.reread_cells(ctx, [c], relevant, asked, second=True))
    assert placed == 1 and c["reread"] > 0
    stored = db.papers.find_one({"_id": "p1:h"})
    assert stored["facets"]["t"] == "t1"  # primary untouched
    assert stored["alsoFacets"] == {"t": ["t0"]}
    ev = stored["alsoEvidence"]["t"]["t0"]
    text = stored["title"] + "\n" + stored["abstract"]
    assert text[ev["span"][0] : ev["span"][1]] == ev["text"] == "It is evaluated on Task 0 with strong results."
    assert "facetSource" not in stored  # only set when an unassigned dimension is filled
    # asking again is a no-op
    assert asyncio.run(detect.reread_cells(ctx, [dict(cell)], ctx.relevant_papers(), asked, second=True)) == 0


def test_run_does_not_report_a_cell_that_a_second_value_fills(db):
    ctx = make_ctx(db, make_papers() + [_hidden_paper()])
    asyncio.run(detect.run(ctx))
    assert {"m": "m0", "t": "t0"} not in [g["cell"] for g in db.gaps.find({"kind": "empty-cell"})]
    assert db.papers.find_one({"_id": "p1:h"})["alsoFacets"] == {"t": ["t0"]}


def test_covers_reads_also_facets_and_strict_mode_needs_confirmation():
    e = {"facets": {"a": "a1"}, "alsoFacets": {"a": ["a2"]}}
    assert recheck.covers(e, "a", "a2") and recheck.covers(e, "a", "a1") and not recheck.covers(e, "a", "a3")
    assert not recheck.covers(e, "a", "a2", strict=True)
    e["confirmed"] = {"a": {"value": "a2", "answer": "does"}}
    assert recheck.covers(e, "a", "a2", strict=True)
    assert recheck.match_kind({"facets": {"b": "b1"}, "alsoFacets": {"a": ["a2"]}}, {"a": "a2", "b": "b1"}) == "closes"


def test_facts_for_quotes_the_secondary_value():
    e = {"facets": {"a": "a1"}, "facetEvidence": {"a": {"text": "main quote text"}},
         "alsoFacets": {"a": ["a2"]}, "alsoEvidence": {"a": {"a2": {"text": "second quote text"}}}}
    got = facts_for({}, e, {"a": "a2"}, AB)
    assert got == [("Alpha", "Alpha 2", "second quote text")]


def test_sensitivity_inventory_counts_like_find_cells(monkeypatch):
    papers = [{**p, "relevant": True} for p in _hand_built()]
    inv = {(tuple(sorted(c["cell"].items()))): c["n"] for c in sensitivity.cell_inventory(papers, AB)}
    assert inv[(("a", "a2"), ("b", "b2"))] == 2 and inv[(("a", "a1"), ("b", "b2"))] == 1
    assert sum(inv.values()) == 4  # the table total find_cells uses


def test_gold_scoring_accepts_either_value_of_a_paper():
    gold = {"p": {"a": "a2", "b": "b1|b2"}}
    pred = {"p": {"a": "a1", "b": "b2"}}
    out = with_secondary(pred, {"p": {"a": ["a2"]}}, gold)
    assert out == {"p": {"a": "a2", "b": "b2"}}
    assert with_secondary(pred, {}, gold) == pred
