"""eval.diagnostics: shuffle test, split test and citation recall on hand-built maps. Offline."""

from __future__ import annotations

import pytest

from eval import diagnostics

DIMS = [
    {"id": "a", "name": "A", "values": [{"id": "a1", "label": "Alpha one"}, {"id": "a2", "label": "Alpha two"}]},
    {"id": "b", "name": "B", "values": [{"id": "b1", "label": "Beta one"}, {"id": "b2", "label": "Beta two"}]},
]


@pytest.fixture(autouse=True)
def thresholds(monkeypatch):
    monkeypatch.setenv("MIN_EXPECTED", "0")
    monkeypatch.setenv("MIN_CELL_PAPERS", "0")


def paper(i, a, b, **kw):
    return {"id": f"W{i}", "year": 2023, "relevant": True, "facets": {"a": a, "b": b}, **kw}


def diagonal():
    """Five papers on (a1, b1), five on (a2, b2): the two off-diagonal cells are empty, by structure."""
    return [paper(i, "a1", "b1") for i in range(5)] + [paper(i + 5, "a2", "b2") for i in range(5)]


def grid():
    """Three papers in each of the four cells: nothing is empty."""
    return [paper(3 * k + j, a, b) for k, (a, b) in enumerate([("a1", "b1"), ("a1", "b2"), ("a2", "b1"), ("a2", "b2")]) for j in range(3)]


def test_shuffle_observed_cells_and_determinism():
    r = diagnostics.shuffle_test(diagonal(), DIMS, runs=50, seed=3)
    assert r["observed"] == 2 and r["mapped"] == 10 and r["usableDims"] == ["a", "b"]
    # Shuffling B among the ten papers leaves a cell empty only if all five papers of one A value land
    # on one B value: 2 in 252 shuffles, so the shuffled mean is far below the observed 2.
    assert r["shuffledMean"] < 0.3 and r["shareRunsAtLeastObserved"] < 0.1
    assert r == diagnostics.shuffle_test(diagonal(), DIMS, runs=50, seed=3)


def test_shuffle_of_a_full_grid_finds_nothing():
    r = diagnostics.shuffle_test(grid(), DIMS, runs=20, seed=1)
    assert r["observed"] == 0 and r["shuffledMax"] <= 2


def test_split_test_covered_share_is_zero_for_a_structural_gap():
    r = diagnostics.split_test(diagonal(), DIMS, fraction=0.5, runs=40, seed=1)
    assert r["kept"] == 5 and r["heldOut"] == 5
    assert r["detectedTotal"] > 0 and r["coveredByHeldOut"] == 0 and r["coveredShare"] == 0


def test_split_test_every_empty_cell_of_a_full_grid_is_covered_by_the_rest():
    # A cell empty in the sample has all three of its papers held out, so the held-out papers cover it.
    r = diagnostics.split_test(grid(), DIMS, fraction=0.5, runs=60, seed=2)
    assert r["detectedTotal"] > 0 and r["coveredShare"] == 1.0


def test_citation_recall_by_hand():
    citing = [
        {"id": f"C{i}", "year": 2024, "relevant": True, "channels": ["A"], "referencedWorks": ["W1", "W2", "W3", "W5"] + (["W4"] if i == 0 else [])}
        for i in range(3)
    ]
    papers = citing + [
        {"id": "W1", "year": 2020, "relevant": True, "channels": ["A", "B"]},  # found
        {"id": "W2", "year": 2021, "relevant": True, "channels": ["C"]},  # in project, search missed it
        {"id": "W5", "year": 2010, "relevant": True, "channels": ["B"]},  # before the window
        {"id": "W4", "year": 2022, "relevant": True, "channels": ["B"]},  # cited by one paper only
        # W3 is cited by all three but was never harvested
    ]
    r = diagnostics.citation_recall(papers, (2018, 2025), k=3)
    assert (r["listed"], r["notInProject"], r["inProject"], r["inWindow"]) == (4, 1, 3, 2)
    assert (r["inWindowRelevant"], r["foundByAB"], r["recall"]) == (2, 1, 0.5)


def test_cli_reads_a_store_without_writing_it(tmp_path, capsys):
    import json

    from bson import json_util

    store = tmp_path / "real-store.json"
    papers = [{**p, "_id": f"p:{p['id']}", "projectId": "p"} for p in diagonal()]
    store.write_text(json_util.dumps({"projects": [{"_id": "p", "dims": DIMS, "window": [2018, 2025]}], "papers": papers}))
    before = store.read_bytes()
    assert diagnostics.main(["--project", "p", "--store", str(store), "--runs", "5", "--split-runs", "5"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["shuffleTest"]["observed"] == 2 and out["storeUnchanged"] is True and out["thresholds"]["MIN_EXPECTED"] == 0
    assert store.read_bytes() == before and sorted(p.name for p in tmp_path.iterdir()) == ["real-store.json"]
