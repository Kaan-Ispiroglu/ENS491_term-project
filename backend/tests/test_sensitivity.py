"""eval.sensitivity: sampling, arithmetic, no-write and no-network guarantees. Offline."""

from __future__ import annotations

import asyncio
import hashlib
import json
import socket

import pytest

from backend.store import mongo
from backend.store.mongo import get_db
from backend.tests.test_backtest import EPISODE
from eval import backtest, readonly, sensitivity


def inv(counts):
    """An inventory whose cells hold the given numbers of papers."""
    return [{"cell": {"a": f"x{i}", "b": f"y{i}"}, "n": n, "stratum": sensitivity.stratum_of(n)} for i, n in enumerate(counts)]


def test_strata_boundaries():
    assert [sensitivity.stratum_of(n) for n in (1, 2, 3, 4, 9, 10, 40)] == ["1", "2-3", "2-3", "4-9", "4-9", "10+", "10+"]


def test_sampling_is_stratified_and_deterministic():
    inventory = inv([1] * 3 + [2] * 20 + [5] * 20 + [12] * 20)
    s = sensitivity.sample_cells(inventory, 8, seed=7)
    by = {k: sum(c["stratum"] == k for c in s) for k in ("1", "2-3", "4-9", "10+")}
    assert by == {"1": 2, "2-3": 2, "4-9": 2, "10+": 2}  # 8 // 4 each
    assert s == sensitivity.sample_cells(inventory, 8, seed=7)
    assert s != sensitivity.sample_cells(inventory, 8, seed=8)
    # Fewer when a stratum is small; 30 spreads as 8, 8, 7, 7.
    assert sum(c["stratum"] == "1" for c in sensitivity.sample_cells(inventory, 30)) == 3
    big = inv([1] * 20 + [2] * 20 + [5] * 20 + [12] * 20)
    assert [sum(c["stratum"] == k for c in sensitivity.sample_cells(big, 30)) for k in ("1", "2-3", "4-9", "10+")] == [8, 8, 7, 7]


def test_inventory_counts_choice_cells_of_usable_dims():
    dims = [
        {"id": "a", "name": "A", "values": [{"id": "a1", "label": "One"}, {"id": "a2", "label": "Other"}]},
        {"id": "b", "name": "B", "values": [{"id": "b1", "label": "Uno"}, {"id": "b2", "label": "Dos"}]},
        {"id": "c", "name": "C", "values": [{"id": "c1", "label": "Rare"}]},
    ]
    f = lambda a, b, **kw: {"relevant": True, "facets": {"a": a, "b": b, **kw}}  # noqa: E731
    papers = [f("a1", "b1"), f("a1", "b1"), f("a1", "b2"), f("a2", "b1"), {"relevant": True, "facets": {"a": "a1"}}, {"relevant": False, "facets": {"a": "a1", "b": "b1"}}]
    got = {(tuple(sorted(c["cell"].items())), c["n"], c["stratum"]) for c in sensitivity.cell_inventory(papers, dims)}
    # "Other" is a catch-all, so (a2, *) is not a choice cell; the irrelevant and one-value papers do not count; c is too sparse.
    assert got == {((("a", "a1"), ("b", "b1")), 2, "2-3"), ((("a", "a1"), ("b", "b2")), 1, "1")}


def row(stratum, verdict, error=None):
    return {"stratum": stratum, "verdict": verdict, "error": error}


def test_output_arithmetic_three_cells():
    rows = [row("1", "closed"), row("1", "open"), row("2-3", "partial")]
    res = sensitivity.summarize(rows)
    one = res["strata"]["1"]
    assert (one["n"], one["closed"], one["partial"], one["open"], one["rate"]) == (2, 1, 0, 1, 0.5)
    # Wilson 95% for 1 of 2: centre 0.5, half-width 1.96 * sqrt(0.125 + 0.2401) / 2.9208 = 0.4055.
    assert one["low"] == pytest.approx(0.0945, abs=1e-3) and one["high"] == pytest.approx(0.9055, abs=1e-3)
    assert res["strata"]["2-3"]["partial"] == 1 and res["strata"]["2-3"]["rate"] == 0
    assert res["strata"]["10+"]["rate"] is None
    # Only 2 cells in stratum 1, so s falls back to strata 1 and 2-3 pooled: 1 closed of 3.
    assert res["s"]["n"] == 3 and res["s"]["rate"] == pytest.approx(1 / 3) and "pooled" in res["s"]["basis"]


def test_s_uses_the_one_paper_stratum_when_it_has_ten_cells():
    rows = [row("1", "closed")] * 4 + [row("1", "open")] * 6 + [row("2-3", "closed")] * 5
    s = sensitivity.summarize(rows)["s"]
    assert (s["n"], s["closed"], s["basis"]) == (10, 4, "stratum 1")


def test_failed_cells_are_counted_apart():
    res = sensitivity.summarize([row("1", "closed"), row("1", None, error="boom")])
    assert res["strata"]["1"]["n"] == 1 and res["strata"]["1"]["errors"] == 1


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def stored_map(tmp_path):
    """Build a small map offline and snapshot it to a file, standing in for data/store.json."""
    pid = backtest.create_project(EPISODE, "sens")
    asyncio.run(backtest.run_build(pid, "2026-01-01", ["harvest", "screen", "extract", "coverage"]))
    path = tmp_path / "real" / "store.json"
    mongo.save_snapshot(get_db(), path)
    return pid, path


def test_dry_run_is_offline_and_leaves_the_store_alone(stored_map, tmp_path, monkeypatch, capsys, fake_llm, fake_openalex):
    pid, path = stored_map
    before = _sha(path)
    calls = len(fake_llm.calls)

    def no_net(*a, **k):
        raise AssertionError("dry run touched the network")

    monkeypatch.setattr(socket.socket, "connect", no_net)
    out_dir = tmp_path / "out"
    assert sensitivity.main(["run", "--project", pid, "--n", "8", "--dry-run", "--store", str(path), "--out", str(out_dir)]) == 0
    out = capsys.readouterr().out
    assert "OpenAlex requests <=" in out and "LLM calls <=" in out and "estimated cost (upper bound)" in out and "$" in out
    assert len(fake_llm.calls) == calls  # no model call
    assert _sha(path) == before and not out_dir.exists()


def test_live_run_on_fakes_never_offers_the_maps_own_papers_and_never_writes_the_store(stored_map, tmp_path, monkeypatch):
    pid, path = stored_map
    before = _sha(path)
    mapped = {p["id"] for p in get_db().papers.find({"projectId": pid, "relevant": True}) if len(p.get("facets") or {}) >= 2}
    assert mapped
    out_dir = tmp_path / "out"
    assert sensitivity.main(["run", "--project", pid, "--n", "8", "--store", str(path), "--out", str(out_dir)]) == 0
    res = json.loads((out_dir / f"sensitivity_{pid}.json").read_text())
    assert res["rows"] and res["storeUnchanged"] is True
    assert all(r["verdict"] in {"closed", "partial", "open"} for r in res["rows"])
    seen = {i for r in res["rows"] for i in r["candidateIds"]}
    assert seen, "the fake search returned nothing, so the exclusion check proves nothing"
    assert not seen & mapped, "a paper on the map was offered as prior work for its own cell"
    assert sum(r["n"] for r in res["strata"].values()) == len(res["rows"])
    assert _sha(path) == before
    # The app's own database is back in place and was not given the scratch gaps.
    assert get_db().gaps.count_documents({"kind": "empty-cell", "verdict": "unverified", "detectorScore": 0.5}) == 0


def test_isolated_redirects_snapshots_and_restores(monkeypatch, tmp_path):
    from backend.config import get_settings

    real = tmp_path / "real.json"
    monkeypatch.setenv("STORE_SNAPSHOT", str(real))
    get_settings.cache_clear()
    with readonly.isolated() as scratch:
        assert scratch != real and get_settings().snapshot_path == scratch and not get_settings().mongodb_uri
        mongo.save_snapshot(get_db())  # a stray save lands in the temp path
        assert scratch.exists() and not real.exists()
    assert get_settings().snapshot_path == real
