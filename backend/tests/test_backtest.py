"""Backtest on the recorded corpus, offline: frozen map, ground truth from later papers, baselines, ablations."""

from __future__ import annotations

import asyncio
import csv
import json
from datetime import date
from pathlib import Path

import pytest

from backend.llm.router import LLMRouter, set_router
from backend.store.mongo import get_db
from backend.tests.fakes import load_corpus
from backend.tests.test_pipeline_e2e import DIMS
from eval import backtest
from eval.baselines import BASELINES, ablations, legacy, linkpred, plain, run_baseline
from eval.baselines.common import BaselineEnv, cell_key, parse_cells, valid_cell
from eval.baselines.leakage import LeakageRouter, check_cutoff, leakage_router_from_env

CUT = "2025-06-01"
EPISODE = backtest.Episode(
    name="halluc-test",
    topic="hallucination in large language models",
    goal="find gaps",
    dims=DIMS,
    window=(2019, 2025),
    cutoff=date(2025, 6, 1),
)


def _cells_answer(*pairs):
    return {"cells": [{"dimA": "method", "valA": a, "dimB": "task", "valB": b} for a, b in pairs]}


@pytest.fixture
def overrides(fake_llm):
    fake_llm.overrides.update(
        {
            "baseline.legacy_gaps": lambda s, p, sc: {"gaps": ["Retrieval has not been applied to dialogue.", "Fine-tuning for summarization is unclear."]},
            "baseline.map_gaps": lambda s, p, sc: _cells_answer(("retrieval", "dialogue"), ("fine-tuning", "summarization"), ("nonsense", "qa")),
            "baseline.plain": lambda s, p, sc: _cells_answer(("prompting", "dialogue"), ("uncertainty", "qa"), ("uncertainty", "qa")),
            "ablation.opinion": lambda s, p, sc: {"verdict": "closed", "paper": 1, "why": "The first paper studies both."},
        }
    )
    return fake_llm


def test_episode_files_load():
    names = {p.stem: backtest.load_episode(p) for p in backtest.EPISODES.glob("*.json")}
    assert {e.cutoff.isoformat() for e in names.values()} == {"2022-01-01", "2023-01-01", "2024-01-01"}
    for ep in names.values():
        assert ep.name in names and len(ep.dims) >= 2


def test_add_months():
    assert backtest.add_months(date(2023, 1, 1), 24) == date(2025, 1, 1)
    assert backtest.add_months(date(2023, 1, 31), 1) == date(2023, 2, 28)


def test_full_episode(tmp_path, overrides):
    res = asyncio.run(
        backtest.run_episode(
            EPISODE, out_root=tmp_path, horizon_months=12, baselines=["legacy", "plain", "linkpred"],
            ablations=["no-prior-work", "llm-opinion", "citation-sampling"], log=lambda *_: None,
        )
    )
    # The map holds nothing from after the cutoff.
    db = get_db()
    pid = "bt-halluc-test-standard"
    corpus = {p["id"]: p for p in load_corpus()}
    mapped = list(db.papers.find({"projectId": pid}))
    assert mapped and all(corpus[p["id"]]["publicationDate"] <= CUT for p in mapped)
    assert all(p["year"] <= 2025 for p in mapped)
    assert any(corpus[i]["publicationDate"] > CUT for i in corpus), "corpus must hold post-cutoff papers"

    # Ground truth uses only later papers.
    gt = json.loads((tmp_path / "halluc-test" / "ground_truth.json").read_text())
    assert gt["end"] == "2026-06-01"
    later = corpus
    dates = [c["fillDate"] for c in gt["cells"].values() if c["filled"]]
    assert dates and all(CUT < d <= "2026-06-01" for d in dates)
    for c in gt["cells"].values():
        for p in c["fillingPapers"]:
            assert later[p["id"]]["publicationDate"] > CUT

    assert set(res["methods"]) == {
        "pipeline", "ablation:no-prior-work", "ablation:llm-opinion", "ablation:citation-sampling",
        "baseline:legacy", "baseline:plain", "baseline:linkpred",
    }
    pipe = res["methods"]["pipeline"]
    assert pipe["predictions"] and pipe["predictions"][0]["rank"] == 1
    m = pipe["metrics"]
    assert 0 <= m["hit_at_k"] <= 1 and 0 <= m["precision_at_k"] <= 1
    assert m["n_calibrated"] > 0 and 0 <= m["brier"] <= 1
    # Baselines return ranked, valid cells (the invalid and the repeated one are dropped).
    plain_keys = [p["key"] for p in res["methods"]["baseline:plain"]["predictions"]]
    assert plain_keys == ["method=prompting|task=dialogue", "method=uncertainty|task=qa"]
    legacy_keys = [p["key"] for p in res["methods"]["baseline:legacy"]["predictions"]]
    assert legacy_keys[0] == "method=retrieval|task=dialogue"
    # No-prior-work ranks by detector score alone.
    scores = [p["detectorScore"] for p in res["methods"]["ablation:no-prior-work"]["predictions"]]
    assert scores == sorted(scores, reverse=True)

    rows = list(csv.DictReader((tmp_path / "halluc-test" / "predictions_pipeline.csv").open()))
    assert rows and {"rank", "p_open", "filled", "fill_date"} <= set(rows[0])

    out = backtest.summarize(tmp_path)
    assert (tmp_path / "summary.csv").exists() and (tmp_path / "reliability.csv").exists()
    md = (tmp_path / "summary.md").read_text()
    assert "baseline:plain" in md and "ALL (1)" in md
    assert any(r["episode"].startswith("ALL") and r["method"] == "pipeline" for r in out)


def test_ground_truth_cached(tmp_path, overrides):
    asyncio.run(backtest.run_episode(EPISODE, out_root=tmp_path, horizon_months=12, log=lambda *_: None))
    calls = len(overrides.calls)
    asyncio.run(backtest.run_episode(EPISODE, out_root=tmp_path, horizon_months=12, log=lambda *_: None))
    # The second run reuses the stored ground truth and the response cache.
    assert len(overrides.calls) == calls


def test_score_method():
    preds = [
        {"rank": i, "key": f"c{i}", "pOpen": p, "filled": f, "fillDate": d, "studiedAtT": s}
        for i, (p, f, d, s) in enumerate(
            [(0.9, True, "2023-02-01", True), (0.8, False, None, False), (0.7, True, "2023-04-11", False), (0.4, False, None, False)], 1
        )
    ]
    m = backtest.score_method(preds, date(2023, 1, 1), k=3)
    assert m["hit_at_k"] == 1.0 and m["precision_at_k"] == pytest.approx(2 / 3)
    assert m["precision_at_k_novel"] == pytest.approx(1 / 3)
    assert m["ttf_days"] == [31.0, 100.0] and m["median_ttf_days"] == 65.5
    assert m["brier"] == pytest.approx((0.81 + 0.04 + 0.49 + 0.36) / 4)


def test_linkpred_ranks_empty_cells():
    papers = [{"facets": {"method": "a", "task": "x"}}] * 3 + [
        {"facets": {"method": "a", "task": "y"}},
        {"facets": {"method": "b", "task": "x"}},
    ]
    dims = [
        {"id": "method", "name": "M", "values": [{"id": "a", "label": "A"}, {"id": "b", "label": "B"}]},
        {"id": "task", "name": "T", "values": [{"id": "x", "label": "X"}, {"id": "y", "label": "Y"}]},
    ]
    scored = linkpred.score_cells(papers, dims)
    assert [cell_key(c, dims) for c, _ in scored] == ["method=b|task=y"]
    assert scored[0][1] > 0


def test_cell_parsing():
    assert valid_cell(DIMS, "task", "qa", "method", "retrieval") == {"method": "retrieval", "task": "qa"}
    assert valid_cell(DIMS, "task", "qa", "task", "dialogue") is None
    assert parse_cells(DIMS, _cells_answer(("retrieval", "qa"), ("retrieval", "qa")), 5) == [{"method": "retrieval", "task": "qa"}]


def test_baseline_registry():
    assert set(BASELINES) == {"legacy", "plain", "linkpred"}
    with pytest.raises(KeyError):
        asyncio.run(run_baseline("nope", None))  # type: ignore[arg-type]


def test_leakage_router_keeps_cache_apart(fake_llm):
    from backend.tests.fakes import FakeProvider
    from backend.llm.router import _cache_key

    prompts = {"task": "baseline.plain"}
    fake_llm.overrides["baseline"] = lambda s, p, sc: {"cells": []}
    other = FakeProvider({"baseline": lambda s, p, sc: {"cells": []}})
    schema = {"type": "object", "properties": {"cells": {"type": "array"}}, "required": ["cells"]}
    shared = LLMRouter([fake_llm])
    leak = LeakageRouter(None, model="llama-3.1-8b")
    leak.providers = [other]

    async def go():
        await shared.json(task="baseline.plain", system="TASK: baseline.plain\nx", prompt="p", schema=schema)
        await leak.json(task="baseline.plain", system="TASK: baseline.plain\nx", prompt="p", schema=schema)

    asyncio.run(go())
    assert other.calls, "the leakage router must not reuse the shared router's cached answer"
    cached = {d["task"] for d in get_db().llm_cache.find()}
    assert cached == {"baseline.plain", "baseline.plain@leak:llama-3.1-8b"}
    assert _cache_key("a", "b", "c", None)


def test_leakage_config(monkeypatch):
    monkeypatch.delenv("LEAKAGE_PROVIDER_URL", raising=False)
    with pytest.raises(RuntimeError):
        leakage_router_from_env()
    monkeypatch.setenv("LEAKAGE_PROVIDER_URL", "http://localhost:8001/v1/")
    monkeypatch.setenv("LEAKAGE_MODEL", "meta-llama/Llama-3.1-8B-Instruct")
    router = leakage_router_from_env()
    assert router.providers[0].base_url == "http://localhost:8001/v1"
    check_cutoff(date(2024, 1, 1), date(2023, 12, 31))
    with pytest.raises(RuntimeError):
        check_cutoff(date(2023, 1, 1), date(2023, 12, 31))


def test_dry_run_prints_plan(capsys):
    path = backtest.EPISODES / "llm-hallucination-detection.json"
    assert backtest.main(["run", str(path), "--dry-run", "--baselines", "all", "--ablations", "all"]) == 0
    out = capsys.readouterr().out
    assert "OpenAlex requests" in out and "LLM calls" in out and "2026-01-01" in out


def test_early_cutoff_freezes_the_map(tmp_path, overrides):
    """With the corpus's thin early years the map is sparse, but nothing after the cutoff may enter it."""
    ep = backtest.Episode("early", "hallucination in large language models", "", DIMS, (2019, 2025), date(2023, 1, 1))
    res = asyncio.run(backtest.run_episode(ep, out_root=tmp_path, log=lambda *_: None))
    corpus = {p["id"]: p for p in load_corpus()}
    papers = list(get_db().papers.find({"projectId": "bt-early-standard"}))
    assert papers and all(corpus[p["id"]]["publicationDate"] <= "2023-01-01" for p in papers)
    assert res["horizonEnd"] == "2025-01-01" and "pipeline" in res["methods"]


def test_ground_truth_cache_is_ignored_when_dims_or_matcher_change(tmp_path, overrides):
    path = tmp_path / "ground_truth.json"
    end = date(2026, 6, 1)

    def write(**over):
        saved = {"cutoff": "2025-06-01", "end": "2026-06-01", "dimsHash": backtest.dims_hash(DIMS),
                 "matcher": backtest.MATCHER_VERSION, "cells": {"k": {"filled": True}}} | over
        path.write_text(json.dumps(saved))
        return backtest.GroundTruth(EPISODE, end, overrides, None, path).status

    assert write() == {"k": {"filled": True}}
    assert write(dimsHash=backtest.dims_hash(DIMS[:1])) == {}
    assert write(matcher="old") == {}
    assert write(dimsHash=None) == {}  # a cache from before the hash was stored


def test_map_check_treats_undated_cutoff_year_papers_as_late():
    cut = date(2025, 6, 1)
    assert backtest._before_cutoff({"publicationDate": "2025-06-01", "year": 2025}, cut)
    assert not backtest._before_cutoff({"publicationDate": "2025-06-02", "year": 2025}, cut)
    assert not backtest._before_cutoff({"publicationDate": "", "year": 2025}, cut)
    assert backtest._before_cutoff({"publicationDate": "", "year": 2024}, cut)
