"""The plain-LLM baseline runs on one strong model with no fallback (eval/baselines/strong.py). Offline."""

from __future__ import annotations

import asyncio
import json
import socket

import pytest

from backend.llm.router import LLMRouter
from backend.store.mongo import get_db
from backend.tests.fakes import FakeProvider
from backend.tests.test_backtest import EPISODE
from eval import backtest
from eval.baselines.leakage import LeakageRouter
from eval.baselines.strong import (
    DEFAULT_MODEL,
    BaselineModelUnavailable,
    StrongRouter,
    check_allowed,
    describe,
    strong_router_from_env,
    verify_listed,
)

SCHEMA = {"type": "object", "properties": {"cells": {"type": "array"}}, "required": ["cells"]}
SYS = "TASK: baseline.plain\nx"


def _strong(model="anthropic/claude-test-9", **kw):
    provider = FakeProvider(kw.pop("overrides", None))
    provider.model = model
    router = StrongRouter(provider, model=model)
    return router, provider


def test_cache_is_kept_apart_from_other_models():
    shared = LLMRouter([FakeProvider({"baseline": lambda s, p, sc: {"cells": []}})])
    strong, provider = _strong(overrides={"baseline": lambda s, p, sc: {"cells": [1]}})

    async def go():
        await shared.json(task="baseline.plain", system=SYS, prompt="p", schema=SCHEMA)
        return await strong.json(task="baseline.plain", system=SYS, prompt="p", schema=SCHEMA)

    assert asyncio.run(go()) == {"cells": [1]}  # not the shared router's cached {"cells": []}
    assert provider.calls
    assert {d["task"] for d in get_db().llm_cache.find()} == {"baseline.plain", "baseline.plain@strong:anthropic/claude-test-9"}
    assert strong.answered == {"anthropic/claude-test-9"}
    assert describe(strong) == {"router": "strong", "model": "anthropic/claude-test-9", "answered": ["anthropic/claude-test-9"]}


def test_two_strong_models_do_not_share_answers():
    a, pa = _strong("m/a", overrides={"baseline": lambda s, p, sc: {"cells": ["a"]}})
    b, pb = _strong("m/b", overrides={"baseline": lambda s, p, sc: {"cells": ["b"]}})

    async def go():
        return [
            await a.json(task="baseline.plain", system=SYS, prompt="p", schema=SCHEMA),
            await b.json(task="baseline.plain", system=SYS, prompt="p", schema=SCHEMA),
        ]

    assert asyncio.run(go()) == [{"cells": ["a"]}, {"cells": ["b"]}]


def test_failure_is_loud_not_a_fallback():
    from backend.llm.router import Unavailable

    class Dead(FakeProvider):
        async def complete(self, *a):
            raise Unavailable("openrouter HTTP 404: no such model")

    router = StrongRouter(Dead(), model="anthropic/claude-nope")
    with pytest.raises(BaselineModelUnavailable, match="claude-nope.*no fallback"):
        asyncio.run(router.json(task="baseline.plain", system=SYS, prompt="p", schema=SCHEMA))
    assert not router.answered


def test_weak_models_refused(monkeypatch):
    for bad in ("anthropic/claude-haiku-5.5", "some/model:free", ""):
        with pytest.raises(BaselineModelUnavailable):
            check_allowed(bad)
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    monkeypatch.setenv("BASELINE_PLAIN_MODEL", "anthropic/claude-haiku-5.5")
    with pytest.raises(BaselineModelUnavailable):
        strong_router_from_env()


def test_env_config(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(BaselineModelUnavailable, match="OPENROUTER_API_KEY"):
        strong_router_from_env()
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    monkeypatch.delenv("BASELINE_PLAIN_MODEL", raising=False)
    r = strong_router_from_env()
    assert r.model_id == DEFAULT_MODEL and len(r.providers) == 1 and r.providers[0].base_url == "https://openrouter.ai/api/v1"
    monkeypatch.setenv("BASELINE_PLAIN_MODEL", "anthropic/claude-opus-5.5")
    assert strong_router_from_env().model_id == "anthropic/claude-opus-5.5"


def test_verify_against_model_list():
    verify_listed("a/b", "k", lambda key: {"a/b", "c/d"})
    with pytest.raises(BaselineModelUnavailable, match="not in OpenRouter's model list"):
        verify_listed("a/missing", "k", lambda key: {"a/b", "anthropic/claude-x-1"})

    def boom(key):
        raise OSError("offline")

    with pytest.raises(BaselineModelUnavailable, match="could not read"):
        verify_listed("a/b", "k", boom)
    # verify=True goes through the injected fetch
    import os

    os.environ["OPENROUTER_API_KEY"] = "k"
    try:
        os.environ["BASELINE_PLAIN_MODEL"] = "z/q"
        with pytest.raises(BaselineModelUnavailable):
            strong_router_from_env(verify=True, fetch=lambda key: {"a/b"})
        assert strong_router_from_env(verify=True, fetch=lambda key: {"z/q"}).model_id == "z/q"
    finally:
        os.environ.pop("OPENROUTER_API_KEY")
        os.environ.pop("BASELINE_PLAIN_MODEL")


def _plain_answer(tag):
    return lambda s, p, sc: {"cells": [{"dimA": "method", "valA": "prompting", "dimB": "task", "valB": tag}]}


def test_episode_uses_strong_router_and_records_model(tmp_path, fake_llm):
    fake_llm.overrides["baseline.plain"] = _plain_answer("qa")  # the pipeline's router must NOT answer the plain task
    strong, provider = _strong(overrides={"baseline.plain": _plain_answer("dialogue")})
    res = asyncio.run(
        backtest.run_episode(
            EPISODE, out_root=tmp_path, horizon_months=12, baselines=["plain"], plain_llm=strong, log=lambda *_: None
        )
    )
    cell = res["methods"]["baseline:plain"]["predictions"][0]["cell"]
    assert cell == {"method": "prompting", "task": "dialogue"}
    assert [t for t, _ in provider.calls] == ["baseline.plain"]
    assert not any(t == "baseline.plain" for t, _ in fake_llm.calls)
    assert res["baselineModels"]["plain"]["model"] == "anthropic/claude-test-9"
    assert json.loads((tmp_path / EPISODE.name / "results.json").read_text())["baselineModels"]["plain"]["answered"]


def test_leakage_run_keeps_plain_on_the_leakage_model(tmp_path, fake_llm):
    leak_provider = FakeProvider({"baseline.plain": _plain_answer("summarization")})
    leak = LeakageRouter(None, model="llama-3.1-8b")
    leak.providers = [leak_provider]
    strong, strong_provider = _strong()
    res = asyncio.run(
        backtest.run_episode(
            EPISODE, out_root=tmp_path, horizon_months=12, baselines=["plain"], leakage=leak, plain_llm=strong,
            log=lambda *_: None,
        )
    )
    assert not strong_provider.calls
    assert ("baseline.plain" in [t for t, _ in leak_provider.calls])
    assert res["baselineModels"]["plain"] == {"router": "leakage", "model": "llama-3.1-8b"}


def test_default_plain_run_records_unpinned_shared_router(tmp_path, fake_llm):
    fake_llm.overrides["baseline.plain"] = _plain_answer("qa")
    res = asyncio.run(
        backtest.run_episode(EPISODE, out_root=tmp_path, horizon_months=12, baselines=["plain"], log=lambda *_: None)
    )
    assert res["baselineModels"]["plain"]["router"] == "shared"


def test_cli_stops_before_the_build_when_model_is_not_listed(monkeypatch, capsys):
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    monkeypatch.setenv("BASELINE_PLAIN_MODEL", "anthropic/claude-missing-1")
    monkeypatch.setattr("eval.baselines.strong.fetch_listed_ids", lambda key="": {"anthropic/claude-other-1"})

    async def boom(*a, **k):
        raise AssertionError("the build must not start")

    monkeypatch.setattr(backtest, "run_episode", boom)
    path = backtest.EPISODES / "llm-hallucination-detection.json"
    assert backtest.main(["run", str(path), "--baselines", "plain"]) == 2
    assert "not in OpenRouter's model list" in capsys.readouterr().err


def test_fake_handler_exists_for_baseline_tasks():
    p = FakeProvider()
    prompt = "Topic: t\n\nDIM method | Method\n  VALUE a | A\n  VALUE b | B\nDIM task | Task\n  VALUE x | X\n"
    out = json.loads(asyncio.run(p.complete("TASK: baseline.plain\nx", prompt, SCHEMA, 0.1)))
    assert out["cells"][0] == {"dimA": "method", "valA": "a", "dimB": "task", "valB": "x"}


def test_dry_run_is_offline_and_prints_cost(monkeypatch, capsys):
    def no_net(*a, **k):
        raise AssertionError("dry run touched the network")

    monkeypatch.setattr(socket.socket, "connect", no_net)
    path = backtest.EPISODES / "llm-hallucination-detection.json"
    assert backtest.main(["run", str(path), "--dry-run", "--baselines", "all", "--ablations", "all"]) == 0
    out = capsys.readouterr().out
    assert "estimated cost" in out and "$" in out


def test_estimate_cost_arithmetic():
    c = backtest.estimate_cost({"openalex": 1000, "llm": 175})
    assert c["openalex"] == pytest.approx(1.7)
    assert c["llm"] == pytest.approx(0.18, abs=0.001)
    assert c["openalexDays"] == pytest.approx(1.7)
