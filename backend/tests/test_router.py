"""LLM router: caching, fallback, schema checks, cool-downs. No network."""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from typing import Any

import pytest

from backend.llm.router import LLMError, LLMRouter, RateLimited, Unavailable, parse_json

SCHEMA = {
    "type": "object",
    "properties": {"ok": {"type": "boolean"}},
    "required": ["ok"],
}


@dataclass
class Scripted:
    """A provider that replays a list of outcomes: a string (returned) or an exception (raised)."""

    name: str
    outcomes: list[Any]
    model: str = "scripted-1"
    calls: int = 0
    seen: list[str] = field(default_factory=list)

    async def complete(self, system: str, prompt: str, schema: dict | None, temperature: float) -> str:
        self.calls += 1
        self.seen.append(prompt)
        out = self.outcomes.pop(0) if len(self.outcomes) > 1 else self.outcomes[0]
        if isinstance(out, Exception):
            raise out
        return out


def run(coro):
    return asyncio.run(coro)


def test_cache_hit_avoids_provider_call():
    provider = Scripted("a", ['{"ok": true}'])
    router = LLMRouter([provider])

    first = run(router.json(task="t.one", system="s", prompt="p", schema=SCHEMA))
    second = run(router.json(task="t.one", system="s", prompt="p", schema=SCHEMA))

    assert first == second == {"ok": True}
    assert provider.calls == 1
    assert router.cache_hits == 1


def test_cache_key_includes_task_and_prompt():
    provider = Scripted("a", ['{"ok": true}', '{"ok": false}'])
    router = LLMRouter([provider])

    run(router.json(task="t.one", system="s", prompt="p", schema=SCHEMA))
    other = run(router.json(task="t.one", system="s", prompt="q", schema=SCHEMA))

    assert other == {"ok": False}
    assert provider.calls == 2


def test_rate_limit_falls_back_to_second_provider():
    first = Scripted("a", [RateLimited("a 429", retry_after=0)])
    second = Scripted("b", ['{"ok": true}'])
    router = LLMRouter([first, second])

    result = run(router.json(task="t.rl", system="s", prompt="p", schema=SCHEMA))

    assert result == {"ok": True}
    assert first.calls == 1
    assert second.calls == 1


def test_invalid_json_falls_back_to_second_provider():
    first = Scripted("a", ["this is not json"])
    second = Scripted("b", ['```json\n{"ok": true}\n```'])
    router = LLMRouter([first, second])

    assert run(router.json(task="t.json", system="s", prompt="p", schema=SCHEMA)) == {"ok": True}
    assert first.calls == 1 and second.calls == 1


def test_schema_violation_falls_back_to_second_provider():
    first = Scripted("a", ['{"ok": "yes"}'])
    second = Scripted("b", ['{"ok": false}'])
    router = LLMRouter([first, second])

    assert run(router.json(task="t.schema", system="s", prompt="p", schema=SCHEMA)) == {"ok": False}
    assert first.calls == 1


def test_unavailable_provider_cools_down_for_an_hour():
    dead = Scripted("dead", [Unavailable("dead HTTP 402")])
    alive = Scripted("alive", ['{"ok": true}'])
    router = LLMRouter([dead, alive])

    run(router.json(task="t.dead", system="s", prompt="p1", schema=SCHEMA))
    run(router.json(task="t.dead", system="s", prompt="p2", schema=SCHEMA))

    assert dead.calls == 1  # never tried again while cooling down
    assert alive.calls == 2
    assert run(router._acquire(time.monotonic() + 1)) is alive
    assert router.status()["dead"]["coolingDown"] > 3000


def test_all_providers_failing_raises_llm_error():
    router = LLMRouter([Scripted("a", [LLMError("boom")])])

    with pytest.raises(LLMError, match="all providers failed"):
        run(router.json(task="t.fail", system="s", prompt="p", schema=SCHEMA, attempts=1))


def test_parse_json_tolerates_fences_and_prose():
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json('Here you go: {"a": 2} hope it helps') == {"a": 2}
    assert parse_json(json.dumps({"a": [1, 2]})) == {"a": [1, 2]}
    with pytest.raises(json.JSONDecodeError):
        parse_json("no object here")


def test_rate_limited_call_waits_for_the_provider_instead_of_failing():
    slow = Scripted("slow", [RateLimited("slow 429", retry_after=0.3), '{"ok": true}'])
    router = LLMRouter([slow], max_wait=5)

    start = time.monotonic()
    assert run(router.json(task="t.wait", system="s", prompt="p", schema=SCHEMA)) == {"ok": True}
    assert time.monotonic() - start >= 0.3
    assert slow.calls == 2


def test_requests_to_one_model_are_spaced():
    paced = Scripted("paced", ['{"ok": true}'] * 3)
    paced.min_interval = 0.2
    router = LLMRouter([paced], use_cache=False, max_wait=5)

    async def three():
        return await asyncio.gather(*(router.json(task="t.pace", system="s", prompt=f"p{i}", schema=SCHEMA) for i in range(3)))

    start = time.monotonic()
    run(three())
    assert time.monotonic() - start >= 0.4  # three requests need two gaps


class _Resp:
    def __init__(self, status: int, content: str = ""):
        self.status_code, self.text, self.headers = status, "bad request", {}
        self._content = content

    def json(self):
        return {"choices": [{"message": {"content": self._content}}]}


def _compat(monkeypatch, statuses):
    import httpx

    from backend.llm.router import OpenAICompatible

    seen: list[dict] = []

    class Client:
        def __init__(self, *a, **k): ...
        async def __aenter__(self): return self
        async def __aexit__(self, *a): return False

        async def post(self, url, headers=None, json=None):
            seen.append(json)
            return _Resp(*statuses.pop(0))

    monkeypatch.setattr(httpx, "AsyncClient", Client)
    return OpenAICompatible(base_url="http://x", api_key="k", model="m", name="p"), seen


def test_one_400_turns_structured_output_off_only_if_the_plain_retry_works(monkeypatch):
    p, seen = _compat(monkeypatch, [(400,), (200, '{"ok": true}')])
    assert run(p.complete("s", "p", SCHEMA, 0.0)) == '{"ok": true}'
    assert p.json_schema is False and seen[1]["response_format"] == {"type": "json_object"}


def test_400_on_the_plain_retry_too_keeps_structured_output_on(monkeypatch):
    p, _ = _compat(monkeypatch, [(400,), (400,)])
    with pytest.raises(LLMError):
        run(p.complete("s", "p", SCHEMA, 0.0))
    assert p.json_schema is True


def test_paid_tasks_go_to_the_paid_model_only(monkeypatch):
    monkeypatch.delenv("LLM_PAID_TASKS", raising=False)
    free = Scripted("groq:a", ['{"ok": true}'])
    paid = Scripted("openrouter:b", ['{"ok": false}'])
    router = LLMRouter([free, paid])
    assert run(router.json(task="recheck.value", system="s", prompt="p", schema=SCHEMA)) == {"ok": False}
    assert (free.calls, paid.calls) == (0, 1)
    # Other tasks keep the usual order, and their cached answers stay apart.
    assert run(router.json(task="extract.papers", system="s", prompt="p", schema=SCHEMA)) == {"ok": True}
    assert (free.calls, paid.calls) == (1, 1)


def test_paid_task_does_not_fall_back_to_a_free_model(monkeypatch):
    monkeypatch.delenv("LLM_PAID_TASKS", raising=False)
    free = Scripted("groq:a", ['{"ok": true}'])
    paid = Scripted("openrouter:b", [LLMError("down")])
    with pytest.raises(LLMError):
        run(LLMRouter([free, paid], max_wait=0.2).json(task="recheck.value", system="s", prompt="p2", schema=SCHEMA))
    assert free.calls == 0


def test_paid_task_reasks_an_answer_a_free_model_gave_earlier(monkeypatch):
    free = Scripted("groq:a", ['{"ok": true}'])
    monkeypatch.setenv("LLM_PAID_TASKS", "")
    assert run(LLMRouter([free]).json(task="recheck.value", system="s", prompt="p3", schema=SCHEMA)) == {"ok": True}
    monkeypatch.delenv("LLM_PAID_TASKS")
    paid = Scripted("openrouter:b", ['{"ok": false}'])
    assert run(LLMRouter([free, paid]).json(task="recheck.value", system="s", prompt="p3", schema=SCHEMA)) == {"ok": False}


def test_paid_task_uses_any_model_when_no_paid_one_is_configured(monkeypatch):
    monkeypatch.delenv("LLM_PAID_TASKS", raising=False)
    free = Scripted("groq:a", ['{"ok": true}'])
    assert run(LLMRouter([free]).json(task="recheck.value", system="s", prompt="p4", schema=SCHEMA)) == {"ok": True}
