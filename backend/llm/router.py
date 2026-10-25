"""Multi-provider LLM router with JSON-schema output and a response cache.

Every call names a `task` (for logs and the cache) and, for structured output,
a JSON schema. Providers are tried in order; a provider that rate-limits or
fails is cooled down and the next one is used. Responses are cached by a hash
of (task, system, prompt, schema), so re-running a build, a test or an
evaluation never pays twice for the same question.

Providers (each enabled by its API key):
  cerebras, groq, nvidia, mistral, openrouter: OpenAI-compatible chat completions
  gemini: Google generateContent

Tests swap the providers for a FakeProvider (see backend/tests/fakes.py).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Protocol

import httpx
import jsonschema

from backend.store.mongo import get_db

log = logging.getLogger(__name__)


class LLMError(RuntimeError):
    pass


class RateLimited(LLMError):
    def __init__(self, msg: str, retry_after: float = 30.0):
        super().__init__(msg)
        self.retry_after = retry_after


class Unavailable(LLMError):
    """Billing, auth or a retired model: no point retrying soon."""


_DEAD = {401, 402, 403, 404, 410}


class Provider(Protocol):
    name: str
    model: str

    async def complete(self, system: str, prompt: str, schema: dict | None, temperature: float) -> str: ...


# ── OpenAI-compatible providers ──────────────────────────────────────────────


@dataclass
class OpenAICompatible:
    name: str
    base_url: str
    api_key: str
    model: str
    # Whether the endpoint accepts response_format json_schema; falls back to json_object.
    json_schema: bool = True
    concurrency: int = 4
    _sem: asyncio.Semaphore = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._sem = asyncio.Semaphore(self.concurrency)

    async def complete(self, system: str, prompt: str, schema: dict | None, temperature: float) -> str:
        if schema is not None and not self.json_schema:
            system = f"{system}\n\nReturn one JSON object that validates against this JSON schema:\n{json.dumps(schema)}"
        messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
        body: dict[str, Any] = {"model": self.model, "messages": messages, "temperature": temperature}
        if schema is not None:
            if self.json_schema:
                body["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {"name": "output", "schema": schema, "strict": False},
                }
            else:
                body["response_format"] = {"type": "json_object"}
        async with self._sem, httpx.AsyncClient(timeout=120) as client:
            r = await client.post(
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json=body,
            )
        if r.status_code == 429:
            raise RateLimited(f"{self.name} 429", _retry_after(r))
        if r.status_code == 400 and schema is not None and self.json_schema:
            # Some models reject json_schema; retry once with plain JSON mode.
            self.json_schema = False
            return await self.complete(system, prompt, schema, temperature)
        if r.status_code in _DEAD:
            raise Unavailable(f"{self.name} HTTP {r.status_code}: {r.text[:200]}")
        if r.status_code >= 400:
            raise LLMError(f"{self.name} HTTP {r.status_code}: {r.text[:300]}")
        data = r.json()
        try:
            return data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError) as e:
            raise LLMError(f"{self.name} malformed response: {str(data)[:300]}") from e


@dataclass
class Gemini:
    api_key: str
    model: str
    name: str = "gemini"
    concurrency: int = 4
    _sem: asyncio.Semaphore = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._sem = asyncio.Semaphore(self.concurrency)

    async def complete(self, system: str, prompt: str, schema: dict | None, temperature: float) -> str:
        config: dict[str, Any] = {"temperature": temperature}
        if schema is not None:
            config["responseMimeType"] = "application/json"
            config["responseJsonSchema"] = schema
        body = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": config,
        }
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        async with self._sem, httpx.AsyncClient(timeout=120) as client:
            r = await client.post(url, params={"key": self.api_key}, json=body)
        if r.status_code == 429:
            raise RateLimited("gemini 429", _retry_after(r, 60))
        if r.status_code in _DEAD:
            raise Unavailable(f"{self.name} HTTP {r.status_code}: {r.text[:200]}")
        if r.status_code >= 400:
            raise LLMError(f"gemini HTTP {r.status_code}: {r.text[:300]}")
        data = r.json()
        try:
            return "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"])
        except (KeyError, IndexError) as e:
            raise LLMError(f"gemini malformed response: {str(data)[:300]}") from e


def _retry_after(r: httpx.Response, default: float = 30.0) -> float:
    try:
        return float(r.headers.get("retry-after", default))
    except ValueError:
        return default


def _models(var: str, default: str) -> list[str]:
    return [m.strip() for m in (os.environ.get(var) or default).split(",") if m.strip()]


def providers_from_env() -> list[Provider]:
    """Enabled providers in fallback order, one entry per (provider, model).

    Free tiers rate-limit per model, so listing several models per provider
    multiplies the usable quota. Override with e.g. GROQ_MODELS=a,b.
    """
    env = os.environ.get
    out: list[Provider] = []
    if env("GROQ_API_KEY"):
        for m in _models("GROQ_MODELS", "openai/gpt-oss-120b,openai/gpt-oss-20b"):
            out.append(OpenAICompatible(f"groq:{m}", "https://api.groq.com/openai/v1", env("GROQ_API_KEY", ""), m))
    if env("GEMINI_API_KEY"):
        for m in _models("GEMINI_MODELS", "gemini-2.5-flash,gemini-3-flash-preview,gemini-3.1-flash-lite"):
            out.append(Gemini(env("GEMINI_API_KEY", ""), m, name=f"gemini:{m}"))
    if env("CEREBRAS_API_KEY"):
        for m in _models("CEREBRAS_MODELS", "gpt-oss-120b"):
            out.append(OpenAICompatible(f"cerebras:{m}", "https://api.cerebras.ai/v1", env("CEREBRAS_API_KEY", ""), m))
    if env("MISTRAL_API_KEY"):
        for m in _models("MISTRAL_MODELS", "mistral-small-latest"):
            out.append(OpenAICompatible(f"mistral:{m}", "https://api.mistral.ai/v1", env("MISTRAL_API_KEY", ""), m, concurrency=1))
    # These two are used only when a model is named explicitly: NVIDIA's catalogue
    # changes often, and OpenRouter bills per token.
    if env("NVIDIA_API_KEY") and env("NVIDIA_MODELS"):
        for m in _models("NVIDIA_MODELS", ""):
            out.append(OpenAICompatible(f"nvidia:{m}", "https://integrate.api.nvidia.com/v1", env("NVIDIA_API_KEY", ""), m, concurrency=2))
    if env("OPENROUTER_API_KEY") and env("OPENROUTER_MODELS"):
        for m in _models("OPENROUTER_MODELS", ""):
            out.append(OpenAICompatible(f"openrouter:{m}", "https://openrouter.ai/api/v1", env("OPENROUTER_API_KEY", ""), m))
    return out


# ── Router ───────────────────────────────────────────────────────────────────


def _cache_key(task: str, system: str, prompt: str, schema: dict | None) -> str:
    raw = json.dumps([task, system, prompt, schema], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode()).hexdigest()


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def parse_json(text: str) -> Any:
    """Parse a model's JSON answer. Tolerates a code fence or prose around one object."""
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    stripped = _FENCE.sub("", text).strip()
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        pass
    start, end = stripped.find("{"), stripped.rfind("}")
    if start != -1 and end > start:
        return json.loads(stripped[start : end + 1])
    raise json.JSONDecodeError("no JSON object found", text, 0)


class LLMRouter:
    def __init__(self, providers: list[Provider] | None = None, use_cache: bool = True):
        self.providers = providers if providers is not None else providers_from_env()
        self.use_cache = use_cache
        self._cooldown: dict[str, float] = {}
        self.calls = 0  # real (uncached) calls made, for build stats
        self.cache_hits = 0

    def status(self) -> dict[str, Any]:
        now = time.monotonic()
        return {
            p.name: {"model": p.model, "coolingDown": max(0, round(self._cooldown.get(p.name, 0) - now))}
            for p in self.providers
        }

    async def json(
        self,
        *,
        task: str,
        system: str,
        prompt: str,
        schema: dict,
        temperature: float = 0.1,
        attempts: int = 3,
    ) -> Any:
        """Structured call. Returns parsed JSON valid against `schema`, or raises LLMError."""
        return await self._call(task, system, prompt, schema, temperature, attempts)

    async def text(self, *, task: str, system: str, prompt: str, temperature: float = 0.3, attempts: int = 3) -> str:
        return await self._call(task, system, prompt, None, temperature, attempts)

    async def _call(self, task, system, prompt, schema, temperature, attempts):
        key = _cache_key(task, system, prompt, schema)
        cache = get_db().llm_cache
        if self.use_cache:
            hit = cache.find_one({"_id": key})
            if hit is not None:
                self.cache_hits += 1
                return hit["response"]
        if not self.providers:
            raise LLMError("no LLM provider configured (set at least one API key in .env)")

        errors: list[str] = []
        for attempt in range(attempts):
            for provider in self._ordered():
                try:
                    raw = await provider.complete(system, prompt, schema, temperature)
                    self.calls += 1
                    result: Any = raw
                    if schema is not None:
                        result = parse_json(raw)
                        jsonschema.validate(result, schema)
                    if self.use_cache:
                        cache.replace_one(
                            {"_id": key},
                            {
                                "_id": key,
                                "task": task,
                                "provider": provider.name,
                                "model": provider.model,
                                "response": result,
                                "createdAt": datetime.now(timezone.utc),
                            },
                            upsert=True,
                        )
                    return result
                except Unavailable as e:
                    self._cooldown[provider.name] = time.monotonic() + 3600
                    errors.append(str(e))
                except RateLimited as e:
                    self._cooldown[provider.name] = time.monotonic() + min(e.retry_after, 120)
                    errors.append(str(e))
                except (json.JSONDecodeError, jsonschema.ValidationError) as e:
                    errors.append(f"{provider.name} invalid output: {str(e)[:200]}")
                except (LLMError, httpx.HTTPError) as e:
                    self._cooldown[provider.name] = time.monotonic() + 10
                    errors.append(f"{provider.name}: {str(e)[:200]}")
                log.warning("llm %s failed on %s: %s", task, provider.name, errors[-1])
            # Every provider failed this round; wait for the earliest cooldown.
            wait = min((t - time.monotonic() for t in self._cooldown.values()), default=1.0)
            await asyncio.sleep(max(1.0, min(wait, 60.0)) if attempt < attempts - 1 else 0)
        raise LLMError(f"{task}: all providers failed: {' | '.join(errors[-6:])}")

    def _ordered(self) -> list[Provider]:
        now = time.monotonic()
        ready = [p for p in self.providers if self._cooldown.get(p.name, 0) <= now]
        cooling = sorted((p for p in self.providers if p not in ready), key=lambda p: self._cooldown[p.name])
        return ready + cooling[:1] if not ready else ready


_router: LLMRouter | None = None


def get_router() -> LLMRouter:
    global _router
    if _router is None:
        _router = LLMRouter()
    return _router


def set_router(router: LLMRouter) -> None:
    global _router
    _router = router
