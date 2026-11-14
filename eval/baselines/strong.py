"""Router for the plain-LLM baseline: one strong model, no fallback.

The comparison "pipeline vs. a plain model" only means something if the plain
model is the strongest one available, not whatever free model answered first or
the cheap paid fallback (Haiku). So the baseline gets its own router that:

  * talks only to OpenRouter, with the one model named in BASELINE_PLAIN_MODEL;
  * never falls back to another provider or model (a failure is an error);
  * refuses a free model (":free") or a Haiku model, which are the pipeline's tiers;
  * keeps its cached answers apart from every other model's: the shared response
    cache key does not contain the model, so every task name gets the suffix
    "@strong:<model>" (the same idea as LeakageRouter's "@leak:<model>");
  * records the model that answered, which the backtest writes into results.json.

Settings (environment or .env):
  OPENROUTER_API_KEY    required (the same key the pipeline's paid fallback uses)
  BASELINE_PLAIN_MODEL  OpenRouter model id. Default DEFAULT_MODEL below.

The default id is NOT verified: OpenRouter's spelling of Anthropic models uses
dots and a vendor prefix (the pipeline's own fallback is "anthropic/claude-haiku-5.5"),
so "claude-fable-5-2" is expected to be "anthropic/claude-fable-5.2", but that must be
checked against https://openrouter.ai/api/v1/models before the live run. The
backtest CLI does this check before it spends anything (see `verify_listed`) and
stops with a clear message if the id is not listed. Under --model-cutoff the plain
baseline uses the leakage model instead and this router is not used.
"""

from __future__ import annotations

import os
from collections.abc import Callable

import httpx

from backend.llm.router import LLMError, LLMRouter, OpenAICompatible

OPENROUTER_URL = "https://openrouter.ai/api/v1"
# Strongest Claude model expected on OpenRouter as of 2026-11 (UNVERIFIED id, see module docstring).
DEFAULT_MODEL = "anthropic/claude-fable-5.2"


class BaselineModelUnavailable(RuntimeError):
    """The strong model cannot be used. The baseline must not fall back to another model."""


def check_allowed(model: str) -> None:
    low = model.lower()
    if not model.strip():
        raise BaselineModelUnavailable("BASELINE_PLAIN_MODEL is empty")
    if low.endswith(":free") or "haiku" in low:
        raise BaselineModelUnavailable(
            f"BASELINE_PLAIN_MODEL={model!r} is a free or Haiku-tier model; the plain baseline must run on the "
            "strongest model available (see eval/baselines/strong.py)"
        )


def fetch_listed_ids(api_key: str = "") -> set[str]:
    """Model ids OpenRouter lists right now. One live request; only the live run calls it."""
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    r = httpx.get(f"{OPENROUTER_URL}/models", headers=headers, timeout=30)
    r.raise_for_status()
    return {m["id"] for m in r.json().get("data", [])}


def verify_listed(model: str, api_key: str = "", fetch: Callable[[str], set[str]] | None = None) -> None:
    """Raise BaselineModelUnavailable unless OpenRouter lists `model`."""
    try:
        ids = (fetch or fetch_listed_ids)(api_key)
    except Exception as e:  # network, auth or format problems: the run must not start blind
        raise BaselineModelUnavailable(f"could not read OpenRouter's model list to verify {model!r}: {e}") from e
    if model not in ids:
        close = sorted(i for i in ids if i.startswith("anthropic/claude-"))[:15]
        raise BaselineModelUnavailable(
            f"{model!r} is not in OpenRouter's model list. Set BASELINE_PLAIN_MODEL to the exact id of the strongest "
            f"Claude model there. Anthropic models listed: {', '.join(close) or 'none'}"
        )


class StrongRouter(LLMRouter):
    """One provider, one model, no fallback; cache entries tagged with the model."""

    def __init__(self, provider: OpenAICompatible, *, model: str = "", use_cache: bool = True):
        super().__init__([provider], use_cache=use_cache)
        self.model_id = model or provider.model
        self.answered: set[str] = set()  # models that supplied answers (fresh or from this model's cache)

    async def _call(self, task, *args):
        try:
            out = await super()._call(f"{task}@strong:{self.model_id}", *args)
        except LLMError as e:
            raise BaselineModelUnavailable(
                f"the plain baseline's model {self.model_id!r} did not answer and there is no fallback: {e}"
            ) from e
        self.answered.add(self.model_id)
        return out


def strong_router_from_env(*, verify: bool = False, fetch: Callable[[str], set[str]] | None = None) -> StrongRouter:
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key or key.startswith("your_"):
        raise BaselineModelUnavailable("the plain baseline needs OPENROUTER_API_KEY (it runs on a paid Claude model via OpenRouter)")
    model = os.environ.get("BASELINE_PLAIN_MODEL", "").strip() or DEFAULT_MODEL
    check_allowed(model)
    if verify:
        verify_listed(model, key, fetch)
    provider = OpenAICompatible(name=f"openrouter:{model}", base_url=OPENROUTER_URL, api_key=key, model=model)
    return StrongRouter(provider)


def describe(router) -> dict:
    """What to record in results.json about the model behind a baseline router."""
    if isinstance(router, StrongRouter):
        return {"router": "strong", "model": router.model_id, "answered": sorted(router.answered)}
    if hasattr(router, "model_id"):  # LeakageRouter
        return {"router": "leakage", "model": router.model_id}
    return {"router": "shared", "model": None, "providers": [p.model for p in router.providers]}
