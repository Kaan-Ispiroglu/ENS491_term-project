"""Router for the leakage control: an open-weight model whose training data ends before the cutoff.

Configure an OpenAI-compatible endpoint (for example vLLM serving Llama 3.1 8B):
  LEAKAGE_PROVIDER_URL   base URL ending in /v1
  LEAKAGE_MODEL          model name the endpoint serves
  LEAKAGE_API_KEY        optional (default "EMPTY")
  LEAKAGE_TRAINED_UNTIL  last date of the model's training data (default 2023-12-31)
  LEAKAGE_CONCURRENCY    parallel requests (default 8)
"""

from __future__ import annotations

import os
from datetime import date

from backend.llm.router import LLMRouter, OpenAICompatible


class LeakageRouter(LLMRouter):
    """Only the named model answers, and cached answers are kept apart by model.

    The shared response cache key does not include the model, so without the
    suffix below an answer from a newer model could be served as if the old
    model had given it, which would defeat the control.
    """

    def __init__(self, provider: OpenAICompatible | None = None, *, model: str = "", use_cache: bool = True):
        super().__init__([provider] if provider is not None else [], use_cache=use_cache)
        self.model_id = model or (provider.model if provider is not None else "")

    async def _call(self, task, *args):
        return await super()._call(f"{task}@leak:{self.model_id}", *args)


def trained_until() -> date:
    return date.fromisoformat(os.environ.get("LEAKAGE_TRAINED_UNTIL", "2023-12-31"))


def leakage_router_from_env() -> LeakageRouter:
    url = os.environ.get("LEAKAGE_PROVIDER_URL", "").strip()
    model = os.environ.get("LEAKAGE_MODEL", "").strip()
    if not url or not model:
        raise RuntimeError("set LEAKAGE_PROVIDER_URL and LEAKAGE_MODEL to use --model-cutoff (see eval/README.md)")
    provider = OpenAICompatible(
        name=f"leakage:{model}",
        base_url=url.rstrip("/"),
        api_key=os.environ.get("LEAKAGE_API_KEY", "EMPTY"),
        model=model,
        concurrency=int(os.environ.get("LEAKAGE_CONCURRENCY", "8")),
    )
    return LeakageRouter(provider)


def check_cutoff(cutoff: date, model_trained_until: date) -> None:
    """The control only means something if the model has seen nothing from after the cutoff."""
    if cutoff <= model_trained_until:
        raise RuntimeError(
            f"the model's training data runs until {model_trained_until}, which is not before the episode cutoff "
            f"{cutoff}; pick an episode with a later cutoff (or another model)"
        )
