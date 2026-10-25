"""Baselines for the forecasting backtest. Each returns a ranked list of cells (best first).

  legacy    top-5 abstracts -> one model call listing gaps as free text -> mapped to cells
  plain     a model without retrieval names the 10 most promising unstudied combinations
  linkpred  link prediction on the facet co-occurrence graph of the frozen map
"""

from __future__ import annotations

from typing import Awaitable, Callable

from eval.baselines import legacy, linkpred, plain
from eval.baselines.common import BaselineEnv, Cell

BASELINES: dict[str, Callable[..., Awaitable[list[Cell]]]] = {
    "legacy": legacy.rank_cells,
    "plain": plain.rank_cells,
    "linkpred": linkpred.rank_cells,
}


async def run_baseline(name: str, env: BaselineEnv, limit: int = 10) -> list[Cell]:
    if name not in BASELINES:
        raise KeyError(f"unknown baseline {name!r}; choose from {', '.join(BASELINES)}")
    return await BASELINES[name](env, limit)
