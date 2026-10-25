"""Baseline (b): a plain language model with no retrieval.

It gets the topic and the dimensions and names the 10 most promising
unstudied combinations. Nothing from the literature is shown to it.
"""

from __future__ import annotations

from backend.llm.prompts import system
from eval.baselines.common import CELLS_SCHEMA, BaselineEnv, Cell, dims_text, parse_cells

BODY = """
You know a research field and its dimensions. Name the 10 most promising combinations of one value from each of
two different dimensions that, as far as you know, have not been studied yet but could be. Rank them best first.
Use only the dimension and value ids listed. Return them in "cells".
"""


async def rank_cells(env: BaselineEnv, limit: int = 10) -> list[Cell]:
    answer = await env.llm.json(
        task="baseline.plain",
        system=system("baseline.plain", BODY),
        prompt=f"Topic: {env.topic}\nGoal: {env.goal}\n\n{dims_text(env.dims)}",
        schema=CELLS_SCHEMA,
    )
    return parse_cells(env.dims, answer, limit)
