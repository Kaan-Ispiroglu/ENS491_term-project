"""Baseline (a): the old ResearchLens pipeline.

The legacy server searched the topic, read the top 5 abstracts and asked a
model for the gaps they state (analyze.py, commit 29af7f3). Its output is free
text, so a second call maps each gap to the nearest cell of the episode's
dimensions; that lets the same filled / not-filled check score it.
"""

from __future__ import annotations

from typing import Any

from backend.llm.prompts import system
from eval.baselines.common import CELLS_SCHEMA, BaselineEnv, Cell, dims_text, parse_cells

TOP_PAPERS = 5
ABSTRACT_CHARS = 1500

GAPS_SCHEMA = {
    "type": "object",
    "properties": {"gaps": {"type": "array", "items": {"type": "string"}}},
    "required": ["gaps"],
}

GAPS_BODY = """
You are a research analyst specializing in academic literature analysis.
Read the abstracts and list the research gaps they point to: unresolved questions, methodological gaps,
under-studied settings and suggested future research directions. Each gap is one plain sentence.
Order the list from most to least promising.
"""

MAP_BODY = """
Each numbered research gap below is free text. Map each one to the single combination of two dimension
values that it is most about, using only the dimension and value ids listed. Return one entry per gap, in the
same order, in "cells". If a gap cannot be expressed as a combination of two values from different dimensions,
use the first listed value of the first two dimensions.
"""


async def rank_cells(env: BaselineEnv, limit: int = 10) -> list[Cell]:
    found = await env.openalex.search(env.topic, mode="keyword", years=env.window, until=env.until, per_page=25)
    papers = [p for p in found if (p.get("abstract") or "").strip()][:TOP_PAPERS]
    if not papers:
        return []
    listing = "\n\n".join(
        f"PAPER {i}: {p['title']} ({p.get('year')})\n{p['abstract'][:ABSTRACT_CHARS]}" for i, p in enumerate(papers, 1)
    )
    out: dict[str, Any] = await env.llm.json(
        task="baseline.legacy_gaps",
        system=system("baseline.legacy_gaps", GAPS_BODY),
        prompt=f"Topic: {env.topic}\n\n{listing}",
        schema=GAPS_SCHEMA,
    )
    gaps = [g.strip() for g in out.get("gaps") or [] if isinstance(g, str) and g.strip()][:limit]
    if not gaps:
        return []
    numbered = "\n".join(f"{i}. {g}" for i, g in enumerate(gaps, 1))
    mapped = await env.llm.json(
        task="baseline.map_gaps",
        system=system("baseline.map_gaps", MAP_BODY),
        prompt=f"Topic: {env.topic}\n\n{dims_text(env.dims)}\n\nGaps:\n{numbered}",
        schema=CELLS_SCHEMA,
    )
    return parse_cells(env.dims, mapped, limit)
