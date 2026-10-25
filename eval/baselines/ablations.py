"""Ablations of the pipeline, built without editing any stage.

Each replacement stage is a module registered in sys.modules under its own
name; the runner imports stages by name, so `stages=[..., "harvest_citations", ...]`
runs the replacement. `no-prior-work` needs no build at all: it re-ranks the
same gaps by detector score alone.
"""

from __future__ import annotations

import asyncio
import contextlib
import math
import sys
import types
from typing import Any, Iterator

from backend.llm.prompts import system
from backend.pipeline import harvest as real_harvest
from backend.pipeline import tribunal as real_tribunal
from backend.pipeline.base import StageContext, now
from backend.pipeline.confidence import UNCHECKED_P, load_priors
from backend.pipeline.detect import gap_id

ABLATIONS = ("no-prior-work", "citation-sampling", "llm-opinion")

# ── Citation-ranked sampling instead of year-stratified sampling ─────────────


async def _citation_harvest(ctx: StageContext) -> None:
    """The real harvest, except keyword search takes the most cited papers of the whole window."""
    h = real_harvest.Harvest(ctx)
    ctx.db.papers.delete_many({"projectId": ctx.project_id})
    target = ctx.settings.target_papers
    queries = await real_harvest.write_queries(ctx)
    await ctx.log(f"Generated {len(queries)} searches from your dimensions")
    per_page = max(10, math.ceil(1.5 * target / (len(queries) * 2)))
    for mode, channel, cap in (("keyword", "A", 100), ("semantic", "B", 50)):
        sort = "cited_by_count:desc" if mode == "keyword" else None
        results = await real_harvest.gather_bounded(
            ctx.openalex.search(q, mode=mode, years=ctx.window, until=ctx.until, per_page=min(per_page, cap), sort=sort)
            for q in queries
        )
        for q, papers in zip(queries, results):
            for p in papers:
                h.add(p, channel, q)
        h.flush()
        await ctx.count(found=len(h.papers))
    await real_harvest.snowball(ctx, h)
    h.prune(int(1.5 * target))
    ctx.db.papers.delete_many({"projectId": ctx.project_id, "_id": {"$nin": [d["_id"] for d in h.papers.values()]}})
    h.flush()
    await ctx.count(found=len(h.papers))
    await ctx.snapshot()
    await ctx.log(f"Collected {len(h.papers)} papers with abstracts")


# ── An opinion verdict instead of structured matching ────────────────────────

OPINION_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["open", "closed"]},
        "paper": {"type": "integer"},
        "why": {"type": "string"},
    },
    "required": ["verdict", "paper", "why"],
}

OPINION_BODY = """
Decide whether the combination of the two ideas has already been studied, judging from the numbered papers.
Answer "closed" if at least one paper studies the two together, otherwise "open". For "closed", give the number
of the paper that does; otherwise use 0. Add one short sentence of reasoning in "why".
"""


async def _opinion_check(ctx: StageContext, gap: dict[str, Any], map_papers: list[dict[str, Any]]) -> None:
    labels = real_tribunal.cell_labels(ctx.dims, gap["cell"])
    queries = await real_tribunal.write_queries(ctx.llm, labels, ctx.project["topic"])
    papers = await real_tribunal.gather_candidates(ctx, gap, labels, queries, map_papers)
    listing = "\n\n".join(
        f"[{i}] {p['title']} ({p.get('year')})\n{(p.get('abstract') or '')[:700]}" for i, p in enumerate(papers, 1)
    )
    out = await ctx.llm.json(
        task="ablation.opinion",
        system=system("ablation.opinion", OPINION_BODY),
        prompt=f"Topic: {ctx.project['topic']}\nIDEA_1: {labels[0]}\nIDEA_2: {labels[1]}\n\nPapers:\n{listing or '(none found)'}",
        schema=OPINION_SCHEMA,
    )
    verdict = "closed" if out["verdict"] == "closed" and papers else "open"
    best = papers[out["paper"] - 1] if verdict == "closed" and 1 <= out["paper"] <= len(papers) else None
    closed_by = real_tribunal.prior_work(best, out["why"].strip() or "Judged to study the combination.") if best else None
    ctx.db.gaps.update_one(
        {"_id": gap["_id"]},
        {"$set": {"tribunal": {"queries": queries, "candidates": [], "checkedAt": now().isoformat()}}},
    )
    ctx.db.gaps.update_one({"_id": gap["_id"]}, real_tribunal.apply_verdict(gap, verdict, closed_by, None))


async def _opinion_tribunal(ctx: StageContext) -> None:
    gaps = [
        g
        for g in ctx.db.gaps.find({"projectId": ctx.project_id, "kind": "empty-cell"})
        if len(g.get("cell") or {}) == 2 and not g.get("dismissed")
    ]
    gaps.sort(key=lambda g: -(g.get("detectorScore") or 0))
    gaps = gaps[: ctx.settings.tribunal_top_k]
    map_papers = ctx.mapped_papers()
    sem = asyncio.Semaphore(real_tribunal.CONCURRENCY)

    async def one(g: dict[str, Any]) -> None:
        async with sem:
            try:
                await _opinion_check(ctx, g, map_papers)
            except Exception:
                pass

    await asyncio.gather(*(one(g) for g in gaps))


def _module(name: str, run) -> types.ModuleType:
    mod = types.ModuleType(f"backend.pipeline.{name}")
    mod.run = run  # type: ignore[attr-defined]
    return mod


HARVEST_STAGE = "harvest_citations"
TRIBUNAL_STAGE = "tribunal_opinion"


@contextlib.contextmanager
def replacement_stages() -> Iterator[None]:
    """Make the replacement stages importable by the runner for the duration of a build."""
    mods = {HARVEST_STAGE: _module(HARVEST_STAGE, _citation_harvest), TRIBUNAL_STAGE: _module(TRIBUNAL_STAGE, _opinion_tribunal)}
    for name, mod in mods.items():
        sys.modules[f"backend.pipeline.{name}"] = mod
    try:
        yield
    finally:
        for name in mods:
            sys.modules.pop(f"backend.pipeline.{name}", None)


def clone_project(db: Any, source_id: str, new_id: str) -> None:
    """Copy a project's map and its unchecked cell gaps, so a new check can run on the same map."""
    for coll in ("papers", "gaps", "candidates", "jobs"):
        db[coll].delete_many({"projectId": new_id})
    src = db.projects.find_one({"_id": source_id})
    db.projects.replace_one({"_id": new_id}, {**src, "_id": new_id, "status": "building"}, upsert=True)
    for p in db.papers.find({"projectId": source_id}):
        db.papers.insert_one({**p, "_id": f"{new_id}:{p['id']}", "projectId": new_id})
    for g in db.gaps.find({"projectId": source_id, "kind": "empty-cell"}):
        gid = gap_id(new_id, list((g.get("cell") or {}).items()))
        fresh = {k: v for k, v in g.items() if k not in ("tribunal", "confidence", "pOpenOverride", "closedBy", "rebuttal", "report")}
        fresh.update(_id=gid, id=gid, projectId=new_id, verdict="unverified")
        fresh["rank"] = fresh.get("detectorScore", 0.0) * UNCHECKED_P * (0.5 + fresh.get("feasibility", 0.0) / 2)
        db.gaps.insert_one(fresh)


def no_check_p_open() -> float:
    """P(open) when no prior-work check was made: one minus the prior that a cell is already studied."""
    return 1.0 - load_priors()["empty-cell"]
