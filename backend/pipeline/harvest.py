"""Harvest: collect candidate papers for the field from OpenAlex.

Channel A is keyword search, channel B is meaning-based search, channel S is
one hop of citation snowballing. Coverage is later estimated from A and B only,
so snowballed papers never carry those channels.
"""

from __future__ import annotations

import asyncio
import logging
import math
import os
from typing import Any, Awaitable, Iterable, TypeVar

from backend.llm.prompts import system
from backend.pipeline.base import StageContext
from backend.sources.openalex import OpenAlexError

log = logging.getLogger(__name__)

T = TypeVar("T")

CONCURRENCY = 6
BANDS = 3
SNOWBALL_TOP = int(os.environ.get("SNOWBALL_TOP", "20"))
SNOWBALL_CITED_BY = 10
SNOWBALL_REFS_PER_PAPER = 15

QUERY_SCHEMA = {
    "type": "object",
    "properties": {"queries": {"type": "array", "items": {"type": "string"}}},
    "required": ["queries"],
}

_SYSTEM = """
Write literature search queries for a research field. Each query combines the topic with one or two
dimension values, in short keyword style (3 to 8 words, no quotes, no boolean operators). Together the
queries should cover the field broadly, including values from every dimension.
"""


def year_bands(window: tuple[int, int], n: int = BANDS) -> list[tuple[int, int]]:
    start, end = window
    years = end - start + 1
    n = max(1, min(n, years))
    bands, lo = [], start
    for i in range(n):
        hi = start + round(years * (i + 1) / n) - 1
        bands.append((lo, hi))
        lo = hi + 1
    return bands


async def gather_bounded(coros: Iterable[Awaitable[T]], limit: int = CONCURRENCY) -> list[T]:
    sem = asyncio.Semaphore(limit)

    async def run(c: Awaitable[T]) -> T:
        async with sem:
            return await c

    return await asyncio.gather(*(run(c) for c in coros))


async def _safe(coro: Awaitable[list[dict[str, Any]]]) -> list[dict[str, Any]] | None:
    """One failed search should not end the build; None marks the failure."""
    try:
        return await coro
    except OpenAlexError as e:
        log.warning("search skipped: %s", e)
        return None


def _dims_text(dims: list[dict[str, Any]]) -> str:
    return "\n".join(f"- {d['name']}: " + "; ".join(v["label"] for v in d["values"]) for d in dims)


async def write_queries(ctx: StageContext) -> list[str]:
    cap = max(1, ctx.settings.max_subqueries)
    prompt = (
        f"Topic: {ctx.project['topic']}\nGoal: {ctx.project.get('goal') or ''}\n"
        f"Write between 8 and 15 queries.\nDimensions:\n{_dims_text(ctx.dims)}"
    )
    out = await ctx.llm.json(
        task="harvest.queries", system=system("harvest.queries", _SYSTEM), prompt=prompt, schema=QUERY_SCHEMA
    )
    seen: set[str] = set()
    queries: list[str] = []
    for q in out.get("queries") or []:
        q = " ".join(str(q).split())
        if q and q.lower() not in seen:
            seen.add(q.lower())
            queries.append(q)
    return (queries or [ctx.project["topic"]])[:cap]


def _in_window(p: dict[str, Any], window: tuple[int, int], until: str | None) -> bool:
    if not (window[0] <= (p.get("year") or 0) <= window[1]):
        return False
    return not (until and p.get("publicationDate") and p["publicationDate"] > until)


class Harvest:
    def __init__(self, ctx: StageContext):
        self.ctx = ctx
        self.papers: dict[str, dict[str, Any]] = {}  # work id -> stored document
        self.skipped = 0

    def add(self, p: dict[str, Any], channel: str, query: str | None = None) -> bool:
        """Add a paper (A/B always; S only if new). Returns True if it is new."""
        ctx = self.ctx
        if not p.get("abstract", "").strip():
            self.skipped += 1
            return False
        if not _in_window(p, ctx.window, ctx.until):
            return False
        existing = self.papers.get(p["id"])
        if existing is None:
            self.papers[p["id"]] = {
                "_id": f"{ctx.project_id}:{p['id']}",
                "projectId": ctx.project_id,
                "id": p["id"],
                "title": p["title"],
                "authors": p["authors"],
                "authorList": p.get("authorList", []),
                "year": p["year"],
                "publicationDate": p.get("publicationDate") or "",
                "venue": p.get("venue", ""),
                "citations": p.get("citations", 0),
                "openAccess": p.get("openAccess", False),
                "doi": p.get("doi", ""),
                "abstract": p["abstract"],
                "referencedWorks": p.get("referencedWorks", []),
                "channels": [channel],
                "queries": [query] if query else [],
                "relevant": None,
                "relevanceWhy": None,
                "facets": {},
            }
            return True
        if channel != "S":
            if channel not in existing["channels"]:
                existing["channels"].append(channel)
        if query and query not in existing["queries"]:
            existing["queries"].append(query)
        return False

    def flush(self) -> None:
        """Write the in-memory papers with $addToSet semantics so the DB mirrors the sets."""
        ctx = self.ctx
        for doc in self.papers.values():
            fields = {k: v for k, v in doc.items() if k not in ("_id", "channels", "queries")}
            ctx.db.papers.update_one(
                {"_id": doc["_id"]},
                {
                    "$set": fields,
                    "$addToSet": {"channels": {"$each": doc["channels"]}, "queries": {"$each": doc["queries"]}},
                },
                upsert=True,
            )

    def count_channel(self, ch: str) -> int:
        return sum(1 for d in self.papers.values() if ch in d["channels"])

    def prune(self, cap: int) -> None:
        """Keep at most `cap` papers: A/B ones first, then snowballed, each by citations."""
        if len(self.papers) <= cap:
            return
        ranked = sorted(
            self.papers.values(),
            key=lambda d: (not ({"A", "B"} & set(d["channels"])), -d["citations"]),
        )
        for d in ranked[cap:]:
            del self.papers[d["id"]]


async def run(ctx: StageContext) -> None:
    ctx.db.papers.delete_many({"projectId": ctx.project_id})
    h = Harvest(ctx)
    target = ctx.settings.target_papers

    queries = await write_queries(ctx)
    await ctx.log(f"Generated {len(queries)} searches from your dimensions")

    bands = year_bands(ctx.window)
    n_requests = len(queries) * len(bands) * 2
    per_page = max(10, math.ceil(1.5 * target / n_requests))

    for mode, label, channel, cap in (
        ("keyword", "Keyword search", "A", 100),
        ("semantic", "Meaning-based search", "B", 50),
    ):
        jobs = [(q, band) for q in queries for band in bands]
        results = await gather_bounded(
            _safe(ctx.openalex.search(q, mode=mode, years=band, until=ctx.until, per_page=min(per_page, cap)))
            for q, band in jobs
        )
        failed = sum(r is None for r in results)
        if failed == len(results):
            raise OpenAlexError(f"OpenAlex: every {mode} search failed")
        if failed:
            await ctx.log(f"{label}: {failed} of {len(results)} searches did not answer and were skipped")
        results = [r or [] for r in results]
        for (q, _), papers in zip(jobs, results):
            for p in papers:
                h.add(p, channel, q)
        h.flush()
        await ctx.count(found=len(h.papers))
        await ctx.snapshot()
        await ctx.log(f"{label}: {len(h.papers)} papers so far")

    await snowball(ctx, h)

    h.prune(int(1.5 * target))
    ctx.db.papers.delete_many({"projectId": ctx.project_id, "_id": {"$nin": [d["_id"] for d in h.papers.values()]}})
    h.flush()
    await ctx.count(found=len(h.papers))
    await ctx.snapshot()
    if h.skipped:
        await ctx.log(f"Set aside {h.skipped} results that have no abstract")
    await ctx.log(f"Collected {len(h.papers)} papers with abstracts")


async def snowball(ctx: StageContext, h: Harvest) -> None:
    core = sorted(
        (d for d in h.papers.values() if {"A", "B"} & set(d["channels"])), key=lambda d: -d["citations"]
    )[:SNOWBALL_TOP]
    if not core:
        return
    before = len(h.papers)
    forward = await gather_bounded(
        _safe(ctx.openalex.cited_by(d["id"], per_page=SNOWBALL_CITED_BY, until=ctx.until)) for d in core
    )
    for papers in (f or [] for f in forward):
        for p in papers:
            h.add(p, "S")
    wanted: list[str] = []
    for d in core:
        wanted += [r for r in d["referencedWorks"] if r not in h.papers and r not in wanted][:SNOWBALL_REFS_PER_PAPER]
    if wanted:
        for p in await _safe(ctx.openalex.works(wanted)) or []:
            h.add(p, "S")
    h.flush()
    await ctx.count(found=len(h.papers))
    await ctx.snapshot()
    await ctx.log(f"Followed citations of the {len(core)} most-cited papers: {len(h.papers) - before} more")
