"""Harvest: collect candidate papers for the field from OpenAlex.

Channel A is keyword search, channel B is meaning-based search, channel S is
one hop of citation snowballing, channel C is a work that many relevant papers
cite and the searches missed (added at the end of the screen stage). Coverage is
estimated from A and B only; S and C marks are recorded alongside them. A and B use the same year
bands and the same depth per search; B searches with one-sentence descriptions
of the same dimension combinations that A searches with as keywords.

Results without an abstract but with a DOI wait in `Harvest.pending`; their
abstracts are fetched from Semantic Scholar (if keyed) and Crossref, and the
paper then joins the harvest as if OpenAlex had returned it. What is still without an abstract
afterwards is not thrown away if the field cites it: the most cited ones (at most `title_only_max()`)
are kept as title-only papers and placed from their titles (docs/IMPLEMENTATION_SPEC.md P5).
"""

from __future__ import annotations

import asyncio
import logging
import math
import os
from typing import Any, Awaitable, Iterable, TypeVar

from backend.llm.prompts import system
from backend.pipeline.base import StageContext, citations_as_of
from backend.sources.crossref import get_crossref
from backend.sources.openalex import OpenAlexError
from backend.sources.semantic_scholar import get_semantic_scholar

log = logging.getLogger(__name__)

T = TypeVar("T")

CONCURRENCY = 6
BANDS = 3
SNOWBALL_TOP = int(os.environ.get("SNOWBALL_TOP", "20"))
SNOWBALL_CITED_BY = 10
SNOWBALL_REFS_PER_PAPER = 15
MIN_ABSTRACT_CHARS = 200
FILL_CONCURRENCY = 5
FILL_MAX_FAILURES = 15
PER_QUERY_MIN, PER_QUERY_MAX = 25, 50


def abstract_fill_max() -> int:
    try:
        return max(0, int(os.environ.get("ABSTRACT_FILL_MAX", "400")))
    except ValueError:
        return 400

def title_only_max() -> int:
    """Most papers without an abstract kept to be placed from their titles (harvest and citation list together)."""
    try:
        return max(0, int(os.environ.get("TITLE_ONLY_MAX", "200")))
    except ValueError:
        return 200


QUERY_SCHEMA = {
    "type": "object",
    "properties": {"queries": {"type": "array", "items": {"type": "string"}}},
    "required": ["queries"],
}

DESCRIPTION_SCHEMA = {
    "type": "object",
    "properties": {"descriptions": {"type": "array", "items": {"type": "string"}}},
    "required": ["descriptions"],
}

_SYSTEM = """
Write literature search queries for a research field. Each query combines the topic with one or two
dimension values, in short keyword style (3 to 8 words, no quotes, no boolean operators). Together the
queries should cover the field broadly, including values from every dimension.
"""

_DESCRIBE_SYSTEM = """
Rewrite each keyword search query as one plain sentence that describes the kind of paper it is looking
for, as it might appear in that paper's abstract (10 to 25 words, no quotes). Keep the same topic and
dimension values as the query. Return exactly one sentence per query, in the same order.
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
        f"Write between {min(8, cap)} and {cap} queries.\nDimensions:\n{_dims_text(ctx.dims)}"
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


async def write_descriptions(ctx: StageContext, queries: list[str]) -> list[str]:
    """One sentence per keyword query for the meaning-based search. Falls back to the query itself
    for any sentence the model does not return, so a failed call never stops the build."""
    numbered = "\n".join(f"{i}. {q}" for i, q in enumerate(queries, 1))
    prompt = (
        f"Topic: {ctx.project['topic']}\nGoal: {ctx.project.get('goal') or ''}\n"
        f"Dimensions:\n{_dims_text(ctx.dims)}\nQueries:\n{numbered}"
    )
    try:
        out = await ctx.llm.json(
            task="harvest.descriptions",
            system=system("harvest.descriptions", _DESCRIBE_SYSTEM),
            prompt=prompt,
            schema=DESCRIPTION_SCHEMA,
        )
        got = [" ".join(str(d).split()) for d in out.get("descriptions") or []]
    except Exception as e:  # noqa: BLE001 - descriptions are an improvement, not a requirement
        log.warning("descriptions skipped: %s", e)
        got = []
    return [got[i] if i < len(got) and got[i] else q for i, q in enumerate(queries)]


def _in_window(p: dict[str, Any], window: tuple[int, int], until: str | None) -> bool:
    if not (window[0] <= (p.get("year") or 0) <= window[1]):
        return False
    if not until:
        return True
    if not p.get("publicationDate"):
        # No date: it may be from after the cutoff, so a paper from the cutoff year or later is dropped.
        return (p.get("year") or 0) < int(until[:4])
    return p["publicationDate"] <= until


def paper_doc(
    project_id: str, p: dict[str, Any], channel: str, query: str | None = None, title_only: bool = False
) -> dict[str, Any]:
    """The stored document for a normalised paper. A title-only paper is stored with an empty abstract
    (`abstractSource: "none"`) and is placed from its title alone."""
    doc = {
        "_id": f"{project_id}:{p['id']}",
        "projectId": project_id,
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
        "abstract": "" if title_only else p["abstract"],
        "abstractSource": "none" if title_only else p.get("abstractSource", "openalex"),
        "referencedWorks": p.get("referencedWorks", []),
        "channels": [channel],
        "queries": [query] if query else [],
        "relevant": None,
        "relevanceWhy": None,
        "facets": {},
    }
    if title_only:
        doc["titleOnly"] = True
    return doc


class Harvest:
    def __init__(self, ctx: StageContext):
        self.ctx = ctx
        self.papers: dict[str, dict[str, Any]] = {}  # work id -> stored document
        # work id -> {"paper": normalised paper, "hits": [(channel, query)]} for results waiting on an abstract
        self.pending: dict[str, dict[str, Any]] = {}
        self.lacking: set[str] = set()  # every id that came back without an abstract
        # Same shape as `pending`, for results with no abstract and no DOI: nothing to look up, but a
        # title can still place them.
        self.bare: dict[str, dict[str, Any]] = {}
        self.filled = 0
        self.lookups = 0
        self.tried: set[str] = set()

    def add(self, p: dict[str, Any], channel: str, query: str | None = None) -> bool:
        """Add a paper, or record one more channel on a paper already held. Returns True if it is new."""
        ctx = self.ctx
        if not _in_window(p, ctx.window, ctx.until):
            return False
        if ctx.until:  # written once, so every later use of the count is already as of the cutoff
            p = {**p, "citations": citations_as_of(p, ctx.until)}
        if not p.get("abstract", "").strip():
            self.lacking.add(p["id"])
            if p["id"] not in self.papers:
                held = self.pending if p.get("doi") else self.bare
                entry = held.setdefault(p["id"], {"paper": p, "hits": []})
                if (channel, query) not in entry["hits"]:
                    entry["hits"].append((channel, query))
            return False
        existing = self.papers.get(p["id"])
        if existing is None:
            if "abstractSource" not in p:  # OpenAlex had it after all (another result lacked it)
                self.pending.pop(p["id"], None)
                self.bare.pop(p["id"], None)
                self.lacking.discard(p["id"])
            self.papers[p["id"]] = paper_doc(ctx.project_id, p, channel, query)
            return True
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

    async def fill_abstracts(self) -> None:
        """Fetch abstracts for pending papers (most cited first, A/B before snowballed) within the
        per-build lookup budget; those that get one of at least MIN_ABSTRACT_CHARS join the harvest."""
        budget = abstract_fill_max() - self.lookups
        waiting = [e for pid, e in self.pending.items() if pid not in self.tried]
        if budget <= 0 or not waiting:
            return
        order = sorted(
            waiting, key=lambda e: (all(c == "S" for c, _ in e["hits"]), -e["paper"].get("citations", 0))
        )[:budget]
        self.lookups += len(order)
        self.tried.update(e["paper"]["id"] for e in order)
        found: dict[str, tuple[str, str]] = {}  # id -> (text, source)

        s2 = get_semantic_scholar()
        if s2.api_key:
            try:
                rows = await s2.abstracts([e["paper"]["doi"] for e in order])
            except Exception as e:  # noqa: BLE001
                log.warning("semantic scholar abstract fill skipped: %s", e)
                rows = {}
            for e in order:
                text = rows.get(e["paper"]["doi"].lower(), "")
                if len(text) >= MIN_ABSTRACT_CHARS:
                    found[e["paper"]["id"]] = (text, "semanticscholar")

        rest = [e for e in order if e["paper"]["id"] not in found]
        crossref = get_crossref()
        failures = 0

        async def one(e: dict[str, Any]) -> None:
            nonlocal failures
            if failures >= FILL_MAX_FAILURES:
                return
            try:
                text = await crossref.abstract(e["paper"]["doi"])
            except Exception as err:  # noqa: BLE001 - a missing abstract is not a build failure
                failures += 1
                log.warning("crossref abstract skipped: %s", err)
                return
            if len(text) >= MIN_ABSTRACT_CHARS:
                found[e["paper"]["id"]] = (text, "crossref")

        await gather_bounded((one(e) for e in rest), FILL_CONCURRENCY)

        for e in order:
            hit = found.get(e["paper"]["id"])
            if hit is None:
                continue
            del self.pending[e["paper"]["id"]]
            self.filled += 1
            paper = {**e["paper"], "abstract": hit[0], "abstractSource": hit[1]}
            for channel, query in e["hits"]:
                self.add(paper, channel, query)

    def keep_title_only(self) -> int:
        """Keep the most cited results that still have no abstract, up to `title_only_max()`, as title-only
        papers. Returns how many were kept. Call after the last `fill_abstracts` and after `prune`, so the
        cap on papers with abstracts does not take them."""
        waiting = [e for pid, e in {**self.bare, **self.pending}.items() if pid not in self.papers]
        waiting.sort(key=lambda e: (-(e["paper"].get("citations") or 0), e["paper"]["id"]))
        for e in waiting[: title_only_max()]:
            (channel, query), *rest = e["hits"]
            doc = paper_doc(self.ctx.project_id, e["paper"], channel, query, title_only=True)
            for ch, q in rest:
                if ch not in doc["channels"]:
                    doc["channels"].append(ch)
                if q and q not in doc["queries"]:
                    doc["queries"].append(q)
            self.papers[doc["id"]] = doc
        return min(len(waiting), title_only_max())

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

    descriptions = await write_descriptions(ctx, queries)

    bands = year_bands(ctx.window)
    # Both channels search the same bands to the same depth, so neither dominates the overlap.
    per_page = min(PER_QUERY_MAX, max(PER_QUERY_MIN, math.ceil(2 * target / (len(queries) * len(bands)))))

    for mode, label, channel, texts in (
        ("keyword", "Keyword search", "A", queries),
        ("semantic", "Meaning-based search", "B", descriptions),
    ):
        jobs = [(q, band) for q in texts for band in bands]
        results = await gather_bounded(
            _safe(ctx.openalex.search(q, mode=mode, years=band, until=ctx.until, per_page=per_page))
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

    await h.fill_abstracts()
    h.flush()
    await snowball(ctx, h)
    await h.fill_abstracts()

    h.prune(int(1.5 * target))
    with_abstract = len(h.papers)
    title_only = h.keep_title_only()
    ctx.db.papers.delete_many({"projectId": ctx.project_id, "_id": {"$nin": [d["_id"] for d in h.papers.values()]}})
    h.flush()
    await ctx.count(found=len(h.papers))
    await ctx.snapshot()
    if h.filled:
        await ctx.log(f"Found abstracts for {h.filled} of {len(h.lacking)} papers that lacked one")
    unfilled = len(h.lacking) - h.filled
    if title_only:
        await ctx.log(
            f"Kept {title_only} frequently cited papers that have no abstract; they will be placed from "
            "their titles where the title allows"
        )
    if unfilled - title_only > 0:
        await ctx.log(f"Set aside {unfilled - title_only} results that have no abstract")
    await ctx.log(f"Collected {with_abstract} papers with abstracts")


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
