"""Extract: facet value per dimension, claims and limitations, each with an exact quote.

CONTRACT (other stages import these signatures):
  async def extract_papers(llm, dims, papers, topic) -> list[dict]
    One dict per input paper (same order): facets{dimId: valueId},
    facetEvidence{dimId: {"text", "span": [start, end]}}, claims[{"text", "span"}],
    limitations[{"text", "span"}]. `facets` is the main (first verified) value of a dimension;
    a second verified value of the same dimension goes to alsoFacets{dimId: [valueId]} with its
    own quote in alsoEvidence{dimId: {valueId: {"text", "span"}}} (at most MAX_ALSO per dimension). Every text is an exact substring of
    `evidence_text(paper)` and spans index into it. A facet without a verified
    quote or with an unknown value id is dropped. Does not write to the DB.
  def evidence_text(paper) -> str
  async def run(ctx) -> None
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Awaitable, Callable

from backend.llm.prompts import system
from backend.llm.router import LLMError
from backend.pipeline.base import StageContext, find_span, now, sentence_span

log = logging.getLogger(__name__)

TITLE_ONLY_REASON = "title only, not enough to place"
NO_ABSTRACT = "(no abstract available)"
BATCH_SIZE = 10
CONCURRENCY = 4
MAX_CLAIMS = 5
MAX_LIMITATIONS = 3
MAX_ALSO = 2  # secondary values kept per dimension

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "papers": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "n": {"type": "integer"},
                    "facets": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "dim": {"type": "string"},
                                "value": {"type": "string"},
                                "quote": {"type": "string"},
                            },
                            "required": ["dim", "value", "quote"],
                        },
                    },
                    "claims": {
                        "type": "array",
                        "items": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
                    },
                    "limitations": {
                        "type": "array",
                        "items": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
                    },
                },
                "required": ["n", "facets", "claims", "limitations"],
            },
        }
    },
    "required": ["papers"],
}

SYSTEM_BODY = """
You place research papers on dimensions and extract what they state.
For every paper listed, return one entry with its number n.
- facets: for each dimension, choose a value id only if the title or abstract states it; otherwise use "none".
  Give the shortest sentence fragment that justifies the value, copied verbatim from the text.
  If the paper clearly has two values of one dimension, give both as separate entries, each with its own
  quote; the first is the main one.
- claims: the paper's main findings, each copied verbatim from the text.
- limitations: weaknesses, limitations or future-work admissions the authors state, each copied verbatim.
A paper whose abstract is given as "(no abstract available)" has only its title: give facets quoted from the
title, and no claims and no limitations.
Never paraphrase a quote. Never invent text. Leave a list empty when the text has nothing to give.
"""


def evidence_text(paper: dict[str, Any]) -> str:
    """The text spans index into: title, a newline, then the abstract."""
    return f"{paper.get('title') or ''}\n{paper.get('abstract') or ''}"


def _prompt(dims: list[dict[str, Any]], papers: list[dict[str, Any]], topic: str) -> str:
    lines = [f"Topic: {topic}", "", "Dimensions:"]
    for d in dims:
        lines.append(f"DIM {d['id']} | {d['name']}")
        lines += [f"  VALUE {v['id']} | {v['label']}" for v in d["values"]]
    lines += ["", "Papers:"]
    for n, p in enumerate(papers, 1):
        lines += [f"### PAPER {n}", f"TITLE: {p.get('title') or ''}", f"ABSTRACT: {(p.get('abstract') or '').strip() or NO_ABSTRACT}", ""]
    return "\n".join(lines)


def _verify(dims: list[dict[str, Any]], paper: dict[str, Any], entry: dict[str, Any]) -> tuple[dict[str, Any], int]:
    """Keep only what passes `find_span` against the paper's text; returns (result, dropped)."""
    text = evidence_text(paper)
    valid = {d["id"]: {v["id"] for v in d["values"]} for d in dims}
    out: dict[str, Any] = {
        "facets": {}, "facetEvidence": {}, "alsoFacets": {}, "alsoEvidence": {}, "claims": [], "limitations": [],
    }
    dropped = 0
    for f in entry.get("facets") or []:
        dim, value, quote = f.get("dim"), f.get("value"), f.get("quote") or ""
        if value in (None, "", "none") or dim not in valid:
            continue
        if dim in out["facets"] and (value == out["facets"][dim] or len(out["alsoFacets"].get(dim, [])) >= MAX_ALSO):
            continue
        span = find_span(text, quote)
        if span is not None:
            span = sentence_span(text, span)
        if value not in valid[dim] or span is None:
            dropped += 1
            continue
        ev = {"text": text[span[0] : span[1]], "span": list(span)}
        if dim not in out["facets"]:
            out["facets"][dim] = value
            out["facetEvidence"][dim] = ev
        elif value not in out["alsoFacets"].get(dim, []):
            out["alsoFacets"].setdefault(dim, []).append(value)
            out["alsoEvidence"].setdefault(dim, {})[value] = ev
    for key, cap in (("claims", MAX_CLAIMS), ("limitations", MAX_LIMITATIONS)):
        if paper.get("titleOnly"):  # nothing is extracted from a title but where it places the paper
            break
        seen: set[tuple[int, int]] = set()
        for c in entry.get(key) or []:
            span = find_span(text, c.get("text") or "")
            if span is not None:
                span = sentence_span(text, span)
            if span is None:
                dropped += 1
            elif span not in seen and len(out[key]) < cap:
                seen.add(span)
                out[key].append({"text": text[span[0] : span[1]], "span": list(span)})
    return out, dropped


async def _call(llm, dims, papers, topic) -> dict[int, dict[str, Any]] | None:
    """One LLM call; entries keyed by the batch-local number. None if the call itself failed."""
    try:
        res = await llm.json(
            task="extract.batch",
            system=system("extract.batch", SYSTEM_BODY),
            prompt=_prompt(dims, papers, topic),
            schema=SCHEMA,
        )
    except Exception as e:
        log.warning("extraction call failed: %s", e)
        return None
    entries: dict[int, dict[str, Any]] = {}
    for e in (res or {}).get("papers") or []:
        n = e.get("n")
        if isinstance(n, int) and 1 <= n <= len(papers) and n not in entries:
            entries[n] = e
    return entries


async def _extract_batch(llm, dims, batch, topic) -> tuple[list[dict[str, Any]], dict[str, int]]:
    entries = await _call(llm, dims, batch, topic)
    stats = {"dropped": 0, "retried": 0, "failed": 0, "errors": int(entries is None)}
    entries = entries or {}
    missing = [i for i in range(len(batch)) if i + 1 not in entries]
    if missing:
        stats["retried"] = len(missing)
        again = await _call(llm, dims, [batch[i] for i in missing], topic)
        stats["errors"] += int(again is None)
        again = again or {}
        for k, i in enumerate(missing, 1):
            if k in again:
                entries[i + 1] = again[k]
    results = []
    for i, paper in enumerate(batch):
        entry = entries.get(i + 1)
        if entry is None:
            stats["failed"] += 1
        failed = entry is None
        res, dropped = _verify(dims, paper, entry or {})
        if failed:
            res["readFailed"] = True  # not read at all: callers must not take the empty result as "states nothing"
        stats["dropped"] += dropped
        results.append(res)
    return results, stats


BatchDone = Callable[[int, list[dict[str, Any]], dict[str, int]], Awaitable[None]]


async def extract_with_stats(
    llm, dims, papers, topic, on_batch: BatchDone | None = None
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Like extract_papers, plus totals {dropped, retried, failed}; `on_batch(start, results, stats)` fires per batch."""
    results: list[dict[str, Any]] = [{} for _ in papers]
    totals = {"dropped": 0, "retried": 0, "failed": 0, "errors": 0}
    sem = asyncio.Semaphore(CONCURRENCY)

    async def work(start: int) -> None:
        async with sem:
            res, st = await _extract_batch(llm, dims, papers[start : start + BATCH_SIZE], topic)
        results[start : start + len(res)] = res
        for k, v in st.items():
            totals[k] += v
        if on_batch:
            await on_batch(start, res, st)

    await asyncio.gather(*(work(s) for s in range(0, len(papers), BATCH_SIZE)))
    return results, totals


async def extract_papers(llm, dims: list[dict], papers: list[dict], topic: str) -> list[dict]:
    results, totals = await extract_with_stats(llm, dims, papers, topic)
    if papers and totals["errors"] and totals["failed"] == len(papers):
        # Nothing was read because the model services failed; callers must not treat that as "no match".
        raise LLMError("extract: all providers failed, no paper could be read")
    return results


async def run(ctx: StageContext) -> None:
    papers = ctx.relevant_papers()
    placed = 0
    mapped = 0
    from_titles = 0
    dropped_titles = 0

    async def save(start: int, res: list[dict[str, Any]], _stats: dict[str, int]) -> None:
        nonlocal placed, mapped, from_titles, dropped_titles
        stamp = now()
        for p, r in zip(papers[start : start + len(res)], res):
            fields = {k: v for k, v in r.items() if k != "readFailed"}
            if p.get("titleOnly") and len(r["facets"]) < 2:
                # A title is thin evidence: keep the paper only if it lands on the map with quoted evidence.
                fields.update(relevant=False, relevanceWhy=TITLE_ONLY_REASON)
                dropped_titles += 1
            elif p.get("titleOnly"):
                from_titles += 1
            ctx.db.papers.update_one({"_id": p["_id"]}, {"$set": {**fields, "extractedAt": stamp}})
            if fields.get("relevant") is False:
                continue
            placed += bool(r["facets"])
            mapped += len(r["facets"]) >= 2
        await ctx.count(mapped=mapped)
        await ctx.snapshot()

    _, totals = await extract_with_stats(ctx.llm, ctx.dims, papers, ctx.project["topic"], on_batch=save)
    if papers and totals["failed"] > len(papers) / 2:
        # A map built from a minority of papers would show false gaps; stop instead.
        raise LLMError(f"extract: all providers failed for {totals['failed']} of {len(papers)} papers")
    dropped = totals["dropped"]
    tail = (
        f"; {dropped} sentences that did not match the abstract exactly were discarded"
        if dropped
        else ""
    )
    await ctx.log(f"Placed {placed} papers on your dimensions{tail}")
    if from_titles or dropped_titles:
        await ctx.log(
            f"{from_titles} papers without an abstract were placed from their titles; "
            f"{dropped_titles} more were left out because the title did not say enough"
        )
