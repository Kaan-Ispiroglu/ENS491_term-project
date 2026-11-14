"""Screen: keep only papers that are about the topic (batched relevance check)."""

from __future__ import annotations

import logging
from collections import Counter
from typing import Any

from backend.llm.prompts import system
from backend.pipeline.base import StageContext, citations_as_of
from backend.pipeline.harvest import _in_window, gather_bounded, paper_doc, title_only_max

log = logging.getLogger(__name__)

BATCH = 20
RETRY_BATCH = 5
CONCURRENCY = 4
ABSTRACT_CHARS = 700
CITED_MIN_K = 3
CITED_PAPERS_PER_K = 50
CITED_CAP = 300

SCHEMA = {
    "type": "object",
    "properties": {
        "results": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "relevant": {"type": "boolean"},
                    "why": {"type": "string"},
                },
                "required": ["id", "relevant", "why"],
            },
        }
    },
    "required": ["results"],
}

_SYSTEM = """
Decide for each numbered paper whether it is about the research topic: its main subject is the topic,
not merely a passing mention or a shared general technique. If the prompt lists kinds of papers to leave
out, papers of those kinds are not relevant. Judge only from the title and abstract. When a paper has no
abstract, judge from the title alone and answer relevant only if the title itself shows the topic.
Return one result per paper with its number as "id", a boolean "relevant", and a "why" of at most
one short sentence.
"""


NO_ABSTRACT = "(no abstract available)"


def _body(p: dict[str, Any]) -> str:
    text = (p.get("abstract") or "")[:ABSTRACT_CHARS]
    return text if text.strip() else NO_ABSTRACT


def _prompt(ctx: StageContext, batch: list[dict[str, Any]]) -> str:
    items = "\n\n".join(f"[{i}] {p['title']}\n{_body(p)}" for i, p in enumerate(batch))
    exclude = [str(x) for x in ctx.project.get("exclude") or [] if str(x).strip()]
    left_out = f"Not relevant: papers of these kinds, even on the topic: {'; '.join(exclude)}\n" if exclude else ""
    return f"Topic: {ctx.project['topic']}\nGoal: {ctx.project.get('goal') or ''}\n{left_out}\nPapers:\n\n{items}"


async def _screen_batch(ctx: StageContext, batch: list[dict[str, Any]]) -> dict[int, tuple[bool, str]]:
    out = await ctx.llm.json(
        task="screen.batch", system=system("screen.batch", _SYSTEM), prompt=_prompt(ctx, batch), schema=SCHEMA
    )
    got: dict[int, tuple[bool, str]] = {}
    for r in out.get("results") or []:
        i = r.get("id")
        if isinstance(i, int) and 0 <= i < len(batch):
            got[i] = (bool(r.get("relevant")), str(r.get("why") or "").strip())
    return got


def _chunks(items: list[Any], n: int) -> list[list[Any]]:
    return [items[i : i + n] for i in range(0, len(items), n)]


async def _screen_with_retry(ctx: StageContext, batch: list[dict[str, Any]]) -> dict[str, tuple[bool, str]]:
    """Verdicts keyed by paper id; omitted papers are retried once in smaller batches."""
    verdicts: dict[str, tuple[bool, str]] = {}
    got = await _screen_batch(ctx, batch)
    for i, v in got.items():
        verdicts[batch[i]["id"]] = v
    missing = [p for i, p in enumerate(batch) if i not in got]
    for small in _chunks(missing, RETRY_BATCH):
        again = await _screen_batch(ctx, small)
        for i, v in again.items():
            verdicts[small[i]["id"]] = v
    return verdicts


async def add_cited_works(ctx: StageContext) -> None:
    """Add in-window works that many relevant papers cite and the searches missed (channel "C").

    The citation list is every work cited by at least K relevant papers (K grows with the map),
    capped at the CITED_CAP most cited. Works already in the project are not fetched; the rest are
    fetched, kept if in the window and readable (have an abstract), and screened like any paper.
    Papers added by an earlier, interrupted run are counted again and not inserted twice, and are
    left out of the citation counts so a rerun sees the same list.

    Works without an abstract are kept as title-only papers (placed from their titles in the extract
    stage) in list order, while the project holds fewer than `title_only_max()` of them; `noAbstract`
    counts those not kept. Title-only papers are left out of every recall figure: `listedRelevant` and
    `foundBySearch` refer to papers with abstracts, and `listed` counts every work on the list.
    """
    base = [
        p for p in ctx.relevant_papers()
        if set(p.get("channels") or []) - {"C"} and not p.get("titleOnly")
    ]
    k = max(CITED_MIN_K, round(len(base) / CITED_PAPERS_PER_K))
    cited = Counter(w for p in base for w in set(p.get("referencedWorks") or []))
    ranked = sorted((w for w, n in cited.items() if n >= k), key=lambda w: (-cited[w], w))[:CITED_CAP]
    if not ranked:
        ctx.update_project(citationList={"k": k, "listed": 0, "listedRelevant": 0, "foundBySearch": 0,
                                         "added": 0, "addedRelevant": 0, "noAbstract": 0, "titleOnly": 0})
        return
    have = {p["id"]: p for p in ctx.papers({"id": {"$in": ranked}})}
    missing = [w for w in ranked if w not in have]
    fetched: list[dict[str, Any]] = []
    if missing:
        try:
            fetched = list(await ctx.openalex.works(missing))
        except Exception as e:  # noqa: BLE001 - an improvement, not a requirement
            log.warning("citation list skipped: %s", e)
            return
    inside = [p for p in fetched if _in_window(p, ctx.window, ctx.until)]
    if ctx.until:
        inside = [{**p, "citations": citations_as_of(p, ctx.until)} for p in inside]
    readable = {p["id"]: p for p in inside if (p.get("abstract") or "").strip()}
    room = max(0, title_only_max() - len(ctx.papers({"titleOnly": True}, id=1)))
    bare = [p for p in sorted(inside, key=lambda p: ranked.index(p["id"])) if p["id"] not in readable]
    no_abstract = len(bare) - min(room, len(bare))
    docs = [paper_doc(ctx.project_id, p, "C") for p in readable.values()]
    docs += [paper_doc(ctx.project_id, p, "C", title_only=True) for p in bare[:room]]
    for d in docs:
        ctx.db.papers.update_one({"_id": d["_id"]}, {"$setOnInsert": {k: v for k, v in d.items() if k != "_id"}}, upsert=True)
    verdicts: dict[str, tuple[bool, str]] = {}
    for result in await gather_bounded((_screen_with_retry(ctx, b) for b in _chunks(docs, BATCH)), CONCURRENCY):
        verdicts.update(result)
    for d in docs:
        relevant, why = verdicts.get(d["id"], (False, "not screened"))
        ctx.db.papers.update_one({"_id": d["_id"]}, {"$set": {"relevant": relevant, "relevanceWhy": why}})

    everything = ctx.papers({"id": {"$in": ranked}})
    listed = [p for p in everything if not p.get("titleOnly")]
    title_only = len(everything) - len(listed)
    relevant_listed = [p for p in listed if p.get("relevant")]
    # Papers an earlier run of this stage inserted still carry channel C and nothing else.
    added = [p for p in listed if p.get("channels") == ["C"]]
    added_relevant = sum(1 for p in added if p.get("relevant"))
    ctx.update_project(citationList={
        "k": k,
        "listed": len(everything) + no_abstract,
        "listedRelevant": len(relevant_listed),
        "foundBySearch": sum(1 for p in relevant_listed if {"A", "B"} & set(p.get("channels") or [])),
        "added": len(added),
        "addedRelevant": added_relevant,
        "noAbstract": no_abstract,
        "titleOnly": title_only,
    })
    if added:
        await ctx.log(
            f"Added {len(added)} papers that the papers on your topic cite often and the searches had missed; "
            f"{added_relevant} of them are about your topic"
        )
    if title_only:
        await ctx.log(
            f"{title_only} frequently cited papers have no abstract; they will be placed from their titles where the title allows"
        )
    if no_abstract:
        await ctx.log(f"{no_abstract} frequently cited papers have no abstract available and could not be read")


async def run(ctx: StageContext) -> None:
    papers = ctx.papers()
    papers.sort(key=lambda p: p["id"])
    verdicts: dict[str, tuple[bool, str]] = {}
    for result in await gather_bounded((_screen_with_retry(ctx, b) for b in _chunks(papers, BATCH)), CONCURRENCY):
        verdicts.update(result)

    for p in papers:
        relevant, why = verdicts.get(p["id"], (False, "not screened"))
        ctx.db.papers.update_one({"_id": p["_id"]}, {"$set": {"relevant": relevant, "relevanceWhy": why}})
    await add_cited_works(ctx)
    papers = ctx.papers({}, relevant=1)
    kept = sum(1 for p in papers if p.get("relevant"))
    await ctx.count(found=len(papers))
    await ctx.snapshot()
    await ctx.log(f"{kept} of {len(papers)} papers are about your topic")
    if kept == 0:
        await ctx.log("None of the papers found are about your topic, so the map will be empty. Try wording the topic more broadly.")
