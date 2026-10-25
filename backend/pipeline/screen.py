"""Screen: keep only papers that are about the topic (batched relevance check)."""

from __future__ import annotations

from typing import Any

from backend.llm.prompts import system
from backend.pipeline.base import StageContext
from backend.pipeline.harvest import gather_bounded

BATCH = 20
RETRY_BATCH = 5
CONCURRENCY = 4
ABSTRACT_CHARS = 700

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
out, papers of those kinds are not relevant. Judge only from the title and abstract.
Return one result per paper with its number as "id", a boolean "relevant", and a "why" of at most
one short sentence.
"""


def _prompt(ctx: StageContext, batch: list[dict[str, Any]]) -> str:
    items = "\n\n".join(
        f"[{i}] {p['title']}\n{p['abstract'][:ABSTRACT_CHARS]}" for i, p in enumerate(batch)
    )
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


async def run(ctx: StageContext) -> None:
    papers = ctx.papers()
    papers.sort(key=lambda p: p["id"])
    verdicts: dict[str, tuple[bool, str]] = {}
    for result in await gather_bounded((_screen_with_retry(ctx, b) for b in _chunks(papers, BATCH)), CONCURRENCY):
        verdicts.update(result)

    for p in papers:
        relevant, why = verdicts.get(p["id"], (False, "not screened"))
        ctx.db.papers.update_one({"_id": p["_id"]}, {"$set": {"relevant": relevant, "relevanceWhy": why}})
    kept = sum(1 for p in papers if verdicts.get(p["id"], (False, ""))[0])
    await ctx.count(found=len(papers))
    await ctx.snapshot()
    await ctx.log(f"{kept} of {len(papers)} papers are about your topic")
    if kept == 0:
        await ctx.log("None of the papers found are about your topic, so the map will be empty. Try wording the topic more broadly.")
