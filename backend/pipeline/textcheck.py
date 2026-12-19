"""Prior-work check for gaps without a cell: recurring limitations and conflicting findings.

Runs after the cell check in the tribunal stage, only when PERSISTENT_CHECK=1. These gaps have no
facet pair to match, so the verdict rests on quoted answers instead:

1. Search the literature (keyword and semantic) for papers that address the gap.
2. Ask, for every candidate, whether its title or abstract states that it removes the limitation
   (or explains the conflict). Every answer needs an exact quote; an answer whose quote is not a
   substring of the paper's text counts as "no".
3. A candidate that "addresses" the gap is asked again in a separate, stricter question, most cited
   first (CONFIRM_TOP per round, the same scheme as the cell check). It closes the gap only if that
   answer is "yes" with an exact quote too.

The verdict is closed (a confirmed closer), partial (a quoted "partly"), or open. The explanation is a
template built from the verified quote, so no model wording reaches the user unchecked.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from backend.llm.prompts import system
from backend.pipeline import tribunal
from backend.pipeline.base import StageContext, citations_as_of, find_span, now
from backend.pipeline.extract import evidence_text
from backend.sources.openalex import OpenAlexError

log = logging.getLogger(__name__)

KINDS = ("persistent", "contradiction")
JUDGE_BATCH = 10
CONFIRM_TOP = tribunal.CONFIRM_TOP
CONCURRENCY = tribunal.CONCURRENCY

QUERIES_SCHEMA = tribunal.QUERIES_SCHEMA
JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "papers": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "n": {"type": "integer"},
                    "answer": {"type": "string", "enum": ["addresses", "partly", "no"]},
                    "quote": {"type": "string"},
                },
                "required": ["n", "answer", "quote"],
            },
        }
    },
    "required": ["papers"],
}
CONFIRM_SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string", "enum": ["yes", "no"]}, "quote": {"type": "string"}},
    "required": ["answer", "quote"],
}

# What a closing paper must state, per gap kind, in the words the prompts use.
ISSUE = {
    "persistent": (
        "a recurring limitation that papers in this field report",
        "states that its own work removes or overcomes this limitation",
    ),
    "future-work": (
        "a next step that several papers in this field suggest as future work",
        "reports that its own work carries out this suggested next step",
    ),
    "contradiction": (
        "a disagreement between papers in this field about one finding",
        "states that its own work explains or resolves this disagreement, for example by testing both settings "
        "under one protocol or by identifying the factor that decides the outcome",
    ),
}


def issue_key(gap: dict[str, Any]) -> str:
    return "future-work" if gap.get("subtype") == "future-work" else gap["kind"]


def gap_issue(gap: dict[str, Any]) -> str:
    """The gap in one line for the prompts: its title, which is the limitation or the disputed finding."""
    return str(gap.get("title") or "").strip()


def fallback_queries(gap: dict[str, Any], topic: str) -> list[str]:
    issue = gap_issue(gap)
    if gap.get("kind") == "contradiction":
        return [issue, f"{issue} {topic}", f"{issue} conflicting results"]
    return [issue, f"{issue} {topic}", f"overcoming {issue}"]


async def write_queries(llm: Any, gap: dict[str, Any], topic: str) -> list[str]:
    what, _ = ISSUE[issue_key(gap)]
    try:
        out = await llm.json(
            task="textcheck.queries",
            system=system(
                "textcheck.queries",
                f"The gap below is {what}. Write 3 to 5 different literature searches that would find a paper "
                "that addresses it, using synonyms and the jargon of the field. Each search is a short keyword phrase.",
            ),
            prompt=f"KIND: {gap['kind']}\nTOPIC: {topic}\nGAP: {gap_issue(gap)}\nSTATEMENT: {gap.get('claim', '')}",
            schema=QUERIES_SCHEMA,
        )
        qs = [q.strip() for q in out.get("queries", []) if isinstance(q, str) and q.strip()]
    except Exception:
        qs = []
    return list(dict.fromkeys(qs))[:5] or fallback_queries(gap, topic)


def first_year(gap: dict[str, Any]) -> int:
    years = [int(q.get("year") or 0) for q in gap.get("quotes") or [] if q.get("year")]
    return min(years) if years else 0


async def gather_candidates(
    ctx: StageContext, gap: dict[str, Any], queries: list[str]
) -> list[dict[str, Any]]:
    """Searched papers that are not the gap's own papers and are not older than its first report."""
    jobs = [tribunal._search(ctx.openalex, q, m, ctx.until) for q in queries for m in ("keyword", "semantic")]
    results = await asyncio.gather(*jobs)
    if jobs and all(r is None for r in results):
        raise OpenAlexError("OpenAlex: every prior-work search failed")
    found: dict[str, dict[str, Any]] = {}
    for batch in results:
        for p in batch or []:
            if ctx.until:
                p = {**p, "citations": citations_as_of(p, ctx.until)}
            found.setdefault(p["id"], p)
    own = set(gap.get("paperIds") or [])
    since = first_year(gap)
    pool = [p for p in found.values() if p["id"] not in own and int(p.get("year") or 0) >= since]
    issue = gap_issue(gap)
    ranked = tribunal.rank_candidates(
        pool, [issue, issue], ctx.project["topic"], set(), lists=[r or [] for r in results], keep=tribunal.SCREEN_POOL
    )
    return await tribunal.screen_candidates(ctx, ranked)


def _paper_block(n: int, p: dict[str, Any]) -> str:
    return f"### PAPER {n}\nTITLE: {p.get('title') or ''}\nABSTRACT: {(p.get('abstract') or '').strip()}\n"


def verified(p: dict[str, Any], quote: str) -> dict[str, Any] | None:
    """The quote with its span if it is an exact substring of the paper's title and abstract."""
    text = evidence_text(p)
    span = find_span(text, quote or "")
    return {"text": text[span[0] : span[1]], "span": list(span)} if span else None


async def ask_candidates(llm: Any, gap: dict[str, Any], papers: list[dict[str, Any]], topic: str) -> list[dict[str, Any]]:
    """One quoted answer per paper: {"answer": "addresses" | "partly" | "no", "quote": {...} | None}."""
    what, must = ISSUE[issue_key(gap)]
    out: list[dict[str, Any]] = [{"answer": "no", "quote": None} for _ in papers]
    for start in range(0, len(papers), JUDGE_BATCH):
        chunk = papers[start : start + JUDGE_BATCH]
        body = (
            f"The gap below is {what}. For every paper, answer \"addresses\" if its title or abstract {must}, "
            "\"partly\" if it addresses only part of it or only in a narrower setting, and \"no\" otherwise "
            "(also when the paper only mentions the issue as background). For \"addresses\" and \"partly\", copy "
            "the shortest fragment that shows it, verbatim from the text; for \"no\", leave the quote empty."
        )
        prompt = f"TOPIC: {topic}\nGAP: {gap_issue(gap)}\nSTATEMENT: {gap.get('claim', '')}\n\n" + "\n".join(
            _paper_block(n, p) for n, p in enumerate(chunk, 1)
        )
        try:
            res = await llm.json(task="textcheck.judge", system=system("textcheck.judge", body), prompt=prompt, schema=JUDGE_SCHEMA)
        except Exception as e:
            log.warning("text-gap check failed for a batch: %s", e)
            continue
        for a in res.get("papers") or []:
            try:
                i = int(a.get("n")) - 1
            except (TypeError, ValueError):
                continue
            if not 0 <= i < len(chunk) or a.get("answer") not in ("addresses", "partly"):
                continue
            q = verified(chunk[i], a.get("quote") or "")
            if q:
                out[start + i] = {"answer": a["answer"], "quote": q}
    return out


async def confirm(llm: Any, gap: dict[str, Any], paper: dict[str, Any], topic: str) -> dict[str, Any] | None:
    """The stricter second question for a would-be closer: its verified quote, or None."""
    _, must = ISSUE[issue_key(gap)]
    body = (
        f"Answer \"yes\" only if the title or abstract of this paper {must}, and copy the sentence that says so "
        "verbatim. Answer \"no\" if it only mentions the issue, studies a related problem, or you are unsure."
    )
    prompt = f"TOPIC: {topic}\nGAP: {gap_issue(gap)}\n\n{_paper_block(1, paper)}"
    try:
        res = await llm.json(task="textcheck.confirm", system=system("textcheck.confirm", body), prompt=prompt, schema=CONFIRM_SCHEMA)
    except Exception as e:
        log.warning("text-gap confirmation failed: %s", e)
        raise
    if res.get("answer") != "yes":
        return None
    return verified(paper, res.get("quote") or "")


async def judge(llm: Any, gap: dict[str, Any], papers: list[dict[str, Any]], topic: str) -> dict[str, Any]:
    answers = await ask_candidates(llm, gap, papers, topic)
    order = sorted(
        (i for i, a in enumerate(answers) if a["answer"] == "addresses"), key=lambda i: -(papers[i].get("citations") or 0)
    )
    asked = failed = 0
    closers: list[int] = []
    for start in range(0, len(order), CONFIRM_TOP):
        for i in order[start : start + CONFIRM_TOP]:
            asked += 1
            try:
                q = await confirm(llm, gap, papers[i], topic)
            except Exception:
                failed += 1
                answers[i] = {"answer": "no", "quote": None}
                continue
            if q:
                answers[i] = {"answer": "closes", "quote": q}
                closers.append(i)
            else:
                answers[i] = {"answer": "no", "quote": None}  # not confirmed: no evidence either way
        if closers:
            break
    verdict, best = "open", None
    for kind, name in (("closes", "closed"), ("partly", "partial")):
        pool = [i for i, a in enumerate(answers) if a["answer"] == kind]
        if pool:
            verdict, best = name, max(pool, key=lambda i: papers[i].get("citations") or 0)
            break
    prior = None
    if best is not None:
        p, q = papers[best], answers[best]["quote"]
        who = f"{p.get('authors', 'Unknown')} ({p.get('year', 'n.d.')})"
        lead = "address this directly" if verdict == "closed" else "address part of this"
        prior = tribunal.prior_work(p, f"{who} {lead}: “{q['text']}”")
    return {
        "verdict": verdict, "prior": prior, "answers": answers, "closing": len(closers),
        "unfinished": asked > 0 and failed == asked,
    }


def candidate_entry(p: dict[str, Any], a: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": p["id"], "title": p["title"], "authors": p.get("authors", "Unknown"), "year": int(p.get("year") or 0),
        "doi": p.get("doi", ""), "facets": {}, "match": {"closes": "closes", "partly": "partial"}.get(a["answer"], "none"),
        **({"quote": a["quote"]} if a.get("quote") else {}),
    }


async def check_gap(ctx: StageContext, gap: dict[str, Any]) -> str:
    topic = ctx.project["topic"]
    queries = await write_queries(ctx.llm, gap, topic)
    papers = await gather_candidates(ctx, gap, queries)
    res = await judge(ctx.llm, gap, papers, topic)
    if res["unfinished"]:
        raise RuntimeError("every confirmation question failed")  # the gap stays unchecked
    verdict, prior = res["verdict"], res["prior"]
    ctx.db.gaps.update_one(
        {"_id": gap["_id"]},
        {
            "$set": {
                "tribunal": {
                    "queries": queries,
                    "candidates": [candidate_entry(p, a) for p, a in zip(papers, res["answers"])],
                    "checkedAt": now().isoformat(),
                    **({"closingPapers": res["closing"]} if verdict == "closed" else {}),
                }
            }
        },
    )
    closed_by = prior if verdict == "closed" else None
    rebuttal = prior if verdict == "partial" else None
    ctx.db.gaps.update_one({"_id": gap["_id"]}, tribunal.apply_verdict(gap, verdict, closed_by, rebuttal, res["closing"]))
    if verdict == "closed":
        return f"already addressed by {prior['authors']} ({prior['year']})"
    return "partly addressed" if verdict == "partial" else "still open"


def gaps_to_check(ctx: StageContext) -> list[dict[str, Any]]:
    gaps = [
        g
        for g in ctx.db.gaps.find({"projectId": ctx.project_id, "kind": {"$in": list(KINDS)}})
        if g.get("dismissed") is None and not g.get("setAside") and not g.get("userClosed")
    ]
    gaps.sort(key=lambda g: (-(g.get("detectorScore") or 0), g["_id"]))
    return gaps[: ctx.settings.tribunal_top_k]


async def run(ctx: StageContext) -> None:
    gaps = gaps_to_check(ctx)
    sem = asyncio.Semaphore(CONCURRENCY)

    async def one(gap: dict[str, Any]) -> None:
        async with sem:
            try:
                outcome = await check_gap(ctx, gap)
            except Exception:
                log.exception("text-gap check failed for gap %s", gap["_id"])
                outcome = None
            title = gap.get("title", "a gap")
            if outcome:
                await ctx.log(f"Checked “{title}”: {outcome}")
            else:
                await ctx.log(f"Could not finish checking “{title}”; it stays unchecked.")

    await asyncio.gather(*(one(g) for g in gaps))
