"""Conflicting findings: gaps that need no dimension (CONTRADICTION_GAPS=1, off by default).

The extract stage already copies every paper's main findings (`claims`) verbatim. This stage:

1. Re-verifies each claim as an exact substring of the paper's title and abstract.
2. Asks the model, in chunks, to group claims about the same question and to say for each member
   whether it supports or contradicts the group's proposition.
3. Keeps a group only if at least MIN_SIDE_PAPERS different papers stand on each side, at least
   MIN_CONFLICT_PAPERS papers in all, and no paper is on both sides.
4. Asks a second, separate question for the most cited finding of each side: do these two findings
   really conflict about the same thing? A group whose pair is not confirmed is dropped.

The gap carries quotes from both sides, so a reader sees the disagreement in the papers' own words.
"""

from __future__ import annotations

import logging
from collections import Counter
from typing import Any

from backend.llm.prompts import system
from backend.pipeline.base import StageContext

log = logging.getLogger(__name__)

CHUNK = 100
MIN_SIDE_PAPERS = 1
MIN_CONFLICT_PAPERS = 3
QUOTES_PER_SIDE = 3

GROUPS_SCHEMA = {
    "type": "object",
    "properties": {
        "groups": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "proposition": {"type": "string"},
                    "supports": {"type": "array", "items": {"type": "integer"}},
                    "contradicts": {"type": "array", "items": {"type": "integer"}},
                },
                "required": ["proposition", "supports", "contradicts"],
            },
        }
    },
    "required": ["groups"],
}
CONFLICT_SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string", "enum": ["conflict", "compatible", "unrelated"]}},
    "required": ["answer"],
}


def _items(papers: list[dict[str, Any]]) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    from backend.pipeline.detect import _verified_quote

    out = []
    for p in papers:
        if not p.get("year"):
            continue
        for c in p.get("claims") or []:
            q = _verified_quote(p, c)
            if q:
                out.append((p, q))
    return out


def _by_paper(members: list[tuple[dict, dict]]) -> dict[str, tuple[dict, dict]]:
    """First claim per paper, keeping the order given."""
    out: dict[str, tuple[dict, dict]] = {}
    for p, q in members:
        out.setdefault(p["id"], (p, q))
    return out


async def confirm_conflict(ctx: StageContext, proposition: str, a: dict[str, Any], b: dict[str, Any]) -> bool:
    body = (
        "Two papers state the findings below. Answer \"conflict\" only if they make opposite claims about the "
        "same question, \"compatible\" if both can be true at once (for example because they study different "
        "settings and say so), and \"unrelated\" if they are about different questions."
    )
    prompt = f"PROPOSITION: {proposition}\nFINDING_A: {a['text']}\nFINDING_B: {b['text']}"
    try:
        res = await ctx.llm.json(task="detect.conflict", system=system("detect.conflict", body), prompt=prompt, schema=CONFLICT_SCHEMA)
    except Exception as e:
        log.warning("conflict confirmation failed: %s", e)
        return False
    return res.get("answer") == "conflict"


async def group_claims(ctx: StageContext, papers: list[dict[str, Any]]) -> list[dict[str, Any]]:
    items = _items(papers)
    out: list[dict[str, Any]] = []
    for start in range(0, len(items), CHUNK):
        chunk = items[start : start + CHUNK]
        numbered = "\n".join(f"{n}. {q['text']}" for n, (_, q) in enumerate(chunk, 1))
        body = (
            "Below are findings that papers in one research field state about their own results. Find groups of "
            "findings that answer the same question in opposite ways. For each group, write the question as one "
            "plain proposition (under fifteen words), and list the numbers of the findings that support it and "
            "of those that contradict it. Leave out findings that nobody disagrees with."
        )
        try:
            res = await ctx.llm.json(
                task="detect.contradictions",
                system=system("detect.contradictions", body),
                prompt=f"Field: {ctx.project.get('topic', '')}\n\nFindings:\n{numbered}",
                schema=GROUPS_SCHEMA,
            )
        except Exception as e:
            log.warning("claim grouping failed: %s", e)
            continue
        for g in res.get("groups") or []:
            prop = str(g.get("proposition") or "").strip().rstrip(".")

            def side(key: str) -> list[tuple[dict, dict]]:
                idx = sorted({int(i) - 1 for i in g.get(key) or [] if isinstance(i, int) and 1 <= i <= len(chunk)})
                return [chunk[i] for i in idx]

            sup, con = _by_paper(side("supports")), _by_paper(side("contradicts"))
            both = set(sup) & set(con)
            for pid in both:  # a paper on both sides is evidence for neither
                sup.pop(pid), con.pop(pid)
            if not prop or len(sup) < MIN_SIDE_PAPERS or len(con) < MIN_SIDE_PAPERS:
                continue
            if len(sup) + len(con) < MIN_CONFLICT_PAPERS:
                continue
            cite = lambda m: -(m[0].get("citations") or 0)  # noqa: E731
            sup_l, con_l = sorted(sup.values(), key=cite), sorted(con.values(), key=cite)
            if not await confirm_conflict(ctx, prop, sup_l[0][1], con_l[0][1]):
                continue
            out.append({"proposition": prop, "supports": sup_l, "contradicts": con_l})
    return out


def _dominant_cell(dims: list[dict[str, Any]], members: list[tuple[dict, dict]]) -> dict[str, str] | None:
    """The value more than half the papers share on some dimension, as in limitation_gap."""
    n = len(members)
    best = (0.0, None)
    for d in dims:
        c = Counter((p.get("facets") or {}).get(d["id"]) for p, _ in members)
        c.pop(None, None)
        if c:
            v, k = c.most_common(1)[0]
            if k / n > 0.5 and k / n > best[0]:
                best = (k / n, (d["id"], v))
    return {best[1][0]: best[1][1]} if best[1] else None


def _quote(p: dict[str, Any], q: dict[str, Any]) -> dict[str, Any]:
    return {
        "text": q["text"], "paper": p.get("title", ""), "authors": p.get("authors", ""), "year": p["year"],
        "section": "Title" if q["span"][1] <= len(p.get("title") or "") else "Abstract", "span": list(q["span"]),
    }


def contradiction_gap(ctx: StageContext, g: dict[str, Any]) -> dict[str, Any]:
    from backend.pipeline.detect import gap_id

    sup, con = g["supports"], g["contradicts"]
    members = sup + con
    n, a, b = len(members), len(sup), len(con)
    years = sorted(p["year"] for p, _ in members)
    balance = min(a, b) / max(a, b)
    score = 0.5 * min(1.0, n / 6) + 0.3 * balance + 0.2 * min(1.0, (years[-1] - years[0]) / 6)
    cell = _dominant_cell(ctx.dims, members)
    prop = g["proposition"]
    key = f"contradiction|{prop.lower()}" + ("|" + "=".join(next(iter(cell.items()))) if cell else "")
    quotes = [_quote(p, q) for p, q in sup[:QUOTES_PER_SIDE]] + [_quote(p, q) for p, q in con[:QUOTES_PER_SIDE]]
    paper_word = lambda k: "paper" if k == 1 else "papers"  # noqa: E731
    return {
        "id": gap_id(ctx.project_id, key),
        "kind": "contradiction",
        "title": prop,
        "claim": (
            f"Papers disagree on whether {prop[0].lower() + prop[1:]}: {a} {paper_word(a)} report it and "
            f"{b} {paper_word(b)} report the opposite."
        ),
        **({"cell": cell} if cell else {}),
        "cells2d": False,
        "paperIds": sorted(p["id"] for p, _ in members),
        "detectorScore": score,
        "feasibility": 0.5,
        "grounds": [
            f"{a} {paper_word(a)} support this finding; the first {min(a, QUOTES_PER_SIDE)} quotes are theirs.",
            f"{b} {paper_word(b)} report the opposite; the last {min(b, QUOTES_PER_SIDE)} quotes are theirs.",
            f"The papers were published between {years[0]} and {years[-1]}.",
        ],
        "warrant": "Findings that disagree with no paper explaining why point to a factor nobody has measured yet.",
        "quotes": quotes,
        "question": f"What explains why papers disagree on whether {prop[0].lower() + prop[1:]}?",
        "study": {
            "data": "The benchmarks or settings used on both sides of the disagreement",
            "method": "Run the methods of both sides under one protocol and vary the setting that differs",
            "baseline": "Each side's result as published",
            "metric": "The measure both sides report, compared per setting",
        },
    }
