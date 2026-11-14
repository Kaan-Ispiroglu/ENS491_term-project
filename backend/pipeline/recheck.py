"""Second look: ask directly whether a paper covers one given value, with an exact quote.

The general extraction reads a paper once against every dimension and often
leaves a dimension unassigned, or picks one value where the paper has two. An
unassigned dimension is not evidence of absence, so before a combination is
reported as unstudied (detect) or a paper is ruled out as prior work (prior-work
check, watch, challenge) the paper is asked one specific question about the
missing value. The answer only counts with a quote that is an exact substring
of the paper's text, so the verdict stays a structured match.

CONTRACT:
  async def ask_value(llm, dims, dim_id, value_id, papers, topic) -> list[dict | None]
    One entry per paper: {"answer": "does" | "mentions", "text", "span"} or None
    ("no", no verified quote, or the call failed).
  async def read_and_match(llm, dims, cell, papers, extractions, topic, confirm=False) -> list[str]
    'closes' | 'partial' | 'none' per paper. Adds extraction["also"][dimId] =
    {"value", "answer", "text", "span"} for values found by the second look. With
    confirm=True a paper closes only if both values pass the direct question: the answers
    for sides the extraction assigned are stored in extraction["confirmed"][dimId] =
    {"value", "answer": "does" | "mentions" | "no" | "unknown", ["text", "span"]}.
  async def confirm_closers(llm, dims, cell, papers, extractions, topic, idx) -> tuple[int, int]
    Asks the direct question for the assigned sides of the papers at `idx`; returns
    (questions asked, questions that failed).
  def covers(extraction, dim_id, value_id, strict=False) -> bool
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from backend.llm.prompts import system
from backend.pipeline.base import dim_name, dim_value_label, find_span, sentence_span

log = logging.getLogger(__name__)

BATCH_SIZE = 8
CONCURRENCY = 4

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "papers": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "n": {"type": "integer"},
                    "answer": {"type": "string", "enum": ["does", "mentions", "no"]},
                    "quote": {"type": "string"},
                },
                "required": ["n", "answer", "quote"],
            },
        }
    },
    "required": ["papers"],
}

SYSTEM_BODY = """
You check research papers against one property. For every numbered paper answer:
- "does": the paper's own work has the property (it is the method, data, setting or target of what the
  paper itself contributes). Synonyms and abbreviations of the property count.
- "mentions": the text refers to the property only as background, motivation, related work, a comparison
  or future work. A sentence about why the problem matters, or about what the field or other methods do,
  is "mentions" even when it names the property.
- "no": the title and abstract do not refer to it.
For "does" the quote must be the title or a sentence about what this paper itself proposes, uses, tests
or estimates. If no such sentence shows the property, the answer is not "does".
For "does" and "mentions" copy, verbatim from the title or abstract, the sentence fragment that shows it.
For "no" leave the quote empty. Never paraphrase a quote. Judge only from the text given.
Return one entry per paper with its number n.
"""


def _text(paper: dict[str, Any]) -> str:
    return f"{paper.get('title') or ''}\n{paper.get('abstract') or ''}"


def _prompt(dims: list[dict[str, Any]], dim_id: str, value_id: str, papers: list[dict[str, Any]], topic: str) -> str:
    others = [
        v["label"] for d in dims if d["id"] == dim_id for v in d["values"] if v["id"] != value_id
    ]
    lines = [
        f"Topic: {topic}",
        f"PROPERTY: {dim_name(dims, dim_id)}",
        f"VALUE: {dim_value_label(dims, dim_id, value_id)}",
        f"OTHER VALUES (not asked about): {'; '.join(others)}",
        "",
        "Papers:",
    ]
    for n, p in enumerate(papers, 1):
        lines += [f"### PAPER {n}", f"TITLE: {p.get('title') or ''}", f"ABSTRACT: {p.get('abstract') or ''}", ""]
    return "\n".join(lines)


async def _ask_batch(llm, dims, dim_id, value_id, batch, topic, start=0, failed=None) -> list[dict[str, Any] | None]:
    try:
        res = await llm.json(
            task="recheck.value",
            system=system("recheck.value", SYSTEM_BODY),
            prompt=_prompt(dims, dim_id, value_id, batch, topic),
            schema=SCHEMA,
        )
    except Exception as e:
        log.warning("second-look call failed: %s", e)
        if failed is not None:
            failed.update(range(start, start + len(batch)))
        return [None] * len(batch)
    out: list[dict[str, Any] | None] = [None] * len(batch)
    for entry in (res or {}).get("papers") or []:
        n, answer = entry.get("n"), entry.get("answer")
        if not isinstance(n, int) or not 1 <= n <= len(batch) or answer not in ("does", "mentions"):
            continue
        text = _text(batch[n - 1])
        span = find_span(text, entry.get("quote") or "")
        if span is None or out[n - 1] is not None:
            continue  # an answer without an exact quote does not count
        span = sentence_span(text, span)
        out[n - 1] = {"answer": answer, "text": text[span[0] : span[1]], "span": list(span)}
    return out


async def ask_value(
    llm, dims: list[dict[str, Any]], dim_id: str, value_id: str, papers: list[dict[str, Any]], topic: str,
    failed: set[int] | None = None,
) -> list[dict[str, Any] | None]:
    """`failed`, if given, receives the positions of papers whose call failed (as opposed to answered "no")."""
    papers = list(papers)
    if not papers:
        return []
    sem = asyncio.Semaphore(CONCURRENCY)

    async def work(start: int) -> list[dict[str, Any] | None]:
        async with sem:
            return await _ask_batch(llm, dims, dim_id, value_id, papers[start : start + BATCH_SIZE], topic, start, failed)

    parts = await asyncio.gather(*(work(s) for s in range(0, len(papers), BATCH_SIZE)))
    return [x for part in parts for x in part]


def covers(extraction: dict[str, Any], dim_id: str, value_id: str, strict: bool = False) -> bool:
    """The paper has the value: assigned by the extraction, or found by the second look as its own work.

    In strict mode an assigned value only counts once the direct question confirmed it with "does".
    A secondary value (`alsoFacets`) is an assigned value too: it came with its own verified quote,
    so it counts in the default mode and needs the same confirmation in strict mode.
    """
    assigned = (extraction.get("facets") or {}).get(dim_id) == value_id or value_id in (
        (extraction.get("alsoFacets") or {}).get(dim_id) or []
    )
    if assigned:
        if not strict:
            return True
        conf = (extraction.get("confirmed") or {}).get(dim_id) or {}
        if conf.get("value") == value_id and conf.get("answer") == "does":
            return True
    also = (extraction.get("also") or {}).get(dim_id) or {}
    return also.get("value") == value_id and also.get("answer") == "does"


def _refers_to(extraction: dict[str, Any], dim_id: str, value_id: str) -> bool:
    """The second look or the confirmation found the value only mentioned."""
    for key in ("also", "confirmed"):
        a = (extraction.get(key) or {}).get(dim_id) or {}
        if a.get("value") == value_id and a.get("answer") == "mentions":
            return True
    return False


def match_kind(extraction: dict[str, Any], cell: dict[str, str], strict: bool = False) -> str:
    """'closes' if the paper covers both values; 'partial' if it covers one and refers to the other."""
    (d1, v1), (d2, v2) = list(cell.items())
    if strict and match_kind(extraction, cell) != "closes":
        return match_kind(extraction, cell)  # only a would-be closer needs confirming
    c1, c2 = covers(extraction, d1, v1, strict), covers(extraction, d2, v2, strict)
    if c1 and c2:
        return "closes"
    if c1 != c2:
        d, v = (d2, v2) if c1 else (d1, v1)
        if _refers_to(extraction, d, v):
            return "partial"
    return "none"


async def confirm_closers(
    llm, dims: list[dict[str, Any]], cell: dict[str, str], papers: list[dict[str, Any]],
    extractions: list[dict[str, Any]], topic: str, idx: list[int],
) -> tuple[int, int]:
    """Ask the direct question for each side the extraction assigned, for the papers at `idx`.

    Batched per (dimension, value) across papers. Returns (questions asked, questions that failed);
    a failed question is stored as "unknown" and does not confirm.
    """
    asked = failed_n = 0
    for d, v in cell.items():
        rows = [i for i in idx if covers(extractions[i], d, v) and not covers(extractions[i], d, v, strict=True)]
        if not rows:
            continue
        failed: set[int] = set()
        answers = await ask_value(llm, dims, d, v, [papers[i] for i in rows], topic, failed=failed)
        for pos, (i, a) in enumerate(zip(rows, answers)):
            asked += 1
            if a:
                entry = {"value": v, **a}
            elif pos in failed:
                failed_n += 1
                entry = {"value": v, "answer": "unknown"}
            else:
                entry = {"value": v, "answer": "no"}
            extractions[i].setdefault("confirmed", {})[d] = entry
    return asked, failed_n


async def read_and_match(
    llm, dims: list[dict[str, Any]], cell: dict[str, str], papers: list[dict[str, Any]],
    extractions: list[dict[str, Any]], topic: str, confirm: bool = False,
) -> list[str]:
    """Match every paper against the cell, asking about the missing value where a paper has exactly one.

    With `confirm`, a paper that would close is asked about the sides the extraction assigned too and
    closes only if both pass (strict matching).
    """
    (d1, v1), (d2, v2) = list(cell.items())
    todo: dict[tuple[str, str], list[int]] = {}
    for i, e in enumerate(extractions):
        c1, c2 = covers(e, d1, v1), covers(e, d2, v2)
        if c1 != c2:
            d, v = (d2, v2) if c1 else (d1, v1)
            if ((e.get("also") or {}).get(d) or {}).get("value") != v:
                todo.setdefault((d, v), []).append(i)
    for (d, v), idx in todo.items():
        answers = await ask_value(llm, dims, d, v, [papers[i] for i in idx], topic)
        for i, a in zip(idx, answers):
            if a:
                extractions[i].setdefault("also", {})[d] = {"value": v, **a}
    if confirm:
        closers = [i for i, e in enumerate(extractions) if match_kind(e, cell) == "closes"]
        await confirm_closers(llm, dims, cell, papers, extractions, topic, closers)
    return [match_kind(e, cell, strict=confirm) for e in extractions]
