"""Gap reports with a citation check.

The model writes a report from a closed set of facts: the cell labels, the map
counts, numbered verified quotations and the prior-work result. A sentence
without a valid citation is dropped, and every quotation is checked against its
source text again right before it is saved.
"""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Any

from backend.llm.prompts import system
from backend.pipeline import extract as extract_mod
from backend.pipeline.base import StageContext, dim_value_label, find_span, has_value, now

try:  # written by the confidence stage; the local version below mirrors its formula
    from backend.pipeline.confidence import rank as _rank
except ImportError:  # pragma: no cover - depends on build order
    _rank = None

log = logging.getLogger(__name__)

TOP_GAPS = 10
MAX_EVIDENCE = 8
_CITE = re.compile(r"\s*\[(\d+(?:\s*,\s*\d+)*)\]")

REPORT_SCHEMA = {
    "type": "object",
    "properties": {
        "claim": {"type": "string"},
        "question": {"type": "string"},
        "feasibility": {"type": "number"},
        "study": {
            "type": "object",
            "properties": {k: {"type": "string"} for k in ("data", "method", "baseline", "metric")},
            "required": ["data", "method", "baseline", "metric"],
        },
        "warrant": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"text": {"type": "string"}, "cites": {"type": "array", "items": {"type": "integer"}}},
                "required": ["text", "cites"],
            },
        },
    },
    "required": ["claim", "question", "feasibility", "study", "warrant"],
}


def p_open(gap: dict[str, Any]) -> float:
    if gap.get("pOpenOverride") is not None:
        return float(gap["pOpenOverride"])
    c = gap.get("confidence")
    if c:
        pi, d = float(c["prior"]), float(c["coverage"]) * float(c["extraction"])
        p = (1 - pi) / ((1 - pi) + pi * (1 - d))
        return p / 2 if gap.get("verdict") == "partial" else p
    return 0.2


def compute_rank(gap: dict[str, Any]) -> float:
    """Detector strength x likelihood of being open x feasibility."""
    if _rank is not None:
        try:
            return float(_rank(gap))
        except Exception:
            pass
    return float(gap.get("detectorScore") or 0) * p_open(gap) * (0.5 + float(gap.get("feasibility") or 0) / 2)


def _value_evidence(p: dict[str, Any], dim_id: str, value_id: str) -> dict[str, Any] | None:
    """The quote for the paper's value `value_id` (primary or secondary); the primary's if it has no match."""
    if (p.get("facets") or {}).get(dim_id) != value_id:
        ev = ((p.get("alsoEvidence") or {}).get(dim_id) or {}).get(value_id)
        if ev:
            return ev
        if has_value(p, dim_id, value_id):
            return None
    return (p.get("facetEvidence") or {}).get(dim_id)


def gather_evidence(papers: list[dict[str, Any]], cell: dict[str, str]) -> list[dict[str, Any]]:
    """Verified quotations from the most cited papers on the gap's neighbouring cells."""
    near = [p for p in papers if any(has_value(p, d, v) for d, v in cell.items())]
    near.sort(key=lambda p: -(p.get("citations") or 0))
    out: list[dict[str, Any]] = []
    for p in near[:5]:
        src = extract_mod.evidence_text(p)
        items = [_value_evidence(p, d, v) for d, v in cell.items()]
        items += (p.get("claims") or [])[:1] + (p.get("limitations") or [])[:1]
        seen: set[str] = set()
        for it in items:
            if not it or not it.get("text") or it["text"] in seen:
                continue
            span = find_span(src, it["text"])
            if span is None:
                continue
            seen.add(it["text"])
            out.append({"paper": p, "text": src[span[0] : span[1]], "span": span})
            if len(seen) >= 2:
                break
        if len(out) >= MAX_EVIDENCE:
            break
    return out[:MAX_EVIDENCE]


def build_prompt(labels: list[str], grounds: list[str], evidence: list[dict[str, Any]], prior: str) -> str:
    lines = [f"GAP: {labels[0]} × {labels[-1]}" if len(labels) > 1 else f"GAP: {labels[0]}", "GROUNDS:"]
    lines += [f"- {g}" for g in grounds]
    lines.append("EVIDENCE:")
    for i, e in enumerate(evidence, 1):
        p = e["paper"]
        lines.append(f"[{i}] “{e['text']}” — {p.get('authors', 'Unknown')} ({p.get('year', 'n.d.')})")
    lines.append(f"PRIOR WORK: {prior}")
    return "\n".join(lines)


def prior_summary(gap: dict[str, Any]) -> str:
    checked = len((gap.get("tribunal") or {}).get("candidates") or [])
    if gap.get("rebuttal"):
        r = gap["rebuttal"]
        return f"{r['authors']} ({r['year']}) come closest: {r['why']}"
    return f"{checked} candidate papers were examined and none fills the gap."


def cited_numbers(sentence: dict[str, Any], n: int) -> list[int]:
    nums = [int(c) for c in sentence.get("cites") or [] if isinstance(c, int)]
    for m in _CITE.finditer(sentence.get("text", "")):
        nums += [int(x) for x in m.group(1).split(",")]
    return [x for x in dict.fromkeys(nums) if 1 <= x <= n]


def clean(text: str) -> str:
    return _CITE.sub("", text).strip()


def vet_warrant(sentences: list[dict[str, Any]], n: int) -> tuple[str, list[int]]:
    """Keep only sentences with a valid citation; return the text and the evidence numbers cited, in order."""
    kept, cited = [], []
    for s in sentences:
        nums = cited_numbers(s, n)
        text = clean(s.get("text", ""))
        if nums and text:
            kept.append(text)
            cited += [x for x in nums if x not in cited]
    return " ".join(kept), cited


def final_quotes(evidence: list[dict[str, Any]], cited: list[int]) -> list[dict[str, Any]]:
    """Quote objects for the cited evidence, each re-verified against its source text."""
    quotes = []
    for n in cited:
        e = evidence[n - 1]
        p = e["paper"]
        src = extract_mod.evidence_text(p)
        span = find_span(src, e["text"])
        if span is None:
            continue
        section = "Title" if span[1] <= len(p.get("title", "")) else "Abstract"
        quotes.append(
            {
                "text": src[span[0] : span[1]],
                "paper": p["title"],
                "authors": p.get("authors", "Unknown"),
                "year": int(p.get("year") or 0),
                "section": section,
                "span": [span[0], span[1]],
            }
        )
    return quotes


def _text(value: Any) -> str | None:
    return value.strip() if isinstance(value, str) and value.strip() else None


async def write_report(ctx: StageContext, gap: dict[str, Any], papers: list[dict[str, Any]]) -> bool:
    cell = gap.get("cell") or {}
    evidence = gather_evidence(papers, cell)
    if not evidence:
        return False
    labels = [dim_value_label(ctx.dims, d, v) for d, v in cell.items()]
    out = await ctx.llm.json(
        task="report.write",
        system=system(
            "report.write",
            "Write a short gap report using only the facts given. Each sentence of the warrant explains why the gap "
            "matters and must cite the numbered evidence that supports it (cites). Do not add facts, numbers or quotations "
            "of your own. Also give the research claim, one research question, a minimal study (data, method, baseline, "
            "metric) and a feasibility between 0 and 1. The study is an experiment a researcher in this field would run "
            "to answer the question (a dataset or benchmark, a method to test, the strongest existing baseline, and the "
            "field's usual metric); it is never a survey or count of the literature.",
        ),
        prompt=build_prompt(labels, gap.get("grounds") or [], evidence, prior_summary(gap)),
        schema=REPORT_SCHEMA,
    )
    warrant, cited = vet_warrant(out.get("warrant") or [], len(evidence))
    quotes = final_quotes(evidence, cited)
    if not warrant or not quotes:
        return False
    fields: dict[str, Any] = {"warrant": warrant, "quotes": quotes}
    if claim := _text(out.get("claim")):
        fields["claim"] = claim
    if question := _text(out.get("question")):
        fields["question"] = question
    study = out.get("study") or {}
    if all(_text(study.get(k)) for k in ("data", "method", "baseline", "metric")):
        fields["study"] = {k: study[k].strip() for k in ("data", "method", "baseline", "metric")}
    try:
        fields["feasibility"] = min(1.0, max(0.0, float(out["feasibility"])))
    except (KeyError, TypeError, ValueError):
        pass
    fields["rank"] = compute_rank({**gap, **fields})
    fields["report"] = {"writtenAt": now().isoformat(), "evidenceCount": len(evidence)}
    ctx.db.gaps.update_one({"_id": gap["_id"]}, {"$set": fields})
    return True


async def run(ctx: StageContext) -> None:
    gaps = list(
        ctx.db.gaps.find(
            {"projectId": ctx.project_id, "verdict": {"$in": ["open", "partial"]}, "dismissed": None}
        )
    )
    gaps.sort(key=lambda g: -(g.get("rank") or 0))
    papers = ctx.mapped_papers()
    sem = asyncio.Semaphore(3)

    async def one(gap: dict[str, Any]) -> bool:
        async with sem:
            try:
                return await write_report(ctx, gap, papers)
            except Exception:
                log.exception("report failed for gap %s", gap["_id"])
                return False

    results = await asyncio.gather(*(one(g) for g in gaps[:TOP_GAPS]))
    n = sum(results)
    await ctx.log(f"Wrote reports for {n} {'gap' if n == 1 else 'gaps'}")
