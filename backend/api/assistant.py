"""POST /api/assistant: a research assistant that answers only from the map.

The model sees a numbered context and must cite it. Its reply is then checked
in code: unknown citations are removed, sources renumbered in order of first
use, and map commands validated against the project.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from fastapi import APIRouter, Depends, HTTPException

from backend.api.auth import current_user
from backend.config import get_settings
from backend.llm.prompts import system
from backend.llm.router import LLMError, get_router
from backend.pipeline.base import find_span
from backend.pipeline.assistant_context import Context, build_context
from backend.store.models import AssistantRequest, Question, Reply, ReplyAction, dump
from backend.store.mongo import get_db

log = logging.getLogger(__name__)
router = APIRouter()

KINDS = {"all", "empty-cell", "bridge", "contradiction", "persistent"}
KIND_PHRASE = {
    "all": "all kinds of gaps",
    "empty-cell": "unstudied combinations",
    "bridge": "missing links",
    "contradiction": "conflicting findings",
    "persistent": "recurring limitations",
}
READING_OFF = "Reading a single paper is turned off on this server, so this answer uses the map only."
READING_RULES = """
- A paper is open for reading: its passages are listed under PAPER OPEN FOR READING. Answer from those passages first and cite their numbers. If they do not contain the answer, say so in one sentence before using anything else in the context.
"""
UNAVAILABLE = "The research assistant is not available right now. Please try again in a few minutes."
NO_ANSWER = "I could not find an answer to that in this map."

SCHEMA = {
    "type": "object",
    "properties": {
        "text": {"type": "string"},
        "cites": {"type": "array", "items": {"type": "integer"}},
        "command": {
            "type": "object",
            "properties": {
                "type": {"type": "string", "enum": ["none", "axes", "filter"]},
                "x": {"type": "string"},
                "y": {"type": "string"},
                "kind": {"type": "string"},
            },
            "required": ["type"],
        },
        "suggestions": {"type": "array", "items": {"type": "string"}},
        "clarify": {
            "type": "object",
            "properties": {
                "kind": {"type": "string", "enum": ["none", "dimension", "gap", "value"]},
                "dim": {"type": "string"},
            },
            "required": ["kind"],
        },
    },
    "required": ["text", "cites", "command"],
}

SYSTEM = """
You are the research assistant of a literature map. Answer the user's question using only the numbered context.
Rules:
- Every factual sentence must end with one or more source markers such as [3], using the source numbers shown in the context. Never cite a number that is not in the context.
- If the map does not contain the answer, say so plainly in one sentence and do not guess.
- Write plain academic English. Use short paragraphs separated by a blank line, "- " for bullet lists, and **bold** sparingly.
- Quote a paper only with a quote shown in the context, word for word.
- Never mention internal system names, scores or methods. There is no likelihood percentage: describe how open a gap looks only with the band shown in the context ("Likely still open", "Uncertain", "Probably already studied", "Not checked yet"), and never state a percentage for it.
- Set command.type to "axes" with x and y (dimension ids from the context) when the user asks to view or compare dimensions, to "filter" with kind (all, empty-cell, bridge, contradiction or persistent) when the user asks to see a kind of gap, otherwise "none". Leave unused command fields empty.
- cites lists the source numbers you used.
- suggestions: two or three short follow-up questions (under 80 characters, each ending with "?") the user may want to ask next, answerable from this map.
- clarify: use kind "dimension", "gap" or "value" only when the question cannot be answered without knowing which dimension, which gap, or which value of a dimension (then set dim to that dimension's id) the user means; in that case text is one short sentence saying what you need. Otherwise use kind "none". A short reply such as a dimension name is the answer to your earlier question: combine it with the earlier messages instead of asking again.
"""

_MARK = re.compile(r"\[(\d+)\]")


def _sentences(line: str) -> list[str]:
    """Split a line into sentences, keeping trailing markers with their sentence."""
    out, pos = [], 0
    for m in re.finditer(r"(?<=[.!?])((?:\s*\[\d+\])*)\s+(?=[A-Z“\"*(])", line):
        out.append(line[pos : m.end(1)])
        pos = m.end()
    out.append(line[pos:])
    return [s.strip() for s in out if s.strip()]


_QUOTED = re.compile(r"“([^”]*)”|\"([^\"]*)\"")


def _invented_quote(sentence: str, context: str) -> bool:
    """A quoted passage of 12 or more characters that is not in the context (shorter ones are names)."""
    return any(
        len(passage := (m.group(1) or m.group(2) or "").strip()) >= 12 and find_span(context, passage) is None
        for m in _QUOTED.finditer(sentence)
    )


def clean_text(text: str, n_sources: int, context: str | None = None) -> tuple[str, list[int]]:
    """Drop sentences citing unknown sources, uncited sentences that state a number, and (when the
    context is given) sentences that quote a passage the context does not contain; renumber the rest
    by first use.

    Returns the new text and the old source numbers in new order (new n = index + 1).
    """
    order: list[int] = []
    paragraphs: list[str] = []
    for block in re.split(r"\n\s*\n", text.strip()):
        lines: list[str] = []
        for line in block.split("\n"):
            bullet = line.startswith("- ")
            kept = []
            for s in _sentences(line[2:] if bullet else line):
                nums = [int(n) for n in _MARK.findall(s)]
                if any(not 1 <= n <= n_sources for n in nums):
                    continue
                # Counts, percentages and years are claims; without a source they go.
                if not nums and re.search(r"\d", _MARK.sub("", s)):
                    continue
                if context is not None and _invented_quote(s, context):
                    continue
                kept.append(s)
            if not kept:
                continue
            joined = " ".join(kept)
            lines.append(("- " if bullet else "") + joined)
        if lines:
            paragraphs.append("\n".join(lines))
    result = "\n\n".join(paragraphs)

    def renumber(m: re.Match[str]) -> str:
        old = int(m.group(1))
        if old not in order:
            order.append(old)
        return f"[{order.index(old) + 1}]"

    return _MARK.sub(renumber, result), order


def validate_command(raw: Any, project: dict[str, Any] | None) -> tuple[dict[str, Any], str] | None:
    """A command the web can apply, with its plain description, or None."""
    if not project or not isinstance(raw, dict):
        return None
    names = {d["id"]: d["name"] for d in project.get("dims") or []}
    if raw.get("type") == "axes":
        x, y = raw.get("x") or None, raw.get("y") or None
        x = x if x in names else None
        y = y if y in names else None
        if x and y and x == y:
            x = None
        if x and y:
            return {"type": "axes", "x": x, "y": y}, f"Map set to {names[y]} by {names[x]}."
        if y:
            return {"type": "axes", "y": y}, f"Map rows set to {names[y]}."
        if x:
            return {"type": "axes", "x": x}, f"Map columns set to {names[x]}."
    if raw.get("type") == "filter" and raw.get("kind") in KINDS:
        return {"type": "filter", "kind": raw["kind"]}, f"Gap list filtered to {KIND_PHRASE[raw['kind']]}."
    return None


def _prompt(ctx: Context, body: AssistantRequest) -> str:
    history = "\n".join(f"{m.role.upper()}: {m.text[:600]}" for m in body.history[-6:])
    return f"CONTEXT\n{ctx.text}\n\n{'EARLIER MESSAGES\n' + history + chr(10) + chr(10) if history else ''}QUESTION: {body.question}"


def _links(ctx: Context, old_order: list[int], text: str) -> list[dict[str, str]]:
    """Links to the gaps the answer cites (at most three)."""
    links = []
    for old in old_order:
        gid = ctx.source_gap.get(old)
        src = ctx.sources[old - 1]
        if gid and src["to"] and len(links) < 3:
            links.append({"label": str(src["label"]).removeprefix("Gap: "), "to": str(src["to"])})
    if not ctx.project:
        links = [{"label": f"Open {str(ctx.sources[o - 1]['label']).removeprefix('Your map: ')}", "to": str(ctx.sources[o - 1]["to"])}
                 for o in old_order[:1] if ctx.sources[o - 1]["to"]]
    return links


def plain_reply(text: str, suggestions: list[str] | None = None) -> dict[str, Any]:
    return dump(Reply(text=text, sources=[], links=[], suggestions=suggestions or None))


def _norm(q: str) -> str:
    return re.sub(r"\W+", " ", q.lower()).strip()


def default_suggestions(ctx: Context, gap_id: str | None) -> list[str]:
    dims = (ctx.project or {}).get("dims") or []
    if ctx.paper:
        return ["What are its main findings?", "What limitations does it state?"]
    if ctx.project and gap_id and any(g["_id"] == gap_id for g in ctx.gaps):
        return ["Why is this likely still open?", "Which papers come closest?"]
    if ctx.project:
        out = ["Which gaps are most likely still open?"]
        if len(dims) >= 2:
            out.append(f"Compare {dims[0]['name']} against {dims[1]['name']}")
        return out
    return ["Which of my maps has the most open gaps?"]


def clean_suggestions(raw: Any, question: str, fallback: list[str]) -> list[str]:
    """Up to three distinct follow-ups of at most 80 characters, none repeating the question just asked.

    Model suggestions must end with "?"; if none survive, the context defaults are used.
    """
    asked = _norm(question)

    def keep(items: list[Any], need_mark: bool) -> list[str]:
        out: list[str] = []
        for item in items:
            q = " ".join(str(item).split())
            if need_mark and not q.endswith("?"):
                continue
            if 0 < len(q) <= 80 and _norm(q) != asked and all(_norm(q) != _norm(o) for o in out):
                out.append(q)
        return out[:3]

    return keep(raw if isinstance(raw, list) else [], True) or keep(fallback, False)


def clarifying_question(raw: Any, ctx: Context) -> Question | None:
    """A compact single-choice question built from the project's own dimensions, gaps or values.

    The model only says which kind of detail is missing; the options are never model-written.
    """
    if not ctx.project or not isinstance(raw, dict) or raw.get("kind") not in ("dimension", "gap", "value"):
        return None
    dims = ctx.project.get("dims") or []
    kind = raw["kind"]
    if kind == "dimension":
        opts = [{"id": d["id"], "label": d["name"], "detail": ", ".join(v["label"] for v in d["values"][:3])} for d in dims[:6]]
        prompt = "Which dimension do you mean?"
    elif kind == "gap":
        gaps = [g for g in ctx.gaps if g.get("verdict") in ("open", "partial")][:4] or ctx.gaps[:4]
        opts = [{"id": g["_id"], "label": g["title"][:80]} for g in gaps]
        prompt = "Which gap do you mean?"
    else:
        dim = next((d for d in dims if d["id"] == raw.get("dim")), dims[0] if dims else None)
        opts = [{"id": v["id"], "label": v["label"]} for v in (dim or {}).get("values", [])[:6]]
        prompt = f"Which {dim['name'].lower()} do you mean?" if dim else "Which value do you mean?"
    if len(opts) < 2:
        return None
    return Question.model_validate({"id": "clarify", "kind": "single", "prompt": prompt, "options": opts, "allowOther": True})


def build_actions(reply: dict[str, Any], ctx: Context, order: list[int], gap_id: str | None) -> list[dict[str, Any]]:
    """Buttons derived from the reply itself: a validated command, a cited gap, the gap in focus."""
    names = {d["id"]: d["name"] for d in (ctx.project or {}).get("dims") or []}
    actions: list[ReplyAction] = []
    cmd = reply.get("command")
    if cmd:
        if cmd["type"] == "axes":
            if cmd.get("x") and cmd.get("y"):
                label = f"Show {names[cmd['x']]} against {names[cmd['y']]}"
            else:
                label = f"Show {names[cmd.get('y') or cmd['x']]} on the map"
        else:
            label = f"Show {KIND_PHRASE[cmd['kind']]}"
        actions.append(ReplyAction(type="command", label=label, command=cmd))
    by_id = {g["_id"]: g for g in ctx.gaps}
    cited = [ctx.source_gap[o] for o in order if o in ctx.source_gap and ctx.source_gap[o] in by_id]
    if cited and ctx.project:
        gid = cited[0]
        actions.append(ReplyAction(type="open", label="Open the report", to=f"/p/{ctx.project['_id']}/gaps/{gid}"))
        if not by_id[gid].get("watched"):
            actions.append(ReplyAction(type="watch", label="Watch this gap", gap_id=gid))
    # An answer that cites nothing (e.g. "the map does not say") earns no buttons.
    if gap_id and gap_id in by_id and order:
        actions.append(ReplyAction(type="export", label="Download references", gap_id=gap_id, format="bib"))
    return [dump(a) for a in actions[:3]]


@router.post("/api/assistant")
async def assistant(body: AssistantRequest, user: str = Depends(current_user)) -> dict[str, Any]:
    db = get_db()
    reading = bool(body.paper_id and body.project_id and get_settings().paper_reading)
    paper = None
    if reading:
        if db.projects.find_one({"_id": body.project_id, "userId": user}, {"_id": 1}) is None:
            raise HTTPException(404, "That map was not found.")
        paper = db.papers.find_one({"projectId": body.project_id, "id": body.paper_id, "relevant": True})
        if paper is None:
            raise HTTPException(404, "That paper is not on this map.")
        if get_settings().full_text:
            from backend.pipeline.fulltext import cached_sections

            sections = cached_sections(db, paper)
            if sections:
                paper = {**paper, "fullTextSections": sections}
    ctx = build_context(db, user, body.question, body.project_id, body.gap_id, paper)
    if ctx is None:
        raise HTTPException(404, "That map was not found.")
    note = READING_OFF if body.paper_id and not get_settings().paper_reading else None
    try:
        out = await get_router().json(
            task="assistant.answer",
            system=system("assistant.answer", SYSTEM + (READING_RULES if paper else "")),
            prompt=_prompt(ctx, body),
            schema=SCHEMA,
            temperature=0.2,
            attempts=2,
        )
    except LLMError as e:
        log.warning("assistant unavailable: %s", e)
        return plain_reply(UNAVAILABLE)

    suggestions = clean_suggestions(out.get("suggestions"), body.question, default_suggestions(ctx, body.gap_id))
    ask = clarifying_question(out.get("clarify"), ctx)
    text, order = clean_text(str(out.get("text", "")), len(ctx.sources), ctx.text)
    if not text and ask:
        text = "I need a little more detail to answer that."
    if not text:
        return plain_reply(f"{note}\n\n{NO_ANSWER}" if note else NO_ANSWER, suggestions)
    reply: dict[str, Any] = {
        "text": text,
        "sources": [
            {k: v for k, v in ctx.sources[o - 1].items() if v} for o in order
        ],
        "links": _links(ctx, order, text),
    }
    cmd = None if ask else validate_command(out.get("command"), ctx.project)
    if cmd:
        reply["command"], reply["applied"] = cmd
    if ask:
        reply["ask"] = dump(ask)
    else:
        actions = build_actions(reply, ctx, order, body.gap_id)
        if actions:
            reply["actions"] = actions
    if suggestions:
        reply["suggestions"] = suggestions
    if note:
        reply["text"] = f"{note}\n\n{reply['text']}"
    return reply
