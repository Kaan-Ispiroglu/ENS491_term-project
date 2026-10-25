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
from backend.llm.prompts import system
from backend.llm.router import LLMError, get_router
from backend.pipeline.assistant_context import Context, build_context
from backend.store.models import AssistantRequest, dump, Reply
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
- Never mention internal system names, scores or methods. Say "likely still open" for the likelihood percentages.
- Set command.type to "axes" with x and y (dimension ids from the context) when the user asks to view or compare dimensions, to "filter" with kind (all, empty-cell, bridge, contradiction or persistent) when the user asks to see a kind of gap, otherwise "none". Leave unused command fields empty.
- cites lists the source numbers you used.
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


def clean_text(text: str, n_sources: int) -> tuple[str, list[int]]:
    """Drop sentences citing unknown sources, and uncited sentences that state a number;
    renumber the rest by first use.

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


def plain_reply(text: str) -> dict[str, Any]:
    return dump(Reply(text=text, sources=[], links=[]))


@router.post("/api/assistant")
async def assistant(body: AssistantRequest, user: str = Depends(current_user)) -> dict[str, Any]:
    ctx = build_context(get_db(), user, body.question, body.project_id, body.gap_id)
    if ctx is None:
        raise HTTPException(404, "That map was not found.")
    try:
        out = await get_router().json(
            task="assistant.answer",
            system=system("assistant.answer", SYSTEM),
            prompt=_prompt(ctx, body),
            schema=SCHEMA,
            temperature=0.2,
            attempts=2,
        )
    except LLMError as e:
        log.warning("assistant unavailable: %s", e)
        return plain_reply(UNAVAILABLE)

    text, order = clean_text(str(out.get("text", "")), len(ctx.sources))
    if not text:
        return plain_reply(NO_ANSWER)
    reply: dict[str, Any] = {
        "text": text,
        "sources": [
            {k: v for k, v in ctx.sources[o - 1].items() if v} for o in order
        ],
        "links": _links(ctx, order, text),
    }
    cmd = validate_command(out.get("command"), ctx.project)
    if cmd:
        reply["command"], reply["applied"] = cmd
    return reply
