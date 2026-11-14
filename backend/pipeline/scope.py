"""Scope: propose 3-5 dimensions with 3-7 values each for a topic (one LLM call)."""

from __future__ import annotations

import re
from typing import Any

from backend.llm.prompts import system
from backend.llm.router import LLMRouter
from backend.pipeline.base import VALUE_KINDS

MAX_DIMS = 5
MIN_VALUES, MAX_VALUES = 3, 7

SCHEMA = {
    "type": "object",
    "properties": {
        "dimensions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "values": {
                        "type": "array",
                        # a bare string is still accepted (older answers)
                        "items": {
                            "anyOf": [
                                {"type": "string"},
                                {
                                    "type": "object",
                                    "properties": {
                                        "label": {"type": "string"},
                                        "kind": {"type": "string", "enum": ["choice", "catchall", "absence"]},
                                    },
                                    "required": ["label"],
                                },
                            ]
                        },
                    },
                },
                "required": ["name", "values"],
            },
        }
    },
    "required": ["dimensions"],
}

_SYSTEM = """
You help a researcher map a research field. Propose 3 to 5 dimensions along which papers on the topic
can be placed, each with 3 to 7 values.

Rules:
- A typical paper's abstract must state its value on each dimension (for example the method family,
  the task or application, the data or modality, the evaluation setting), adapted to the field.
- Values within a dimension are mutually exclusive and together cover most of the field.
- Dimensions are independent of each other, so that combinations of values are meaningful.
- Values split the field roughly evenly: avoid a value that nearly every paper would take
  (if one value would cover most papers, split it or choose a different dimension).
- Prefer dimensions whose values researchers actually combine in different ways; skip dimensions
  that are the same for almost every paper on this topic.
- Names are short noun phrases; value labels are short (one to four words), in plain English.
- Mark a value `catchall` if it groups several or other cases, `absence` if it describes something
  missing; everything else is `choice`. Prefer values that are choices.
"""


def slug(text: str) -> str:
    """Same rule as web/src/data/generate.ts: lowercase, non-alphanumerics to '-', at most 24 characters."""
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:24].strip("-") or "value"


def _unique(base: str, used: set[str]) -> str:
    candidate, n = base, 2
    while candidate in used:
        suffix = f"-{n}"
        candidate = base[: 24 - len(suffix)].rstrip("-") + suffix
        n += 1
    used.add(candidate)
    return candidate


def normalise(raw: list[dict[str, Any]]) -> list[dict[str, Any]]:
    dims: list[dict[str, Any]] = []
    dim_ids: set[str] = set()
    for d in raw:
        name = re.sub(r"\s+", " ", str(d.get("name") or "")).strip()
        entries: list[tuple[str, str | None]] = []
        for v in d.get("values") or []:
            # a bare string (cached answers, manual scoping) or {"label", "kind"}
            raw_label, kind = (v.get("label"), v.get("kind")) if isinstance(v, dict) else (v, None)
            label = re.sub(r"\s+", " ", str(raw_label or "")).strip()
            if label and label.lower() not in {x.lower() for x, _ in entries}:
                entries.append((label, kind if kind in VALUE_KINDS else None))
        entries = entries[:MAX_VALUES]
        if not name or len(entries) < 2:
            continue
        value_ids: set[str] = set()
        values = [
            {"id": _unique(slug(label), value_ids), "label": label, **({"kind": kind} if kind else {})}
            for label, kind in entries
        ]
        dims.append({"id": _unique(slug(name), dim_ids), "name": name, "values": values})
    return dims[:MAX_DIMS]


async def propose_dimensions(llm: LLMRouter, topic: str, goal: str, window: tuple[int, int]) -> list[dict]:
    prompt = f"Topic: {topic.strip()}\nGoal: {goal.strip() or 'understand the field'}\nYears: {window[0]}-{window[1]}"
    out = await llm.json(task="scope.propose", system=system("scope.propose", _SYSTEM), prompt=prompt, schema=SCHEMA)
    dims = normalise(out.get("dimensions") or [])
    if len(dims) < 2:
        raise ValueError("Could not propose enough dimensions for this topic. Try describing the topic more specifically.")
    return dims
