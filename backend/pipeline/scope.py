"""Scope: propose 3-5 dimensions with 3-7 values each for a topic (one LLM call)."""

from __future__ import annotations

import re
from typing import Any

from backend.llm.prompts import system
from backend.llm.router import LLMRouter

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
                    "values": {"type": "array", "items": {"type": "string"}},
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
        labels: list[str] = []
        for v in d.get("values") or []:
            label = re.sub(r"\s+", " ", str(v)).strip()
            if label and label.lower() not in {x.lower() for x in labels}:
                labels.append(label)
        labels = labels[:MAX_VALUES]
        if not name or len(labels) < 2:
            continue
        value_ids: set[str] = set()
        values = [{"id": _unique(slug(label), value_ids), "label": label} for label in labels]
        dims.append({"id": _unique(slug(name), dim_ids), "name": name, "values": values})
    return dims[:MAX_DIMS]


async def propose_dimensions(llm: LLMRouter, topic: str, goal: str, window: tuple[int, int]) -> list[dict]:
    prompt = f"Topic: {topic.strip()}\nGoal: {goal.strip() or 'understand the field'}\nYears: {window[0]}-{window[1]}"
    out = await llm.json(task="scope.propose", system=system("scope.propose", _SYSTEM), prompt=prompt, schema=SCHEMA)
    dims = normalise(out.get("dimensions") or [])
    if len(dims) < 2:
        raise ValueError("Could not propose enough dimensions for this topic. Try describing the topic more specifically.")
    return dims
