"""Fake screen.batch: relevant when the abstract shares at least two topic tokens."""

from __future__ import annotations

import re

from backend.pipeline.base import tokens

_STOP = {"the", "and", "for", "of", "in", "on", "a", "an", "to", "with", "models", "model"}


def handle(system: str, prompt: str, schema: dict | None) -> dict:
    topic = tokens(re.search(r"^Topic: (.*)$", prompt, re.M).group(1)) - _STOP
    body = prompt.split("Papers:\n\n", 1)[1]
    results = []
    for m in re.finditer(r"^\[(\d+)\] (.*?)(?=^\[\d+\] |\Z)", body, re.M | re.S):
        shared = topic & tokens(m.group(2))
        results.append(
            {"id": int(m.group(1)), "relevant": len(shared) >= 2, "why": "shares " + ", ".join(sorted(shared)) if shared else "off topic"}
        )
    return {"results": results}
