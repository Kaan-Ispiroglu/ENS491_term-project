"""Fake harvest.queries: queries built from the topic and dimension value labels."""

from __future__ import annotations

import re


def handle(system: str, prompt: str, schema: dict | None) -> dict:
    topic = re.search(r"^Topic: (.*)$", prompt, re.M).group(1)
    dims = [
        [v.strip() for v in line.split(":", 1)[1].split(";")]
        for line in prompt.split("Dimensions:\n", 1)[1].splitlines()
        if line.startswith("- ")
    ]
    queries = [f"{topic} {v}" for values in dims for v in values[:2]]
    if len(dims) >= 2:
        queries += [f"{topic} {a[0]} {b[0]}" for a in dims[:1] for b in dims[1:]]
    queries.append(topic)
    return {"queries": queries[:15]}
