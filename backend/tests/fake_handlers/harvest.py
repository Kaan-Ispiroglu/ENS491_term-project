"""Fake harvest.queries (topic + dimension value labels) and harvest.descriptions (a sentence per query)."""

from __future__ import annotations

import re


def handle(system: str, prompt: str, schema: dict | None) -> dict:
    if "TASK: harvest.descriptions" in system:
        return handle_descriptions(prompt)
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


def handle_descriptions(prompt: str) -> dict:
    """One short sentence per numbered query; it keeps the query's words so the fake search still matches."""
    queries = [line.split(". ", 1)[1] for line in prompt.split("Queries:\n", 1)[1].splitlines() if ". " in line]
    return {"descriptions": [f"Studies of {q}" for q in queries]}
