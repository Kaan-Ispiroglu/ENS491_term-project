"""Offline baseline.* tasks: legacy gaps as text, and cells built from the dimension ids listed in the prompt."""

from __future__ import annotations

import re


def handle(system: str, prompt: str, schema: dict | None) -> dict:
    task = system.strip().splitlines()[0].removeprefix("TASK:").strip()
    if task == "baseline.legacy_gaps":
        return {"gaps": ["Retrieval has not been applied to every task.", "Fine-tuning is rarely compared with prompting."]}
    dims: list[tuple[str, list[str]]] = []
    for line in prompt.splitlines():
        m = re.match(r"DIM (\S+) \|", line)
        if m:
            dims.append((m.group(1), []))
            continue
        m = re.match(r"\s+VALUE (\S+) \|", line)
        if m and dims:
            dims[-1][1].append(m.group(1))
    cells = []
    if len(dims) >= 2:
        (da, va), (db, vb) = dims[0], dims[1]
        cells = [{"dimA": da, "valA": a, "dimB": db, "valB": b} for a in va[:2] for b in vb[:2]]
    return {"cells": cells}
