"""Offline assistant: cites the first two sources of the context it is given."""

from __future__ import annotations

import re


def handle(system: str, prompt: str, schema: dict | None) -> dict:
    ctx = prompt.split("QUESTION:")[0]
    question = prompt.split("QUESTION:")[-1].strip().lower()
    nums = [int(n) for n in re.findall(r"^\[(\d+)\]", ctx, re.M)]
    cites = nums[:2]
    text = "This answer comes from the map. " + " ".join(f"The map lists this source [{n}]." for n in cites) if cites else "The map does not contain an answer to that."
    command = {"type": "none", "x": "", "y": "", "kind": ""}
    if "show" in question:
        dims = re.findall(r"^- (\w+): (.+?);", ctx, re.M)
        hit = [d for d, name in dims if name.lower() in question or d.lower() in question]
        if hit:
            command = {"type": "axes", "x": hit[0] if len(hit) > 1 else "", "y": hit[-1], "kind": ""}
    return {"text": text, "cites": cites, "command": command}
