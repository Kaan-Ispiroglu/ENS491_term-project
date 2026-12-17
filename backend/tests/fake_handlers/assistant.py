"""Offline assistant: cites the first two sources of the context it is given."""

from __future__ import annotations

import re


def handle(system: str, prompt: str, schema: dict | None) -> dict:
    ctx = prompt.split("QUESTION:")[0]
    question = prompt.split("QUESTION:")[-1].strip().lower()
    nums = [int(n) for n in re.findall(r"^\[(\d+)\]", ctx, re.M)]
    cites = nums[:2]
    text = "This answer comes from the map. " + " ".join(f"The map lists this source [{n}]." for n in cites) if cites else "The map does not contain an answer to that."
    passages = re.findall(r"^\[(\d+)\] \w[\w ]*, passage \d+: \"(.*)\"$", ctx, re.M)
    if passages and "PAPER OPEN FOR READING" in ctx:
        # Reading a paper: quote its first passage verbatim and cite every passage shown.
        n0, first = passages[0]
        cites = [int(n) for n, _ in passages]
        text = f"The paper says: “{first}” [{n0}]. " + " ".join(f"See also [{n}]." for n, _ in passages[1:])
    command = {"type": "none", "x": "", "y": "", "kind": ""}
    clarify = {"kind": "none", "dim": ""}
    dims = re.findall(r"^- (\w+): (.+?);", ctx, re.M)
    hit = [d for d, name in dims if name.lower() in question or d.lower() in question]
    if "show" in question:
        if hit:
            command = {"type": "axes", "x": hit[0] if len(hit) > 1 else "", "y": hit[-1], "kind": ""}
    elif "compare" in question and not hit and dims:
        text, cites, clarify = "Which dimension should I compare?", [], {"kind": "dimension", "dim": ""}
    return {
        "text": text,
        "cites": cites,
        "command": command,
        "clarify": clarify,
        "suggestions": ["What is studied most?", "Which gaps are open?"],
    }
