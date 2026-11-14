"""Offline answers for the second look (recheck.value), derived from the prompt text.

"does" when one sentence holds every word of the value's label, "mentions" when a sentence
holds at least half of them, otherwise "no". The quote is that sentence.
"""

from __future__ import annotations

import math
import re

from backend.pipeline.base import tokens

_SENT = re.compile(r"(?<=[.!?])\s+")
_STOP = {"of", "the", "a", "an", "and", "or", "for", "in", "on", "to", "with", "by", "based"}


def handle(system: str, prompt: str, schema: dict | None) -> dict:
    head, *blocks = prompt.split("### PAPER ")
    label = re.search(r"^VALUE: (.*)$", head, re.M).group(1)
    want = tokens(label) - _STOP
    out = []
    for block in blocks:
        n, rest = block.split("\n", 1)
        title, _, abstract = rest.partition("\nABSTRACT: ")
        sentences = [title.removeprefix("TITLE: ")] + [s for s in _SENT.split(abstract.strip()) if s]
        full = next((s for s in sentences if want and want <= tokens(s)), None)
        half = next((s for s in sentences if want and len(want & tokens(s)) >= math.ceil(len(want) / 2)), None)
        if full:
            out.append({"n": int(n), "answer": "does", "quote": full})
        elif half:
            out.append({"n": int(n), "answer": "mentions", "quote": half})
        else:
            out.append({"n": int(n), "answer": "no", "quote": ""})
    return {"papers": out}
