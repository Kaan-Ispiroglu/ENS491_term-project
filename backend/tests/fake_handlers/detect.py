"""Offline answers for the detect stage's LLM tasks, derived from the prompt text."""

from __future__ import annotations

import re
from collections import Counter

_STOP = {"which", "their", "these", "those", "other", "while", "about", "there", "being", "limited", "study", "paper"}
_LINE = re.compile(r"^(\d+)\.\s+(.*)$", re.M)


def handle(system: str, prompt: str, schema: dict | None):
    task = system.strip().splitlines()[0].removeprefix("TASK:").strip()
    if task == "detect.plausibility":
        return {"implausible": [int(i) for i, text in _LINE.findall(prompt) if "impossible" in text.lower()]}
    items = [(int(i), text) for i, text in _LINE.findall(prompt)]
    words = {i: {w for w in re.findall(r"[a-z]{5,}", t.lower()) if w not in _STOP} for i, t in items}
    df = Counter(w for ws in words.values() for w in ws)
    groups, used = [], set()
    for word, n in sorted(df.items(), key=lambda kv: (-kv[1], kv[0])):
        if n < 3:
            break
        members = [i for i, ws in words.items() if word in ws and i not in used]
        if len(members) >= 3:
            used.update(members)
            groups.append({"label": f"Limitation: {word}", "members": members})
    return {"groups": groups}
