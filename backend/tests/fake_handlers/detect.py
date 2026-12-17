"""Offline answers for the detect stage's LLM tasks, derived from the prompt text."""

from __future__ import annotations

import re
from collections import Counter

_STOP = {"which", "their", "these", "those", "other", "while", "about", "there", "being", "limited", "study", "paper"}
_LINE = re.compile(r"^(\d+)\.\s+(.*)$", re.M)


_FINDING = re.compile(r"^(\d+)\.\s+(\w[\w-]*) (does not improve|improves) ", re.M)


def _conflict_groups(prompt: str) -> list[dict]:
    """Findings "<X> improves ..." and "<X> does not improve ..." about the same X form one group."""
    by_subject: dict[str, dict[str, list[int]]] = {}
    for n, subject, verb in _FINDING.findall(prompt):
        side = "contradicts" if verb.startswith("does not") else "supports"
        by_subject.setdefault(subject.lower(), {"supports": [], "contradicts": []})[side].append(int(n))
    return [
        {"proposition": f"{s.capitalize()} improves hallucination detection", **sides}
        for s, sides in sorted(by_subject.items())
        if sides["supports"] and sides["contradicts"]
    ]


def handle(system: str, prompt: str, schema: dict | None):
    task = system.strip().splitlines()[0].removeprefix("TASK:").strip()
    if task == "detect.plausibility":
        return {"implausible": [int(i) for i, text in _LINE.findall(prompt) if "impossible" in text.lower()]}
    if task == "detect.contradictions":
        return {"groups": _conflict_groups(prompt)}
    if task == "detect.conflict":
        a = re.search(r"^FINDING_A: (.*)$", prompt, re.M).group(1).lower()
        b = re.search(r"^FINDING_B: (.*)$", prompt, re.M).group(1).lower()
        if "in dialogue" in a or "in dialogue" in b:  # different settings, stated: both can be true
            return {"answer": "compatible"}
        return {"answer": "conflict" if (" not " in a) != (" not " in b) else "compatible"}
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
