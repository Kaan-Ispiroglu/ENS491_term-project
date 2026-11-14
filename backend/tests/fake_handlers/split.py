"""Offline split.suggest: the most frequent distinctive words of the given titles as finer values."""

from __future__ import annotations

import re
from collections import Counter

STOP = {"language", "models", "model", "large", "using", "towards", "based", "learning", "analysis", "approach", "study"}


def handle(system: str, prompt: str, schema: dict | None) -> dict:
    label = re.search(r"^VALUE: (.+)$", prompt, re.M)
    skip = {w.lower() for w in re.findall(r"[A-Za-z]+", label.group(1) if label else "")}
    words = Counter()
    for title in re.findall(r"^TITLE: (.+)$", prompt, re.M):
        words.update({w.lower() for w in re.findall(r"[A-Za-z]{6,}", title)} - STOP - skip)
    ranked = sorted(words, key=lambda w: (-words[w], w))[:3]
    return {"values": [{"label": w.capitalize(), "kind": "choice", "why": f"Papers about {w}"} for w in ranked]}
