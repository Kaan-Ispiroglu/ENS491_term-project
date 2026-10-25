"""Fake conversation.* tasks: deterministic proposals derived from the prompt text."""

from __future__ import annotations

import re
from collections import Counter

from backend.pipeline.base import tokens

_STOP = {"the", "and", "for", "of", "in", "on", "a", "an", "to", "with", "from", "by", "using", "based", "that", "are", "language", "large", "models", "model"}


def _topic(prompt: str) -> str:
    m = re.search(r"^Topic: (.*)$", prompt, re.M)
    return m.group(1).strip() if m else ""


def _common_words(prompt: str, k: int) -> list[str]:
    titles = [line[2:] for line in prompt.splitlines() if line.startswith("- ")]
    skip = _STOP | tokens(_topic(prompt))
    counts = Counter(w for t in titles for w in set(re.findall(r"[a-z]{5,}", t.lower())) if w not in skip)
    return [w for w, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]


def _subfields(prompt: str) -> dict:
    topic = _topic(prompt)
    words = _common_words(prompt, 3)
    return {
        "narrower": [{"label": f"{topic} {w}", "description": f"Work on {topic.lower()} that involves {w}.", "terms": w} for w in words[:3]],
        "broader": {"label": " ".join(topic.split()[-3:]), "description": "The wider area this topic sits in."},
    }


def _custom_dim(prompt: str) -> dict:
    return {"values": [w.capitalize() for w in _common_words(prompt, 4)] or ["Yes", "No"]}


def _exclusions(prompt: str) -> dict:
    papers = []
    for m in re.finditer(r"^\[(\d+)\] (.*?)(?=^\[\d+\] |\Z)", prompt.split("Papers:\n\n", 1)[1], re.M | re.S):
        text = m.group(2).lower()
        kinds = [k for word, k in (("benchmark", "Benchmark-only studies"), ("survey", "Survey-style papers")) if word in text]
        if kinds:
            papers.append({"n": int(m.group(1)), "kinds": kinds})
    return {"kinds": ["Benchmark-only studies", "Survey-style papers"], "papers": papers}


def handle(system: str, prompt: str, schema: dict | None) -> dict:
    task = system.splitlines()[0].removeprefix("TASK:").strip()
    return {"conversation.subfields": _subfields, "conversation.custom_dim": _custom_dim, "conversation.exclusions": _exclusions}[task](prompt)
