"""Fake scope.propose: dimensions derived from the topic words."""

from __future__ import annotations

import re


def handle(system: str, prompt: str, schema: dict | None) -> dict:
    m = re.search(r"^Topic: (.*)$", prompt, re.M)
    words = [w for w in re.findall(r"[A-Za-z]+", m.group(1) if m else "") if len(w) > 3] or ["field"]
    head = words[0].capitalize()
    tail = words[-1].capitalize()
    return {
        "dimensions": [
            {"name": f"{head} method", "values": ["Prompting", "Fine-tuning", "Retrieval", "Decoding", "Other"]},
            {"name": f"{tail} task", "values": ["Question answering", "Summarisation", "Dialogue", "Translation"]},
            {"name": "Evaluation setting", "values": ["Benchmark", "Human study", "Simulation"]},
        ]
    }
