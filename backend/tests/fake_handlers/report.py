"""Offline answer for report.write: cites the first evidence items it is given."""

from __future__ import annotations

import re


def handle(system: str, prompt: str, schema: dict | None) -> dict:
    gap = re.search(r"^GAP: (.*)$", prompt, re.M)
    title = gap.group(1) if gap else "this gap"
    nums = [int(n) for n in re.findall(r"^\[(\d+)\] ", prompt, re.M)]
    warrant = [
        {"text": f"Neighbouring work shows that each side of {title} is active [{n}].", "cites": [n]} for n in nums[:2]
    ]
    return {
        "claim": f"No study yet combines the two sides of {title}.",
        "question": f"What happens when {title} is studied together?",
        "feasibility": 0.7,
        "study": {
            "data": "Public benchmarks used by the neighbouring studies.",
            "method": "Adapt the closest published method to the missing combination.",
            "baseline": "The neighbouring approach without the adaptation.",
            "metric": "The measure reported in the neighbouring studies.",
        },
        "warrant": warrant,
    }
