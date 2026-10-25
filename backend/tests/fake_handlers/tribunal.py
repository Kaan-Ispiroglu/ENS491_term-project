"""Offline answers for the prior-work check tasks (tribunal.queries, tribunal.explain)."""

from __future__ import annotations

import re


def _field(prompt: str, name: str) -> str:
    m = re.search(rf"^{name}: (.*)$", prompt, re.M)
    return m.group(1).strip() if m else ""


def handle(system: str, prompt: str, schema: dict | None) -> dict:
    task = system.strip().splitlines()[0].removeprefix("TASK:").strip()
    if task == "tribunal.queries":
        a, b, topic = _field(prompt, "VALUE_1"), _field(prompt, "VALUE_2"), _field(prompt, "TOPIC")
        return {"queries": [f"{a} {b}", f"{b} {a} {topic}", f"{a} applied to {b}", f"{b} with {a} approach"]}
    if task == "tribunal.explain":
        relation, gap = _field(prompt, "RELATION"), _field(prompt, "GAP")
        authors = _field(prompt, "AUTHORS")
        quote = re.search(r"Quote: “(.*)”", prompt)
        q = f" It says: “{quote.group(1)}”" if quote else ""
        if "both ideas" in relation:
            return {"text": f"{authors} study this combination ({gap}).{q}"}
        return {"text": f"{authors} come closest to {gap}: they study one of the two but not the other.{q}"}
    raise ValueError(f"unknown task {task}")
