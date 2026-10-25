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
        verdict, gap = _field(prompt, "VERDICT"), _field(prompt, "GAP")
        authors = _field(prompt, "AUTHORS")
        quote = re.search(r"Quote: “(.*)”", prompt)
        q = f" It says: “{quote.group(1)}”" if quote else ""
        if verdict == "closes":
            return {"text": f"{authors} study this combination ({gap}).{q}"}
        return {"text": f"{authors} cover only part of {gap}.{q}"}
    raise ValueError(f"unknown task {task}")
