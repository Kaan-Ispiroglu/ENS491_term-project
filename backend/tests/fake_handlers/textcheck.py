"""Offline answers for the text-gap prior-work check (textcheck.queries, .judge, .confirm).

A paper "addresses" the gap when its abstract has a sentence with "overcome" or "resolve", and
"partly" when a sentence says "partially". The confirmation says "yes" unless that sentence also
has "only in simulation", so tests can make a would-be closer fail the second question.
"""

from __future__ import annotations

import re

_SENT = re.compile(r"[^.]*\.")


def _field(prompt: str, name: str) -> str:
    m = re.search(rf"^{name}: (.*)$", prompt, re.M)
    return m.group(1).strip() if m else ""


def _papers(prompt: str) -> list[tuple[int, str]]:
    out = []
    for block in prompt.split("### PAPER ")[1:]:
        n, rest = block.split("\n", 1)
        out.append((int(n), rest.partition("ABSTRACT: ")[2].strip()))
    return out


def _sentence(abstract: str, *words: str) -> str:
    for s in _SENT.findall(abstract):
        if any(w in s.lower() for w in words):
            return s.strip()
    return ""


def handle(system: str, prompt: str, schema: dict | None) -> dict:
    task = system.strip().splitlines()[0].removeprefix("TASK:").strip()
    if task == "textcheck.queries":
        gap, topic = _field(prompt, "GAP"), _field(prompt, "TOPIC")
        return {"queries": [gap, f"{gap} {topic}", f"overcome {gap}"]}
    if task == "textcheck.judge":
        out = []
        for n, abstract in _papers(prompt):
            full = _sentence(abstract, "overcome", "resolve")
            part = _sentence(abstract, "partially")
            if full:
                out.append({"n": n, "answer": "addresses", "quote": full})
            elif part:
                out.append({"n": n, "answer": "partly", "quote": part})
            else:
                out.append({"n": n, "answer": "no", "quote": ""})
        return {"papers": out}
    if task == "textcheck.confirm":
        (_, abstract), = _papers(prompt)
        s = _sentence(abstract, "overcome", "resolve")
        if s and "only in simulation" not in s.lower():
            return {"answer": "yes", "quote": s}
        return {"answer": "no", "quote": ""}
    raise ValueError(f"unknown task {task}")
