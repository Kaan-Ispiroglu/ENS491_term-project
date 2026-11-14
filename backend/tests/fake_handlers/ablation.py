"""Offline ablation.opinion: always calls the combination open."""

from __future__ import annotations


def handle(system: str, prompt: str, schema: dict | None) -> dict:
    return {"verdict": "open", "paper": 0, "why": "No listed paper studies both."}
