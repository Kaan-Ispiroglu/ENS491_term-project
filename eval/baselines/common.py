"""Shared pieces for the baselines: cells, prompts that constrain answers to the episode's dimensions."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Any

Cell = dict[str, str]

CELLS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "cells": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "dimA": {"type": "string"},
                    "valA": {"type": "string"},
                    "dimB": {"type": "string"},
                    "valB": {"type": "string"},
                },
                "required": ["dimA", "valA", "dimB", "valB"],
            },
        }
    },
    "required": ["cells"],
}


@dataclass
class BaselineEnv:
    """What a baseline may use. `until` freezes every search at the cutoff; `map_papers` is the frozen map."""

    topic: str
    goal: str
    dims: list[dict[str, Any]]
    window: tuple[int, int]
    until: str
    llm: Any
    openalex: Any
    map_papers: list[dict[str, Any]]


def cell_key(cell: Cell, dims: list[dict[str, Any]]) -> str:
    """Canonical id of a cell: 'dim=val|dim=val' with dimensions in the episode's order."""
    order = {d["id"]: i for i, d in enumerate(dims)}
    return "|".join(f"{d}={v}" for d, v in sorted(cell.items(), key=lambda kv: order.get(kv[0], 99)))


def valid_cell(dims: list[dict[str, Any]], dim_a: str, val_a: str, dim_b: str, val_b: str) -> Cell | None:
    """The cell as a dict if both ids exist in `dims` and the dimensions differ, else None."""
    values = {d["id"]: {v["id"] for v in d["values"]} for d in dims}
    if dim_a == dim_b or val_a not in values.get(dim_a, ()) or val_b not in values.get(dim_b, ()):
        return None
    order = {d["id"]: i for i, d in enumerate(dims)}
    (d1, v1), (d2, v2) = sorted([(dim_a, val_a), (dim_b, val_b)], key=lambda t: order[t[0]])
    return {d1: v1, d2: v2}


def parse_cells(dims: list[dict[str, Any]], answer: Any, limit: int) -> list[Cell]:
    """Valid, de-duplicated cells from a model answer, in the order given."""
    out: list[Cell] = []
    seen: set[str] = set()
    for item in (answer or {}).get("cells") or []:
        cell = valid_cell(dims, *(str(item.get(k, "")) for k in ("dimA", "valA", "dimB", "valB")))
        if cell is None:
            continue
        key = cell_key(cell, dims)
        if key not in seen:
            seen.add(key)
            out.append(cell)
    return out[:limit]


def dims_text(dims: list[dict[str, Any]]) -> str:
    lines = []
    for d in dims:
        lines.append(f"DIM {d['id']} | {d['name']}")
        lines += [f"  VALUE {v['id']} | {v['label']}" for v in d["values"]]
    return "\n".join(lines)


def all_cells(dims: list[dict[str, Any]]) -> list[Cell]:
    """Every combination of one value from each of two different dimensions."""
    out = []
    for a, b in combinations(dims, 2):
        out += [{a["id"]: va["id"], b["id"]: vb["id"]} for va in a["values"] for vb in b["values"]]
    return out


def covered_keys(dims: list[dict[str, Any]], papers: list[dict[str, Any]]) -> set[str]:
    """Cells that at least one paper of the frozen map already combines."""
    out: set[str] = set()
    for p in papers:
        placed = {d: v for d, v in (p.get("facets") or {}).items() if v not in (None, "", "none")}
        for (d1, v1), (d2, v2) in combinations(sorted(placed.items()), 2):
            out.add(cell_key({d1: v1, d2: v2}, dims))
    return out
