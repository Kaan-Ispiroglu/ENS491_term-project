"""Split: replace one value of a dimension with finer values and re-read only the papers that had it.

The request (`api/refine.py`) stores `pendingSplit` on the project; this stage
applies it. It is safe to run twice: once the dimension holds the new values,
only papers still carrying the old value are re-read.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from backend.pipeline.base import StageContext, value_kind
from backend.pipeline.extract import extract_papers


def slug(label: str) -> str:
    text = unicodedata.normalize("NFKD", label).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "-", text).strip("-") or "value"


def new_values(dim: dict[str, Any], old_id: str, labels: list[str]) -> list[dict[str, str]]:
    """Value dicts for `labels` with ids unique within the dimension (the old value does not count)."""
    taken = {v["id"] for v in dim["values"] if v["id"] != old_id}
    out = []
    for label in labels:
        base = slug(label)
        vid, n = base, 2
        while vid in taken:
            vid, n = f"{base}-{n}", n + 1
        taken.add(vid)
        kind = value_kind({"label": label})  # new values are choices unless the label rule says otherwise
        out.append({"id": vid, "label": label, **({"kind": kind} if kind != "choice" else {})})
    return out


def replace_value(dim: dict[str, Any], old_id: str, values: list[dict[str, str]]) -> dict[str, Any]:
    """The dimension with the new values at the old value's position."""
    out: list[dict[str, str]] = []
    for v in dim["values"]:
        out.extend(values if v["id"] == old_id else [v])
    return {**dim, "values": out}


async def run(ctx: StageContext) -> None:
    ps = ctx.project.get("pendingSplit")
    if not ps:
        return
    dim_id, old_id, values = ps["dimId"], ps["valueId"], ps["into"]
    dim = next((d for d in ctx.dims if d["id"] == dim_id), None)
    if dim is None:
        raise ValueError(f"split: unknown dimension {dim_id}")
    old_label = ps.get("label") or old_id
    new_ids = {v["id"] for v in values}
    if not new_ids <= {v["id"] for v in dim["values"]}:
        dim = replace_value(dim, old_id, values)
        ctx.update_project(
            dims=[dim if d["id"] == dim_id else d for d in ctx.dims],
            implausible=[c for c in ctx.project.get("implausible") or [] if c.get(dim_id) != old_id],
        )

    affected = ctx.papers({f"facets.{dim_id}": old_id})
    only = {**dim, "values": values}
    results = await extract_papers(ctx.llm, [only], affected, ctx.project["topic"]) if affected else []
    for p, r in zip(affected, results):
        if r.get("readFailed"):
            continue  # the paper could not be read; it keeps its value instead of dropping off the map
        if r["facets"].get(dim_id) in new_ids:
            update: dict[str, Any] = {"$set": {
                f"facets.{dim_id}": r["facets"][dim_id],
                f"facetEvidence.{dim_id}": r["facetEvidence"][dim_id],
            }}
        else:
            update = {"$unset": {f"facets.{dim_id}": "", f"facetEvidence.{dim_id}": ""}}
        ctx.db.papers.update_one({"_id": p["_id"]}, update)

    ctx.db.projects.update_one({"_id": ctx.project_id}, {"$unset": {"pendingSplit": ""}})
    ctx.project.pop("pendingSplit", None)
    await ctx.snapshot()
    await ctx.log(f"Split “{old_label}” into {len(values)} finer values and re-read {len(affected)} papers")
