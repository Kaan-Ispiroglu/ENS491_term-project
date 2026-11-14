"""Map refinement and downloads: split a value into finer ones, export a gap."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import Response

from backend.api.auth import User
from backend.api.gaps import owned_gap
from backend.jobs import runner
from backend.llm.prompts import system
from backend.llm.router import LLMError, get_router
from backend.pipeline.export import filename, gap_bibtex, gap_markdown
from backend.pipeline.extract import extract_papers
from backend.pipeline.split import new_values
from backend.store.models import Question, SplitBody, SplitSuggestBody, dump
from backend.store.mongo import get_db

log = logging.getLogger(__name__)
router = APIRouter()

NOT_FOUND = "This map does not exist."
UNAVAILABLE = "We could not suggest a split right now. Please try again in a few minutes."
LLM_PAPERS = 40
EVIDENCE_PAPERS = 30
SNIPPET = 400

SCHEMA = {
    "type": "object",
    "properties": {
        "values": {
            "type": "array",
            "items": {"type": "object", "properties": {
                    "label": {"type": "string"},
                    "kind": {"type": "string", "enum": ["choice", "catchall", "absence"]},
                    "why": {"type": "string"},
                },
                "required": ["label"],
            },
        }
    },
    "required": ["values"],
}

SYSTEM = """
You refine a literature map. One value of a dimension groups many papers; propose two to four finer values that split those papers into meaningful sub-groups.
- Each label is a short noun phrase (at most four words) that the papers' titles or abstracts themselves would use.
- The finer values must be distinct and must not repeat the original value or each other.
- why is one short phrase saying what sets the group apart.
- Mark a value `catchall` if it groups several or other cases, `absence` if it describes something missing; everything else is `choice`. Prefer values that are choices.
"""


def _owned_project(project_id: str, user: str) -> dict[str, Any]:
    project = get_db().projects.find_one({"_id": project_id, "userId": user})
    if project is None:
        raise HTTPException(404, NOT_FOUND)
    return project


def _target(project: dict[str, Any], dim_id: str, value_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    if project.get("status") == "building":
        raise HTTPException(409, "The map is being built. It can be refined once the build finishes.")
    dim = next((d for d in project.get("dims") or [] if d["id"] == dim_id), None)
    value = next((v for v in (dim or {}).get("values", []) if v["id"] == value_id), None)
    if dim is None or value is None:
        raise HTTPException(404, "That dimension or value is not on this map.")
    return dim, value


def _clean_labels(raw: list[Any], old_label: str) -> list[str]:
    seen = {old_label.lower()}
    out: list[str] = []
    for item in raw:
        label = " ".join(str(item).split())[:60]
        if label and label.lower() not in seen:
            seen.add(label.lower())
            out.append(label)
    return out


@router.post("/api/projects/{project_id}/split/suggest")
async def split_suggest(project_id: str, body: SplitSuggestBody, user: str = User) -> dict[str, Any]:
    project = _owned_project(project_id, user)
    dim, value = _target(project, body.dim_id, body.value_id)
    papers = list(get_db().papers.find({"projectId": project_id, "relevant": True, f"facets.{dim['id']}": value["id"]}))
    papers.sort(key=lambda p: -int(p.get("citations") or 0))
    lines = [f"DIMENSION: {dim['name']}", f"VALUE: {value['label']}", "", "Papers:"]
    for p in papers[:LLM_PAPERS]:
        lines += [f"TITLE: {p.get('title') or ''}", f"ABSTRACT: {(p.get('abstract') or '')[:SNIPPET]}", ""]
    try:
        out = await get_router().json(
            task="split.suggest",
            system=system("split.suggest", SYSTEM),
            prompt="\n".join(lines),
            schema=SCHEMA,
            temperature=0.2,
        )
    except LLMError as e:
        log.warning("split suggestion failed: %s", e)
        raise HTTPException(503, UNAVAILABLE) from e
    proposed = (out or {}).get("values") or []
    labels = _clean_labels([v.get("label", "") if isinstance(v, dict) else v for v in proposed], value["label"])[:4]
    if len(labels) < 2:
        raise HTTPException(503, UNAVAILABLE)
    why = {l: " ".join(str(v.get("why") or "").split()) for v in proposed if isinstance(v, dict) for l in [" ".join(str(v.get("label", "")).split())[:60]]}
    values = new_values(dim, value["id"], labels)
    sample = papers[:EVIDENCE_PAPERS]
    try:
        read = await extract_papers(get_router(), [{**dim, "values": values}], sample, project["topic"]) if sample else []
    except LLMError as e:
        raise HTTPException(503, UNAVAILABLE) from e
    counts = {v["id"]: sum(1 for r in read if r["facets"].get(dim["id"]) == v["id"]) for v in values}
    question = Question.model_validate({
        "id": "split",
        "kind": "multi",
        "prompt": f"How should “{value['label']}” be split?",
        "why": f"{len(papers)} papers on the map are grouped under “{value['label']}”. Finer values make gaps inside that group visible.",
        "options": [
            {"id": v["id"], "label": v["label"], "detail": why.get(v["label"]) or None,
             "evidence": f"{counts[v['id']]} of {len(sample)} papers"}
            for v in values
        ],
        "allowOther": True,
        "preselected": [v["id"] for v in values if counts[v["id"]] >= 1],
    })
    return dump(question)


@router.post("/api/projects/{project_id}/split")
async def split(project_id: str, body: SplitBody, user: str = User) -> dict[str, str]:
    project = _owned_project(project_id, user)
    dim, value = _target(project, body.dim_id, body.value_id)
    labels = _clean_labels(body.into, value["label"])
    if len(labels) < 2:
        raise HTTPException(422, "Give at least two different names for the finer values.")
    pending = {"dimId": dim["id"], "valueId": value["id"], "label": value["label"], "into": new_values(dim, value["id"], labels)}
    get_db().projects.update_one({"_id": project_id}, {"$set": {"pendingSplit": pending}})
    build_id = runner.start_build(project_id, stages=["split", "detect", "tribunal", "confidence", "report"])
    return {"buildId": build_id}


@router.get("/api/gaps/{gap_id}/export")
def export_gap(gap_id: str, format: str = Query("md", pattern="^(md|bib)$"), user: str = User) -> Response:
    db = get_db()
    gap, project = owned_gap(db, gap_id, user)
    if format == "bib":
        content, media = gap_bibtex(db, gap), "application/x-bibtex"
    else:
        content, media = gap_markdown(db, gap, project), "text/markdown"
    return Response(
        content,
        media_type=f"{media}; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename(gap, format)}"'},
    )
