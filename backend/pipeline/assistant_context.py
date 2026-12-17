"""Numbered context for the research assistant.

Everything the model may use is listed here with a source number. The reply is
checked against this list afterwards, so a claim can only cite what was shown.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from pymongo.database import Database

from backend.pipeline.confidence import band_basis, band_label
from backend.pipeline.paper_reader import select_passages
from backend.pipeline.base import cite_label, dim_name, dim_value_label, tokens

MAX_PAPERS = 12
MAX_GAPS = 8
GAP_KIND_WORDS = {
    "empty-cell": "unstudied combination",
    "bridge": "missing link",
    "contradiction": "conflicting findings",
    "persistent": "recurring limitation",
}
_NOISE = {"the", "and", "for", "with", "what", "which", "that", "this", "how", "are", "does", "about", "show", "map", "papers", "paper"}


@dataclass
class Context:
    text: str
    sources: list[dict[str, str | None]] = field(default_factory=list)  # index n-1 -> {label, to}
    source_gap: dict[int, str] = field(default_factory=dict)  # source number -> gap id
    project: dict[str, Any] | None = None
    gaps: list[dict[str, Any]] = field(default_factory=list)
    paper: dict[str, Any] | None = None  # the paper open for reading, if any


class _Builder:
    def __init__(self) -> None:
        self.sources: list[dict[str, str | None]] = []
        self.lines: list[str] = []
        self.source_gap: dict[int, str] = {}

    def add(self, label: str, to: str | None = None, gap_id: str | None = None) -> int:
        for i, s in enumerate(self.sources):
            if s["label"] == label:
                return i + 1
        self.sources.append({"label": label, "to": to})
        n = len(self.sources)
        if gap_id:
            self.source_gap[n] = gap_id
        return n

    def line(self, text: str = "") -> None:
        self.lines.append(text)


def build_context(
    db: Database, user: str, question: str, project_id: str | None = None, gap_id: str | None = None,
    paper: dict[str, Any] | None = None,
) -> Context | None:
    """Context for one question, or None when the project is not the user's.

    `paper` (a stored paper of this project) is shown first, as numbered passages the answer can cite.
    """
    b = _Builder()
    if not project_id:
        return _home_context(db, user, b)
    project = db.projects.find_one({"_id": project_id, "userId": user})
    if project is None:
        return None
    dims = project.get("dims") or []
    gaps = sorted(db.gaps.find({"projectId": project_id, "dismissed": None, "setAside": {"$exists": False}}), key=lambda g: -(g.get("rank") or 0))
    papers = [p for p in db.papers.find({"projectId": project_id, "relevant": True}) if len(p.get("facets") or {}) >= 2]

    b.line(f"PROJECT: {project['topic']} (goal: {project.get('goal')}, years {project['window'][0]}-{project['window'][1]}, "
           f"{len(papers)} papers on the map, {len(gaps)} gaps)")
    b.line("DIMENSIONS (id: name; values id=label):")
    for d in dims:
        b.line(f"- {d['id']}: {d['name']}; " + ", ".join(f"{v['id']}={v['label']}" for v in d["values"]))

    _map_counts(b, project, dims, papers)
    top = [g for g in gaps if g.get("verdict") in ("open", "partial")][:MAX_GAPS]
    focus = next((g for g in gaps if g["_id"] == gap_id), None) if gap_id else None
    if focus and focus not in top:
        top.append(focus)
    if top:
        b.line("\nGAPS (still open or partly open, best first):")
        for g in top:
            n = b.add(f"Gap: {g['title']}", f"/p/{project_id}/gaps/{g['_id']}", g["_id"])
            b.line(f"[{n}] id={g['_id']} | {g['title']} | kind: {GAP_KIND_WORDS.get(g['kind'], g['kind'])} | "
                   f"verdict: {g['verdict']} | how open it still looks: {band_label(g)} | {g.get('claim', '')}")
    if focus:
        _gap_detail(b, focus, project_id)
    if paper:
        _paper_open(b, paper, question)

    b.line("\nPAPERS MOST RELEVANT TO THE QUESTION (with exact quotes from the paper):")
    for p in _relevant(papers, question, dims, focus):
        n = b.add(cite_label(p))
        facets = "; ".join(f"{dim_name(dims, d)}: {dim_value_label(dims, d, v)}" for d, v in (p.get("facets") or {}).items())
        b.line(f"[{n}] {p.get('title')} | {p.get('year')} | cited {p.get('citations', 0)}x | {facets}")
        for d, ev in list((p.get("facetEvidence") or {}).items())[:2]:
            if ev and ev.get("text"):
                b.line(f"    quote ({dim_name(dims, d)}): \"{ev['text']}\"")
        for lim in (p.get("limitations") or [])[:1]:
            b.line(f"    limitation: \"{lim['text']}\"")
    return Context("\n".join(b.lines), b.sources, b.source_gap, project, gaps, paper)


def _home_context(db: Database, user: str, b: _Builder) -> Context:
    b.line("THE USER'S MAPS:")
    for p in db.projects.find({"userId": user}):
        gaps = list(db.gaps.find({"projectId": p["_id"], "setAside": {"$exists": False}}, {"verdict": 1}))
        n = b.add(f"Your map: {p['topic']}", f"/p/{p['_id']}")
        b.line(f"[{n}] id={p['_id']} | {p['topic']} | status: {p['status']} | {len(gaps)} gaps, "
               f"{sum(1 for g in gaps if g.get('verdict') == 'open')} open")
    if not b.sources:
        b.line("(no maps yet)")
    return Context("\n".join(b.lines), b.sources, b.source_gap)


def _map_counts(b: _Builder, project: dict[str, Any], dims: list[dict[str, Any]], papers: list[dict[str, Any]]) -> None:
    if len(dims) < 2:
        return
    x, y = dims[0], dims[1]
    cells: dict[tuple[str, str], int] = {}
    totals: dict[str, dict[str, int]] = {x["id"]: {}, y["id"]: {}}
    for p in papers:
        f = p.get("facets") or {}
        if f.get(x["id"]) and f.get(y["id"]):
            cells[(f[x["id"]], f[y["id"]])] = cells.get((f[x["id"]], f[y["id"]]), 0) + 1
        for d in (x, y):
            if f.get(d["id"]):
                totals[d["id"]][f[d["id"]]] = totals[d["id"]].get(f[d["id"]], 0) + 1
    n = b.add(f"Map counts: {x['name']} × {y['name']}", f"/p/{project['_id']}")
    b.line(f"\n[{n}] MAP COUNTS, rows {y['name']} by columns {x['name']} (papers per cell, 0 = unstudied):")
    for yv in y["values"]:
        row = ", ".join(f"{xv['label']}={cells.get((xv['id'], yv['id']), 0)}" for xv in x["values"])
        b.line(f"  {yv['label']} (total {totals[y['id']].get(yv['id'], 0)}): {row}")
    b.line("  Totals per " + x["name"] + ": " + ", ".join(f"{v['label']}={totals[x['id']].get(v['id'], 0)}" for v in x["values"]))


def _gap_detail(b: _Builder, g: dict[str, Any], project_id: str) -> None:
    n = b.add(f"Gap: {g['title']}", f"/p/{project_id}/gaps/{g['_id']}", g["_id"])
    b.line(f"\nGAP IN FOCUS [{n}]: {g['title']}")
    b.line("Grounds: " + " | ".join(g.get("grounds") or []))
    if g.get("warrant"):
        b.line(f"Why it matters: {g['warrant']}")
    for q in (g.get("quotes") or [])[:3]:
        qn = b.add(f"{q['authors']} ({q['year']}). {q['paper']}. {q['section']} section.")
        b.line(f"[{qn}] quote: \"{q['text']}\"")
    for key, word in (("closedBy", "Addressed by"), ("rebuttal", "Closest prior work, not filling the gap")):
        w = g.get(key)
        if w:
            qn = b.add(f"{w['authors']} ({w['year']}). {w['paper']}.")
            b.line(f"[{qn}] {word}: {w['why']}")
    basis = band_basis(g)
    if basis:
        b.line(f"{band_label(g)}. {basis}")
    if g.get("question"):
        b.line(f"Research question: {g['question']}")


def _paper_open(b: _Builder, p: dict[str, Any], question: str) -> None:
    n = b.add(cite_label(p))
    b.line(f"\nPAPER OPEN FOR READING [{n}]: {p.get('title')} | {p.get('year')} | cited {p.get('citations', 0)}x")
    passages = select_passages(p, question)
    if not passages:
        b.line("(No abstract is available for this paper, so its text cannot be read.)")
    for ps in passages:
        pn = b.add(f"{cite_label(p)} {ps.section}, passage {ps.n}.")
        b.line(f"[{pn}] {ps.section}, passage {ps.n}: \"{ps.text}\"")


def _relevant(papers: list[dict[str, Any]], question: str, dims: list[dict[str, Any]], focus: dict[str, Any] | None) -> list[dict[str, Any]]:
    q = {t for t in tokens(question) if len(t) > 2 and t not in _NOISE}
    cell = (focus or {}).get("cell") or {}

    def score(p: dict[str, Any]) -> tuple[float, int]:
        f = p.get("facets") or {}
        words = tokens(p.get("title", "") + " " + " ".join(dim_value_label(dims, d, v) for d, v in f.items()))
        s = float(len(q & words))
        s += 2 * sum(1 for d, v in cell.items() if f.get(d) == v)
        return s, p.get("citations") or 0

    return sorted(papers, key=score, reverse=True)[:MAX_PAPERS]
