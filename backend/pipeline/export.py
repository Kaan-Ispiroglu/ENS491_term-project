"""Downloadable gap material: a Markdown gap report and a BibTeX reference list."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from pymongo.database import Database

from backend.pipeline.assistant_context import p_open
from backend.pipeline.split import slug
from backend.store.views import map_papers

NEIGHBOUR_LIMIT = 20
_STUDY = (("data", "Data"), ("method", "Method"), ("baseline", "Baseline"), ("metric", "Metric"))
_STOP = {"a", "an", "the", "on", "of", "for", "in", "and", "to", "with", "is", "are", "towards", "toward"}


def filename(gap: dict[str, Any], ext: str) -> str:
    return f"{slug(gap.get('title') or 'gap')[:60].strip('-') or 'gap'}.{ext}"


def likelihood(gap: dict[str, Any]) -> str:
    p = p_open(gap)
    return "not checked yet" if p is None else f"about {round(p * 100)}% likely still open"


def _find_paper(db: Database, project_id: str, title: str) -> dict[str, Any] | None:
    for col in (db.papers, db.candidates):
        doc = col.find_one({"projectId": project_id, "title": title})
        if doc:
            return doc
    return None


def _reference(authors: str, year: Any, title: str, venue: str | None = None) -> str:
    return f"{authors} ({year}). {title}.{f' {venue}.' if venue else ''}"


def gap_markdown(db: Database, gap: dict[str, Any], project: dict[str, Any]) -> str:
    out = [f"# {gap['title']}", "", f"**Claim.** {gap.get('claim', '')}", "", f"**Likelihood.** {likelihood(gap)}.", ""]
    if gap.get("grounds"):
        out += ["## Evidence from the map", ""] + [f"- {g}" for g in gap["grounds"]] + [""]
    if gap.get("warrant"):
        out += ["## Why it matters", "", gap["warrant"], ""]
    refs: list[str] = []

    def ref(authors: str, year: Any, title: str) -> None:
        paper = _find_paper(db, gap["projectId"], title)
        entry = _reference(authors, year, title, (paper or {}).get("venue"))
        if entry not in refs:
            refs.append(entry)

    if gap.get("quotes"):
        out += ["## Evidence from the literature", ""]
        for q in gap["quotes"]:
            out += [f"> “{q['text']}”", f"> — {q['authors']} ({q['year']}), {q['section']} section", ""]
            ref(q["authors"], q["year"], q["paper"])
    prior = [(w, label) for key, label in (("closedBy", "Addressed by"), ("rebuttal", "Closest prior work")) if (w := gap.get(key))]
    if prior:
        out += ["## Closest prior work", ""]
        for w, label in prior:
            out.append(f"- {label}: {w['authors']} ({w['year']}), *{w['paper']}*. {w['why']}")
            ref(w["authors"], w["year"], w["paper"])
        out.append("")
    if gap.get("question"):
        out += ["## Research question", "", gap["question"], ""]
    study = gap.get("study") or {}
    if study:
        out += ["## Minimal study", ""] + [f"- {name}: {study[k]}" for k, name in _STUDY if study.get(k)] + [""]
    if refs:
        out += ["## References", ""] + [f"- {r}" for r in refs] + [""]
    return "\n".join(out).rstrip() + "\n"


def neighbour_docs(db: Database, gap: dict[str, Any]) -> list[dict[str, Any]]:
    cell = gap.get("cell") or {}
    near = [p for p in map_papers(db, gap["projectId"]) if any((p.get("facets") or {}).get(d) == v for d, v in cell.items())]
    near.sort(key=lambda p: -int(p.get("citations") or 0))
    return near[:NEIGHBOUR_LIMIT]


def reference_papers(db: Database, gap: dict[str, Any]) -> list[dict[str, Any]]:
    """Quote papers, closest prior work, then the most cited neighbouring papers, without repeats."""
    pid = gap["projectId"]
    docs: list[dict[str, Any]] = []
    titles = [q["paper"] for q in gap.get("quotes") or []] + [w["paper"] for k in ("closedBy", "rebuttal") if (w := gap.get(k))]
    for t in titles:
        d = _find_paper(db, pid, t)
        if d:
            docs.append(d)
    docs += neighbour_docs(db, gap)
    seen: set[str] = set()
    out = []
    for d in docs:
        key = d.get("doi") or d.get("id") or d.get("title")
        if key not in seen:
            seen.add(key)
            out.append(d)
    return out


def _ascii(text: str) -> str:
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()


def _escape(text: str) -> str:
    return re.sub(r"([&%$#_])", r"\\\1", text)


def _surname(paper: dict[str, Any]) -> str:
    names = paper.get("authorList") or []
    first = names[0] if names else (paper.get("authors") or "anon").split(" et al")[0].split(",")[0]
    return re.sub(r"[^a-z0-9]", "", _ascii(first.split()[-1] if first.split() else "anon").lower()) or "anon"


def _key(paper: dict[str, Any], used: set[str]) -> str:
    words = [w for w in re.findall(r"[a-z0-9]+", _ascii(paper.get("title") or "").lower()) if w not in _STOP]
    base = f"{_surname(paper)}{paper.get('year') or ''}{words[0] if words else ''}"
    key, n = base, 0
    while key in used:
        key = base + chr(ord("a") + n % 26) + (str(n // 26) if n >= 26 else "")
        n += 1
    used.add(key)
    return key


def gap_bibtex(db: Database, gap: dict[str, Any]) -> str:
    used: set[str] = set()
    entries = []
    for p in reference_papers(db, gap):
        authors = p.get("authorList") or ([p["authors"]] if p.get("authors") and "et al" not in p["authors"] else [])
        fields = [("title", "{" + _escape(p.get("title") or "") + "}"), ("author", _escape(" and ".join(authors))),
                  ("year", str(p.get("year") or "")), ("journal" if p.get("venue") else "", _escape(p.get("venue") or "")),
                  ("doi", p.get("doi") or "")]
        body = ",\n".join(f"  {k} = {{{v}}}" for k, v in fields if k and v)
        entries.append(f"@{'article' if p.get('venue') else 'misc'}{{{_key(p, used)},\n{body}\n}}")
    return "\n\n".join(entries) + ("\n" if entries else "")
