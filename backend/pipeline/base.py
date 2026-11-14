"""What every pipeline stage receives, and the shared helpers stages use.

A stage is `async def run(ctx: StageContext) -> None`. It reads its inputs from
MongoDB (papers, gaps, the project), writes its outputs back, and reports
progress through ctx. Stages must be idempotent: a resumed build runs an
unfinished stage again from the start, so a stage first clears or overwrites
what it produces.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable

from pymongo.database import Database

from backend.config import Settings
from backend.llm.router import LLMRouter
from backend.sources.openalex import OpenAlex

Emit = Callable[[str, dict[str, Any]], Awaitable[None]]


def citations_as_of(paper: dict[str, Any], until: str | None) -> int:
    """Citation count as it stood before the cutoff year (backtests); today's count without `until`.

    Subtracts the yearly counts from the cutoff year on. OpenAlex gives about ten years of yearly
    counts and the cutoff year is removed whole, so this slightly undercounts: the safe side.
    """
    total = int(paper.get("citations") or 0)
    if not until:
        return total
    cutoff = int(until[:4])
    later = sum(int(n or 0) for y, n in (paper.get("citationsByYear") or {}).items() if int(y) >= cutoff)
    return max(0, total - later)


@dataclass
class StageContext:
    project: dict[str, Any]
    db: Database
    llm: LLMRouter
    openalex: OpenAlex
    settings: Settings
    emit: Emit
    build_id: str = ""
    # Restrict every search to papers published on or before this date (backtests).
    until: str | None = None
    counters: dict[str, int] = field(default_factory=dict)

    @property
    def project_id(self) -> str:
        return self.project["_id"]

    @property
    def dims(self) -> list[dict[str, Any]]:
        return self.project["dims"]

    @property
    def window(self) -> tuple[int, int]:
        w = self.project["window"]
        return int(w[0]), int(w[1])

    async def log(self, text: str) -> None:
        await self.emit("log", {"text": text})

    async def count(self, **values: int) -> None:
        """Update build counters: found, mapped, gaps, checked."""
        self.counters.update(values)
        await self.emit("counters", dict(self.counters))

    async def snapshot(self) -> None:
        """Emit the year histogram and the cell counts of the first two dimensions so far.

        Years count every paper found (relevant or not yet screened); cells count
        papers placed on both of the first two dimensions.
        """
        years: dict[str, int] = {}
        cells: dict[str, int] = {}
        x, y = (self.dims + [{}, {}])[:2]
        for p in self.db.papers.find(
            {"projectId": self.project_id, "relevant": {"$ne": False}}, {"year": 1, "facets": 1, "alsoFacets": 1}
        ):
            if p.get("year"):
                years[str(p["year"])] = years.get(str(p["year"]), 0) + 1
            if x and y:
                for va in paper_values(p, x["id"]):
                    for vb in paper_values(p, y["id"]):
                        k = f"{va}|{vb}"
                        cells[k] = cells.get(k, 0) + 1
        await self.emit("years", {"counts": years})
        if x and y:
            await self.emit("cells", {"x": x["id"], "y": y["id"], "counts": cells})

    def papers(self, query: dict[str, Any] | None = None, **projection: int) -> list[dict[str, Any]]:
        q = {"projectId": self.project_id, **(query or {})}
        return list(self.db.papers.find(q, projection or None))

    def relevant_papers(self) -> list[dict[str, Any]]:
        return self.papers({"relevant": True})

    def mapped_papers(self) -> list[dict[str, Any]]:
        """Relevant papers with at least two facet values: the ones on the map."""
        return [p for p in self.relevant_papers() if len(p.get("facets") or {}) >= 2]

    def update_project(self, **fields: Any) -> None:
        self.db.projects.update_one({"_id": self.project_id}, {"$set": fields})
        self.project.update(fields)


def paper_values(paper: dict[str, Any], dim_id: str) -> list[str]:
    """The paper's values of one dimension: the primary value first, then `alsoFacets[dim_id]`."""
    first = (paper.get("facets") or {}).get(dim_id)
    out = [first] if first else []
    for v in (paper.get("alsoFacets") or {}).get(dim_id) or []:
        if v and v not in out:
            out.append(v)
    return out


def has_value(paper: dict[str, Any], dim_id: str, value_id: str) -> bool:
    return value_id in paper_values(paper, dim_id)


def now() -> datetime:
    return datetime.now(timezone.utc)


def today() -> str:
    return now().date().isoformat()


def dim_value_label(dims: list[dict[str, Any]], dim_id: str, value_id: str) -> str:
    for d in dims:
        if d["id"] == dim_id:
            for v in d["values"]:
                if v["id"] == value_id:
                    return v["label"]
    return value_id


def dim_name(dims: list[dict[str, Any]], dim_id: str) -> str:
    return next((d["name"] for d in dims if d["id"] == dim_id), dim_id)


def find_span(source: str, quote: str) -> tuple[int, int] | None:
    """Exact character span of `quote` in `source`, or None.

    Only an exact substring counts (CLAUDE.md: every quote shown to users must
    be an exact substring of the source). Surrounding whitespace and a trailing
    full stop the model may add or drop are trimmed first; nothing else is
    normalised.
    """
    q = quote.strip()
    if len(q) < 12:
        return None
    for candidate in (q, q.rstrip(".")):
        i = source.find(candidate)
        if i != -1:
            return i, i + len(candidate)
    return None


_WORD = re.compile(r"[a-z0-9]+")


def tokens(text: str) -> set[str]:
    return set(_WORD.findall(text.lower()))


def cite_label(paper: dict[str, Any]) -> str:
    """Reference-list entry used in reports and assistant sources."""
    venue = f" {paper['venue']}." if paper.get("venue") else ""
    return f"{paper.get('authors', 'Unknown')} ({paper.get('year', 'n.d.')}). {paper.get('title', '')}.{venue}"


_SENTENCE_END = re.compile(r"[.!?](?=\s)|\n")


def sentence_span(text: str, span: tuple[int, int], max_len: int = 320) -> tuple[int, int]:
    """Widen an exact span to the sentence around it, so a quoted fragment reads as evidence.

    The result is still an exact substring of `text`. Spans already longer than
    `max_len`, or sentences that would exceed it, are returned unchanged.
    """
    s, e = span
    start = 0
    for m in _SENTENCE_END.finditer(text, 0, s):
        start = m.end()
    while start < s and text[start].isspace():
        start += 1
    m = _SENTENCE_END.search(text, max(s, e - 1))
    end = len(text) if m is None else (m.end() if m.group() != "\n" else m.start())
    if end - start > max_len or start > s or end < e:
        return span
    return start, end


# Value kinds (docs/IMPLEMENTATION_SPEC.md P1): only "choice" values take part in the search for
# unstudied combinations. The rule fills in a kind when none is stored (old projects, manual scoping).
_CATCHALL = re.compile(
    r"^(other|others|multiple|various|several|general|hybrid of|combined)\b|^mixed$|\b(other|misc\w*)\b$", re.I
)
_ABSENCE = re.compile(
    r"\bonly$|^(no|none|not|without|un(evaluated|reported|stated|specified|known))\b|\bnot (evaluated|stated|reported|applicable)\b", re.I
)
VALUE_KINDS = ("choice", "catchall", "absence")


def value_kind(value: dict[str, Any]) -> str:
    """The stored kind if valid, else the rule applied to the label, else "choice"."""
    stored = value.get("kind")
    if stored in VALUE_KINDS:
        return stored
    label = str(value.get("label") or "").strip()
    if _ABSENCE.search(label):
        return "absence"
    if _CATCHALL.search(label):
        return "catchall"
    return "choice"
