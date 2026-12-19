"""Candidate gaps: unstudied combinations on every dimension pair, recurring limitations, and
(behind CONTRADICTION_GAPS, see contradict.py) conflicting findings."""

from __future__ import annotations

import hashlib
import math
import logging
import os
import re
from collections import Counter, defaultdict
from typing import Any

import numpy as np

from backend.config import get_settings
from backend.llm.prompts import system
from backend.pipeline.base import StageContext, dim_name, dim_value_label as _label, find_span, has_value, paper_values, today, value_kind
from backend.pipeline.confidence import UNCHECKED_P
from backend.pipeline.factorize import factorization_scores
from backend.pipeline.recheck import ask_value
from backend.pipeline.report import compute_rank

log = logging.getLogger(__name__)

MAX_STORED = 60
PLAUSIBILITY_TOP = 40
LIMITATION_CHUNK = 100
MIN_VALUE_PAPERS = 2
# A dimension that few abstracts state leaves cells empty for lack of information,
# not lack of research, so it is left out of the search for unstudied combinations.
MIN_DIM_FILL = float(os.environ.get("MIN_DIM_FILL", "0.4"))
# Empty combinations are only reported when the map could have shown them: the pair of dimensions
# must hold enough papers per cell, and the cell must be one where papers would be expected if the
# two dimensions were unrelated (below 1.5 expected papers an empty cell happens by chance more than
# one time in five). See docs/METHOD_REVIEW.md findings 2, 6 and 11.
RECHECK_TOP = 12
RECHECK_PAPERS = 60
RECHECK_ROUNDS = 3
MAX_ALSO = 2  # secondary values per dimension and paper


def min_expected() -> float:
    return float(os.environ.get("MIN_EXPECTED", "1.5"))


def min_cell_papers() -> float:
    return float(os.environ.get("MIN_CELL_PAPERS", "3"))


MIN_GROUP_PAPERS = 3
MIN_GROUP_YEARS = 2
MAX_QUOTES = 6

PLAUSIBILITY_SCHEMA = {
    "type": "object",
    "properties": {"implausible": {"type": "array", "items": {"type": "integer"}}},
    "required": ["implausible"],
}
LIMITATIONS_SCHEMA = {
    "type": "object",
    "properties": {
        "groups": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"label": {"type": "string"}, "members": {"type": "array", "items": {"type": "integer"}}},
                "required": ["label", "members"],
            },
        }
    },
    "required": ["groups"],
}


def gap_id(project_id: str, key: list[tuple[str, str]] | str) -> str:
    """Stable across rebuilds, unique across projects."""
    raw = project_id + "|" + (key if isinstance(key, str) else "|".join(f"{a}={b}" for a, b in sorted(key)))
    return "g-" + hashlib.sha1(raw.encode()).hexdigest()[:10]


def _norm(a: np.ndarray) -> np.ndarray:
    m = a.max() if a.size else 0
    return a / m if m > 0 else a


def detector_mode() -> str:
    mode = os.environ.get("DETECTOR", "blend").strip().lower()
    return mode if mode in {"neighbour", "factorization", "blend"} else "blend"


def blend_score(neighbour: float, factorization: float, mode: str | None = None) -> float:
    mode = mode or detector_mode()
    if mode == "neighbour":
        return neighbour
    if mode == "factorization":
        return factorization
    return 0.5 * neighbour + 0.5 * factorization


# ── Unstudied combinations ───────────────────────────────────────────────────


def split_by_fill(
    papers: list[dict[str, Any]], dims: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[tuple[dict[str, Any], float]]]:
    """Dimensions stated often enough to look for gaps in, and the others with their share.

    `papers` should be every relevant paper, not only those on the map: being on the map already
    requires two stated values, which would inflate the share (to 100% on a two-dimension map).
    Papers placed from their titles alone (`titleOnly`) are left out here: a title says less than an
    abstract, so counting them would understate how often a dimension is stated.
    """
    papers = [p for p in papers if not p.get("titleOnly")]
    usable, sparse = [], []
    for d in dims:
        share = sum(1 for p in papers if (p.get("facets") or {}).get(d["id"])) / len(papers) if papers else 0.0
        (usable if share >= MIN_DIM_FILL else sparse).append(d if share >= MIN_DIM_FILL else (d, share))
    return usable, sparse


def find_cells(
    papers: list[dict[str, Any]],
    dims: list[dict[str, Any]],
    recent_from: int,
    implausible: list[dict[str, str]],
    thin: list[tuple[dict[str, Any], dict[str, Any], float]] | None = None,
) -> list[dict[str, Any]]:
    """Zero cells of every dimension pair with raw neighbour and factorization scores (normalised over all pairs).

    A pair with fewer than `min_cell_papers()` papers per cell on average is skipped (and appended to
    `thin` with that average); a cell with fewer than `min_expected()` chance-expected papers is not
    reported, because its emptiness carries no information.
    """
    known = {frozenset(h.items()) for h in implausible}
    years = [p["year"] for p in papers if p.get("year")]
    share_all = sum(y >= recent_from for y in years) / len(years) if years else 0.0
    cells: list[dict[str, Any]] = []
    for i in range(len(dims)):
        for j in range(i + 1, len(dims)):
            a, b = dims[i], dims[j]
            ia = {v["id"]: k for k, v in enumerate(a["values"])}
            ib = {v["id"]: k for k, v in enumerate(b["values"])}
            counts = np.zeros((len(ia), len(ib)))
            tot_a, tot_b = Counter(), Counter()
            rec_a, rec_b = Counter(), Counter()
            oa_a, oa_b = Counter(), Counter()
            pair_papers = 0
            for p in papers:
                vas = [v for v in paper_values(p, a["id"]) if v in ia]
                vbs = [v for v in paper_values(p, b["id"]) if v in ib]
                recent = bool(p.get("year") and p["year"] >= recent_from)
                for va in vas:
                    tot_a[va] += 1
                    rec_a[va] += recent
                    oa_a[va] += bool(p.get("openAccess"))
                for vb in vbs:
                    tot_b[vb] += 1
                    rec_b[vb] += recent
                    oa_b[vb] += bool(p.get("openAccess"))
                for va in vas:
                    for vb in vbs:
                        counts[ia[va], ib[vb]] += 1
                pair_papers += bool(vas and vbs)
            if counts.sum() == 0:
                continue
            per_cell = counts.sum() / counts.size
            if per_cell < min_cell_papers():
                if thin is not None:
                    thin.append((a, b, float(per_cell)))
                continue
            rows, cols = counts.sum(axis=1), counts.sum(axis=0)
            max_nb = max(1.0, rows.max(), cols.max())
            pred = factorization_scores(counts)
            # catch-all and absence values stay on the map and in every count above; they are not
            # directions a study chooses, so they never form a candidate cell.
            kind_a = {v["id"]: value_kind(v) for v in a["values"]}
            kind_b = {v["id"]: value_kind(v) for v in b["values"]}
            for va, ra in ia.items():
                if kind_a[va] != "choice":
                    continue
                for vb, cb in ib.items():
                    if kind_b[vb] != "choice":
                        continue
                    if counts[ra, cb] > 0 or tot_a[va] < MIN_VALUE_PAPERS or tot_b[vb] < MIN_VALUE_PAPERS:
                        continue
                    if frozenset({(a["id"], va), (b["id"], vb)}) in known:
                        continue
                    density = (rows[ra] + cols[cb]) / (2 * max_nb)
                    # Papers the cell would hold if the two dimensions were unrelated; an empty
                    # cell is only surprising when this is well above zero.
                    expected = rows[ra] * cols[cb] / counts.sum()
                    if expected < min_expected():
                        continue
                    surprise = 1.0 - math.exp(-expected)
                    n_nb = tot_a[va] + tot_b[vb]
                    share_nb = (rec_a[va] + rec_b[vb]) / n_nb
                    growth = min(max(share_nb / share_all if share_all > 0 else 1.0, 0.5), 1.5) / 1.5
                    oa = (oa_a[va] + oa_b[vb]) / n_nb
                    cells.append(
                        {
                            "dimA": a["id"], "valA": va, "dimB": b["id"], "valB": vb,
                            "neighbour": (0.7 * surprise + 0.3 * density) * growth,
                            "expected": float(expected),
                            "factorization": float(pred[ra, cb]),
                            "density": float(density),
                            "rowCount": int(rows[ra]), "colCount": int(cols[cb]),
                            "totA": int(tot_a[va]), "totB": int(tot_b[vb]),
                            "pairTotal": int(counts.sum()),
                            "pairPapers": pair_papers,
                            "feasibility": float(min(1.0, max(0.0, 0.3 + 0.4 * density + 0.3 * oa))),
                        }
                    )
    if cells:
        nb = _norm(np.array([c["neighbour"] for c in cells]))
        fa = _norm(np.array([c["factorization"] for c in cells]))
        mode = detector_mode()
        for c, n, f in zip(cells, nb, fa):
            c["neighbour"], c["factorization"] = float(n), float(f)
            c["score"] = float(blend_score(n, f, mode))
    cells.sort(key=lambda c: (-c["score"], c["dimA"], c["valA"], c["dimB"], c["valB"]))
    return cells


async def filter_implausible(ctx: StageContext, cells: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """One batched model call over the top cells; failures flag nothing.

    Returns (kept, flagged). Flagged cells are not removed from the project: `run` stores them as gaps
    marked `setAside`, so a model's opinion never deletes anything.
    """
    top = cells[:PLAUSIBILITY_TOP]
    if not top:
        return cells, []
    dims = ctx.dims
    lines = "\n".join(
        f"{n}. {dim_name(dims, c['dimA'])}: {_label(dims, c['dimA'], c['valA'])} × "
        f"{dim_name(dims, c['dimB'])}: {_label(dims, c['dimB'], c['valB'])}"
        for n, c in enumerate(top, 1)
    )
    body = (
        "A literature map of a research field has these combinations of two properties that no paper "
        "covers yet. List the numbers of combinations that cannot be meaningful research (impossible, "
        "contradictory or nonsensical). Keep any combination that someone could plausibly study."
    )
    try:
        out = await ctx.llm.json(
            task="detect.plausibility",
            system=system("detect.plausibility", body),
            prompt=f"Field: {ctx.project.get('topic', '')}\n\nCombinations:\n{lines}",
            schema=PLAUSIBILITY_SCHEMA,
        )
        bad = {int(i) for i in out.get("implausible", []) if 1 <= int(i) <= len(top)}
    except Exception as e:
        log.warning("plausibility check failed, keeping every combination: %s", e)
        return cells, []
    flagged = [top[i - 1] for i in sorted(bad)]
    gone = {id(c) for c in flagged}
    return [c for c in cells if id(c) not in gone], flagged


def cell_gap_id(project_id: str, c: dict[str, Any]) -> str:
    return gap_id(project_id, [(c["dimA"], c["valA"]), (c["dimB"], c["valB"])])


def _approx(x: float) -> str:
    return str(round(x)) if x >= 9.5 else f"{x:.1f}".rstrip("0").rstrip(".")


async def reread_cells(
    ctx: StageContext, cells: list[dict[str, Any]], relevant: list[dict[str, Any]],
    asked: dict[tuple[str, str, str], bool], second: bool = False,
) -> int:
    """Second look at papers that state one value of a cell and not the other.

    First round (`second=False`): papers whose other dimension is unassigned. An unassigned dimension
    is not evidence of absence. Second round (`second=True`): papers whose other dimension is assigned
    to a different value; a paper can have two values of one dimension. Each such paper is asked
    directly about the missing value; a "does" with an exact quote places the paper on it: as its
    value when the dimension is unassigned, otherwise as a secondary value (`alsoFacets`, at most
    MAX_ALSO per dimension, never replacing the primary value). Returns how many papers were newly
    placed. `asked` remembers (paper, dim, value) questions so that none is put twice. A cell's
    `reread` count grows by the papers considered.
    """
    relevant = [p for p in relevant if not p.get("titleOnly")]  # a title has nothing more to read
    todo: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for c in cells:
        n = 0
        for have_d, have_v, miss_d, miss_v in (
            (c["dimA"], c["valA"], c["dimB"], c["valB"]),
            (c["dimB"], c["valB"], c["dimA"], c["valA"]),
        ):
            if second:
                group = [
                    p for p in relevant
                    if has_value(p, have_d, have_v) and (p.get("facets") or {}).get(miss_d)
                    and not has_value(p, miss_d, miss_v)
                    and len((p.get("alsoFacets") or {}).get(miss_d) or []) < MAX_ALSO
                ]
            else:
                group = [
                    p for p in relevant
                    if (p.get("facets") or {}).get(have_d) == have_v and not (p.get("facets") or {}).get(miss_d)
                ]
            group.sort(key=lambda p: (-(p.get("citations") or 0), p["id"]))
            for p in group[:RECHECK_PAPERS]:
                n += 1
                key = (p["id"], miss_d, miss_v)
                if key not in asked:
                    asked[key] = False
                    todo.setdefault((miss_d, miss_v), []).append(p)
        c["reread"] = c.get("reread", 0) + n
    placed = 0
    for (d, v), papers in todo.items():
        answers = await ask_value(ctx.llm, ctx.dims, d, v, papers, ctx.project.get("topic", ""))
        for p, a in zip(papers, answers):
            if not a or a["answer"] != "does" or has_value(p, d, v):
                continue
            ev = {"text": a["text"], "span": a["span"]}
            if not (p.get("facets") or {}).get(d):
                asked[(p["id"], d, v)] = True
                p.setdefault("facets", {})[d] = v
                p.setdefault("facetEvidence", {})[d] = ev
                ctx.db.papers.update_one(
                    {"_id": p["_id"]},
                    {"$set": {f"facets.{d}": v, f"facetEvidence.{d}": ev, f"facetSource.{d}": "second-look"}},
                )
            else:
                have = p.setdefault("alsoFacets", {}).setdefault(d, [])
                if len(have) >= MAX_ALSO:
                    continue
                asked[(p["id"], d, v)] = True
                have.append(v)
                p.setdefault("alsoEvidence", {}).setdefault(d, {})[v] = ev
                ctx.db.papers.update_one(
                    {"_id": p["_id"]},
                    {"$addToSet": {f"alsoFacets.{d}": v}, "$set": {f"alsoEvidence.{d}.{v}": ev}},
                )
            placed += 1
    return placed


def cell_gap(ctx: StageContext, c: dict[str, Any]) -> dict[str, Any]:
    dims = ctx.dims
    la, lb = _label(dims, c["dimA"], c["valA"]), _label(dims, c["dimB"], c["valB"])
    na, nb = dim_name(dims, c["dimA"]), dim_name(dims, c["dimB"])
    la_l, lb_l = la.lower(), lb.lower()
    na_l, nb_l = na.lower(), nb.lower()
    cell = {c["dimA"]: c["valA"], c["dimB"]: c["valB"]}
    return {
        "id": gap_id(ctx.project_id, list(cell.items())),
        "kind": "empty-cell",
        "title": f"{la} × {lb}",
        "claim": f"None of the {c.get('pairPapers', c['pairTotal'])} papers that state both {na.lower()} and {nb.lower()} combine {la_l} with {lb_l}.",
        "cell": cell,
        "cells2d": True,
        "detectorScore": c["score"],
        "scores": {"neighbour": c["neighbour"], "factorization": c["factorization"]},
        "feasibility": c["feasibility"],
        "expected": c["expected"],
        "grounds": [
            f"{c.get('totA', c['rowCount'])} papers on the map use {la_l}; {c['rowCount']} of them also state {nb_l}.",
            f"{c.get('totB', c['colCount'])} papers on the map cover {lb_l}; {c['colCount']} of them also state {na_l}.",
            f"0 of {c.get('pairPapers', c['pairTotal'])} papers that state both {na_l} and {nb_l} combine the two.",
            f"If the two were unrelated, about {_approx(c['expected'])} of those papers would combine them.",
            *(
                [
                    f"{c['reread']} papers that state one of the two were read again for the other; "
                    "none of them covers it."
                ]
                if c.get("reread")
                else []
            ),
        ],
        "warrant": "Both neighbouring areas are active, so the empty combination is unlikely to be an accident of interest.",
        "quotes": [],
        "question": f"What does {la_l} find when applied to {lb_l}, and what has to change for it to work there?",
        "study": {
            "data": f"An existing {lb_l} benchmark from the dense neighbouring cells",
            "method": f"Apply {la_l} as published, then adapt it",
            "baseline": f"The strongest approach already used for {lb_l}",
            "metric": f"The metric the {lb_l} papers already report",
        },
    }


# ── Recurring limitations ────────────────────────────────────────────────────


def _verified_quote(p: dict[str, Any], lim: dict[str, Any]) -> dict[str, Any] | None:
    """The limitation as a quote with its span, only if it is an exact substring of the paper's text."""
    title, abstract = p.get("title") or "", p.get("abstract") or ""
    text = (lim.get("text") or "").strip()
    span = lim.get("span") or []
    source = title + "\n" + abstract
    if len(span) == 2 and source[span[0] : span[1]] == lim.get("text"):
        return {"text": lim["text"], "span": (int(span[0]), int(span[1])), "src": source}
    found = find_span(source, text)
    if found:
        return {"text": source[found[0] : found[1]], "span": found, "src": source}
    return None


# A statement of work still to do rather than of a weakness (FUTURE_WORK_GAPS=1).
FUTURE_CUE = re.compile(
    r"\b(future (work|research|studies|directions?)|further (work|research|studies)|will be (explored|investigated|"
    r"studied|addressed|extended)|remains? to be|should be (explored|investigated|studied|extended)|"
    r"we (plan|intend|aim) to|is left for|left as future)\b",
    re.I,
)


def is_future_work(text: str, section: str | None = None) -> bool:
    return section == "Future work" or bool(FUTURE_CUE.search(text))


FULL_TEXT_SECTIONS = ("Limitations", "Limitation", "Threats to validity", "Future work")
FULL_TEXT_SENTENCES = 3  # per section and paper


def full_text_limitations(db: Any, papers: list[dict[str, Any]]) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Sentences of the cached full text's Limitations and Future work sections, as limitation items.

    Each is an exact substring of its section's text and carries the section's name (FULL_TEXT=1).
    """
    from backend.pipeline.fulltext import cached_sections

    out = []
    for p in papers:
        if not p.get("year"):
            continue
        for sec in cached_sections(db, p):
            if sec["section"] not in FULL_TEXT_SECTIONS:
                continue
            text, kept, start = sec["text"], 0, 0
            for m in re.finditer(r"[^.!?]+[.!?]", text):
                sentence = m.group(0).strip()
                if len(sentence) >= 40:
                    i = text.index(sentence, start)
                    out.append((p, {"text": sentence, "span": (i, i + len(sentence)), "src": text, "section": sec["section"]}))
                    kept += 1
                start = m.end()
                if kept >= FULL_TEXT_SENTENCES:
                    break
    return out


async def group_limitations(
    ctx: StageContext, papers: list[dict[str, Any]], extra: list[tuple[dict[str, Any], dict[str, Any]]] | None = None,
    future: bool | None = None,
) -> list[dict[str, Any]]:
    """`extra`: further (paper, quote) items, such as sentences from full-text Limitations sections.

    `future` (FUTURE_WORK_GAPS=1): True groups only future-work statements, False only the others,
    None (default) groups them all together as before.
    """
    items: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for p in papers:
        if not p.get("year"):
            continue
        for lim in p.get("limitations") or []:
            q = _verified_quote(p, lim)
            if q:
                items.append((p, q))
    items += extra or []
    if future is not None:
        items = [(p, q) for p, q in items if is_future_work(q["text"], q.get("section")) == future]
    out: list[dict[str, Any]] = []
    for start in range(0, len(items), LIMITATION_CHUNK):
        chunk = items[start : start + LIMITATION_CHUNK]
        numbered = "\n".join(f"{n}. {q['text']}" for n, (_, q) in enumerate(chunk, 1))
        body = (
            "Below are limitations that papers in one research field state about their own work. Group the "
            "ones that describe the same underlying limitation. Give each group a short plain label (under "
            "ten words) and the numbers of its members. Leave out limitations that do not repeat."
        )
        try:
            res = await ctx.llm.json(
                task="detect.limitations",
                system=system("detect.limitations", body),
                prompt=f"Field: {ctx.project.get('topic', '')}\n\nLimitations:\n{numbered}",
                schema=LIMITATIONS_SCHEMA,
            )
        except Exception as e:
            log.warning("limitation grouping failed: %s", e)
            continue
        for g in res.get("groups", []):
            idx = sorted({int(i) - 1 for i in g.get("members", []) if 1 <= int(i) <= len(chunk)})
            members = [chunk[i] for i in idx]
            by_paper: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
            for p, q in members:
                by_paper.setdefault(p["id"], (p, q))
            ys = [p["year"] for p, _ in by_paper.values()]
            if len(by_paper) >= MIN_GROUP_PAPERS and len(set(ys)) >= MIN_GROUP_YEARS and g.get("label", "").strip():
                out.append({"label": g["label"].strip().rstrip("."), "members": list(by_paper.values())})
    return out


def limitation_gap(ctx: StageContext, g: dict[str, Any]) -> dict[str, Any]:
    members = g["members"]
    n = len(members)
    years = sorted(p["year"] for p, _ in members)
    span = years[-1] - years[0]
    score = 0.6 * min(1.0, n / 8) + 0.4 * min(1.0, span / 6)
    cell = None
    best = (0.0, None)
    for d in ctx.dims:
        c = Counter((p.get("facets") or {}).get(d["id"]) for p, _ in members)
        c.pop(None, None)
        if c:
            v, k = c.most_common(1)[0]
            if k / n > 0.5 and k / n > best[0]:
                best = (k / n, (d["id"], v))
    if best[1]:
        cell = {best[1][0]: best[1][1]}
    label = g["label"]
    quotes = [
        {"text": q["text"], "paper": p.get("title", ""), "authors": p.get("authors", ""), "year": p["year"],
         "section": q.get("section") or ("Title" if q["span"][1] <= len(p.get("title") or "") else "Abstract"),
         "span": list(q["span"])}
        for p, q in sorted(members, key=lambda m: (m[0]["year"], m[0]["id"]))[:MAX_QUOTES]
    ]
    future = bool(g.get("future"))
    key = f"{'future' if future else 'persistent'}|{label.lower()}" + ("|" + "=".join(next(iter(cell.items()))) if cell else "")
    gap = {
        "id": gap_id(ctx.project_id, key),
        "kind": "persistent",
        "title": label,
        "claim": f"Papers from {years[0]} to {years[-1]} keep reporting the same limitation: {label.lower()}.",
        **({"cell": cell} if cell else {}),
        "cells2d": False,
        # The papers that report it; the prior-work check (textcheck.py) leaves them out of its candidates.
        "paperIds": sorted(p["id"] for p, _ in members),
        "detectorScore": score,
        "feasibility": 0.5,
        "grounds": [
            f"{n} papers state this limitation.",
            f"The papers were published between {years[0]} and {years[-1]}.",
        ],
        "warrant": "A limitation that papers keep reporting across several years suggests the problem has not been solved.",
        "quotes": quotes,
        "question": f"What would it take to remove this limitation: {label.lower()}?",
        "study": {
            "data": "The benchmarks of the papers that report the limitation",
            "method": "A method designed to address the limitation directly",
            "baseline": "The strongest method among those papers",
            "metric": "The measure on which those papers report the limitation",
        },
    }
    if future:
        gap.update(
            subtype="future-work",
            claim=f"Papers from {years[0]} to {years[-1]} keep suggesting the same next step: {label.lower()}.",
            grounds=[f"{n} papers suggest this as future work.", f"The papers were published between {years[0]} and {years[-1]}."],
            warrant="A next step that several papers suggest, with no paper reporting it done, is a candidate gap.",
            question=f"What happens when this suggested next step is carried out: {label.lower()}?",
        )
    return gap


# ── Stage ────────────────────────────────────────────────────────────────────


async def run(ctx: StageContext) -> None:
    relevant = ctx.relevant_papers()
    dims = ctx.dims
    existing = list(
        ctx.db.gaps.find(
            {"projectId": ctx.project_id},
            {"watched": 1, "dismissed": 1, "setAside": 1, "verdict": 1, "closedBy": 1, "closingPapers": 1, "pOpenOverride": 1},
        )
    )
    user_state = {g["_id"]: (bool(g.get("watched")), g.get("dismissed")) for g in existing}
    # A gap a user closed with their own paper (a finished challenge) stays closed through a rebuild.
    answered = {c["_id"] for c in ctx.db.challenges.find({"projectId": ctx.project_id, "state": "done"}, {"_id": 1})}
    user_closed = {
        g["_id"]: g for g in existing if g["_id"] in answered and g.get("closedBy") and g.get("verdict") == "closed"
    }

    recent_from = ctx.window[1] - 2
    usable, sparse = split_by_fill(relevant, dims)
    for d, share in sparse:
        await ctx.log(
            f"“{d['name']}” is stated in only {round(share * 100)}% of the abstracts, so it was not used "
            "to look for unstudied combinations"
        )

    def on_map() -> list[dict[str, Any]]:
        return [p for p in relevant if len(p.get("facets") or {}) >= 2]

    # Cells already set aside stay set aside without asking the model again: a legacy
    # `project.implausible` list (converted here, then cleared) and gaps stored with `setAside`.
    # A restored gap is never set aside again.
    restored = set(ctx.project.get("restored") or [])
    legacy = {frozenset(h.items()) for h in ctx.project.get("implausible") or []}
    already = {g["_id"] for g in existing if g.get("setAside")}
    known: list[dict[str, str]] = []
    thin: list[tuple[dict[str, Any], dict[str, Any], float]] = []
    cells = find_cells(on_map(), usable, recent_from, known, thin)
    for a, b, per_cell in thin:
        await ctx.log(
            f"Too few papers state both “{a['name']}” and “{b['name']}” (about {_approx(per_cell)} per "
            "combination) to tell an unstudied combination from chance, so that pair was not searched"
        )
    # Read again the papers that state only one value of a candidate combination, until the
    # strongest candidates have all been through it.
    asked: dict[tuple[str, str, str], bool] = {}
    seen_cells: dict[frozenset, int] = {}
    placed_total = 0
    for _ in range(RECHECK_ROUNDS):
        fresh = [
            c for c in cells[:RECHECK_TOP]
            if frozenset({(c["dimA"], c["valA"]), (c["dimB"], c["valB"])}) not in seen_cells
        ]
        if not fresh:
            break
        placed = await reread_cells(ctx, fresh, relevant, asked)
        for c in fresh:
            seen_cells[frozenset({(c["dimA"], c["valA"]), (c["dimB"], c["valB"])})] = c["reread"]
        placed_total += placed
        if placed:
            cells = find_cells(on_map(), usable, recent_from, known)
    # Second round, for the cells that survived the first: a paper that states one value and has the
    # other dimension on a different value may have both values of that dimension.
    top = cells[:RECHECK_TOP]
    for c in top:
        c["reread"] = seen_cells.get(frozenset({(c["dimA"], c["valA"]), (c["dimB"], c["valB"])}), 0)
    placed = await reread_cells(ctx, top, relevant, asked, second=True)
    for c in top:
        seen_cells[frozenset({(c["dimA"], c["valA"]), (c["dimB"], c["valB"])})] = c["reread"]
    placed_total += placed
    if placed:
        cells = find_cells(on_map(), usable, recent_from, known)
    for c in cells:
        c["reread"] = seen_cells.get(frozenset({(c["dimA"], c["valA"]), (c["dimB"], c["valB"])}), 0)
    if asked:
        await ctx.log(
            f"Read {len(asked)} abstracts again for a value they had not stated; {placed_total} "
            f"turned out to cover it, which removed combinations that only looked unstudied"
            if placed_total
            else f"Read {len(asked)} abstracts again for a value they had not stated; none covered it"
        )
    papers = on_map()
    def pre_aside(c: dict[str, Any]) -> bool:
        gid = cell_gap_id(ctx.project_id, c)
        if gid in restored:
            return False
        return gid in already or frozenset({(c["dimA"], c["valA"]), (c["dimB"], c["valB"])}) in legacy

    aside = [c for c in cells if pre_aside(c)]
    cells = [c for c in cells if not pre_aside(c)]
    cells, flagged = await filter_implausible(ctx, cells)
    aside += [c for c in flagged if cell_gap_id(ctx.project_id, c) not in restored]
    cells += [c for c in flagged if cell_gap_id(ctx.project_id, c) in restored]
    cells.sort(key=lambda c: (-c["score"], c["dimA"], c["valA"], c["dimB"], c["valB"]))
    if ctx.project.get("implausible"):
        ctx.update_project(implausible=[])
    settings = ctx.settings or get_settings()
    extra = []
    if settings.full_text:
        from backend.pipeline import fulltext

        # The most cited papers are read before detection so their Limitations sections can count.
        for p in fulltext.important_papers(papers, [], settings.full_text_top_n):
            try:
                await fulltext.fetch(ctx.db, ctx.openalex, p)
            except Exception:
                log.exception("full text failed for %s", p["id"])
        extra = full_text_limitations(ctx.db, papers)
        if extra:
            await ctx.log(f"Added {len(extra)} sentences from the Limitations and Future work sections of full texts")
    if settings.future_work_gaps:
        groups = await group_limitations(ctx, papers, extra, future=False)
        groups += [{**g, "future": True} for g in await group_limitations(ctx, papers, extra, future=True)]
    else:
        groups = await group_limitations(ctx, papers, extra)
    conflicts: list[dict[str, Any]] = []
    if (ctx.settings or get_settings()).contradiction_gaps:
        from backend.pipeline import contradict  # imports this module

        conflicts = [contradict.contradiction_gap(ctx, g) for g in await contradict.group_claims(ctx, papers)]

    gaps = [cell_gap(ctx, c) for c in cells] + [limitation_gap(ctx, g) for g in groups] + conflicts
    seen: dict[str, dict[str, Any]] = {}
    for g in gaps:
        if g["id"] not in seen or g["detectorScore"] > seen[g["id"]]["detectorScore"]:
            seen[g["id"]] = g
    kept = sorted(seen.values(), key=lambda g: (-g["detectorScore"], g["id"]))[:MAX_STORED]
    # Set-aside cells do not compete for the stored places; they follow the kept gaps.
    set_aside = sorted(
        (g for g in (cell_gap(ctx, c) for c in aside) if g["id"] not in seen),
        key=lambda g: (-g["detectorScore"], g["id"]),
    )
    for g in set_aside:
        g["setAside"] = "implausible"
    final = kept + set_aside
    on = today()
    for g in final:
        g["projectId"] = ctx.project_id
        g["_id"] = g["id"]
        g["verdict"] = "unverified"
        g["detectedOn"] = on
        g["rank"] = g["detectorScore"] * UNCHECKED_P * (0.5 + g["feasibility"] / 2)
        g["watched"], g["dismissed"] = user_state.get(g["id"], (False, None))
        old = user_closed.get(g["id"])
        if old and not g.get("setAside"):
            g.update(verdict="closed", closedBy=old["closedBy"], pOpenOverride=old.get("pOpenOverride"), userClosed=True)
            if old.get("closingPapers"):
                g["closingPapers"] = old["closingPapers"]
            g["rank"] = compute_rank(g)

    ctx.db.gaps.delete_many({"projectId": ctx.project_id})
    if final:
        ctx.db.gaps.insert_many(final)
    await ctx.count(gaps=len(kept))
    n_cells = sum(g["kind"] == "empty-cell" for g in kept)
    n_con = sum(g["kind"] == "contradiction" for g in kept)
    n_lim = len(kept) - n_cells - n_con
    await ctx.log(
        f"Found {n_cells} unstudied combination{'' if n_cells == 1 else 's'}"
        + (f", {n_lim} recurring limitation{'' if n_lim == 1 else 's'} and " if n_con else " and ")
        + (f"{n_con} conflicting finding{'' if n_con == 1 else 's'}" if n_con else f"{n_lim} recurring limitation{'' if n_lim == 1 else 's'}")
        + (f"; {len(set_aside)} set aside as implausible" if set_aside else "")
    )
