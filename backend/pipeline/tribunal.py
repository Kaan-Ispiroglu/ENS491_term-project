"""Prior-work check for the top candidate gaps.

For each empty cell we search the literature again, with no lower year bound,
and read what turns up with the same extraction used for the map. The verdict
comes from matching the extracted facets against the cell; the language model
only phrases a sentence about a verdict that is already decided.
"""

from __future__ import annotations

import asyncio
import logging
import math
import re
from typing import Any

from backend.llm.router import get_router
from backend.pipeline import extract as extract_mod
from backend.pipeline import recheck, screen
from backend.pipeline.base import StageContext, citations_as_of, dim_name, dim_value_label, find_span, has_value, now, today, tokens
from backend.pipeline.report import compute_rank
from backend.llm.prompts import system
from backend.sources.openalex import OpenAlexError, get_openalex
from backend.store.mongo import get_db

log = logging.getLogger(__name__)

CONCURRENCY = 3
KEEP_CANDIDATES = 20
SCREEN_POOL = 30  # ranked candidates screened for relevance before the best KEEP_CANDIDATES are read
P_OPEN_CLOSED = 0.03
FULL_TEXT_LOOK = 3  # partly-closing candidates read in full (FULL_TEXT=1), most cited first
FULL_TEXT_CHARS = 12000  # of a paper's full text shown to the second look
CONFIRM_TOP = 5  # closing candidates confirmed per round, most cited first; the next round only if none survived
_JARGON = re.compile(r"\b(partial(ly)?|classif\w*|verdicts?|tribunal|dossier|facets?)\b|P\(open\)", re.I)
_QUOTED = re.compile(r"“([^”]*)”|\"([^\"]*)\"")
_STOP = {"of", "the", "a", "an", "and", "or", "for", "in", "on", "to", "with", "by", "based"}

QUERIES_SCHEMA = {
    "type": "object",
    "properties": {"queries": {"type": "array", "items": {"type": "string"}}},
    "required": ["queries"],
}
EXPLAIN_SCHEMA = {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}


# ── Structured matching ──────────────────────────────────────────────────────


def _label_tokens(label: str) -> set[str]:
    return tokens(label) - _STOP


def mentions(text: str, label: str) -> bool:
    """True if at least half of the label's words appear in `text`."""
    want = _label_tokens(label)
    if not want:
        return False
    return len(want & tokens(text)) >= math.ceil(len(want) / 2)


def match_cell(
    paper: dict[str, Any], facets: dict[str, str], cell: dict[str, str], dims: list[dict[str, Any]],
    also: dict[str, Any] | None = None,
) -> str:
    """'closes' if the paper covers both cell values, 'partial' if it covers one and refers to the
    other, else 'none'.

    `facets` are the values the general extraction assigned; `also` holds what the second look
    (`recheck.read_and_match`) found for a value the extraction left out. Without `also` the result
    is 'closes' or 'none': a word match in the text is not evidence either way.
    """
    return recheck.match_kind({"facets": facets, "also": also or {}}, cell)


def cell_labels(dims: list[dict[str, Any]], cell: dict[str, str]) -> list[str]:
    return [dim_value_label(dims, d, v) for d, v in cell.items()]


def facts_for(paper: dict[str, Any], extraction: dict[str, Any], cell: dict[str, str], dims: list[dict[str, Any]]):
    """Matched facets with their exact quotes: [(dimension name, value label, quote)]."""
    out = []
    for d, v in cell.items():
        ev = (extraction.get("facetEvidence") or {}).get(d) or {}
        also = (extraction.get("also") or {}).get(d) or {}
        conf = (extraction.get("confirmed") or {}).get(d) or {}
        if extraction.get("facets", {}).get(d) == v or v in ((extraction.get("alsoFacets") or {}).get(d) or []):
            if extraction.get("facets", {}).get(d) != v:
                ev = ((extraction.get("alsoEvidence") or {}).get(d) or {}).get(v) or {}
            quote = conf.get("text") if conf.get("answer") == "does" and conf.get("value") == v else None
            out.append((dim_name(dims, d), dim_value_label(dims, d, v), quote or ev.get("text", "")))
        elif also.get("value") == v and also.get("answer") == "does":
            out.append((dim_name(dims, d), dim_value_label(dims, d, v), also.get("text", "")))
    return out


def invented_quote(text: str, source: str, labels: list[str]) -> bool:
    """True if `text` quotes a passage of 12 or more characters that is not in `source`.

    Shorter quoted fragments, and a quoted value label, are names and are left alone.
    """
    names = {lab.lower() for lab in labels}
    for m in _QUOTED.finditer(text):
        passage = (m.group(1) or m.group(2) or "").strip()
        if len(passage) >= 12 and passage.lower() not in names and find_span(source, passage) is None:
            return True
    return False


async def explain(
    llm: Any, verdict: str, paper: dict[str, Any], facts: list[tuple[str, str, str]], labels: list[str]
) -> str:
    """One or two plain sentences about a verdict that is already decided; a template if the model fails."""
    who = f"{paper.get('authors', 'Unknown')} ({paper.get('year', 'n.d.')})"
    matched = " and ".join(f"“{f[1]}”" for f in facts) or "one of the two"
    if verdict == "closes":
        template = f"{who} study {labels[0]} together with {labels[1]}, which is the combination this gap describes."
    else:
        missing = next((lab for lab in labels if lab not in {f[1] for f in facts}), labels[1])
        template = f"{who} cover {matched} but do not clearly address {missing}, so the gap is only partly open."
    body = "\n".join(f"- {n}: {lab}. Quote: “{q}”" for n, lab, q in facts)
    relation = (
        "the paper studies both ideas together"
        if verdict == "closes"
        else "the paper studies one of the two ideas but does not clearly address the other"
    )
    prompt = (
        f"RELATION: {relation}\nGAP: {labels[0]} × {labels[1]}\nPAPER: {paper.get('title', '')}\n"
        f"AUTHORS: {paper.get('authors', '')} ({paper.get('year', '')})\nWHAT THE PAPER STATES:\n{body}"
    )
    try:
        out = await llm.json(
            task="tribunal.explain",
            system=system(
                "tribunal.explain",
                "Write one or two plain sentences for a researcher saying how this paper relates to the gap, "
                "for example: \"Okafor (2023) comes closest: it studies X but not Y.\" or \"Okafor (2023) study X "
                "together with Y.\" Use only the facts given and name the authors and year. Do not use the words "
                "partial, classified, verdict, match or facet, and do not argue with the stated relation.",
            ),
            prompt=prompt,
            schema=EXPLAIN_SCHEMA,
        )
        text = str(out.get("text", "")).strip()
        source = f"{paper.get('title') or ''}\n{paper.get('abstract') or ''}"
        if not 10 <= len(text) <= 500 or _JARGON.search(text) or invented_quote(text, source, labels):
            return template
        return text
    except Exception:
        return template


# ── Searching ────────────────────────────────────────────────────────────────


def fallback_queries(labels: list[str], topic: str) -> list[str]:
    return [f"{labels[0]} {labels[1]}", f"{labels[0]} {labels[1]} {topic}", f"{labels[1]} using {labels[0]}"]


async def write_queries(ctx_llm: Any, labels: list[str], topic: str) -> list[str]:
    try:
        out = await ctx_llm.json(
            task="tribunal.queries",
            system=system(
                "tribunal.queries",
                "Write 3 to 5 different literature searches that would find a paper combining the two ideas, "
                "using synonyms and the jargon of the field. Each search is a short keyword phrase.",
            ),
            prompt=f"TOPIC: {topic}\nVALUE_1: {labels[0]}\nVALUE_2: {labels[1]}",
            schema=QUERIES_SCHEMA,
        )
        qs = [q.strip() for q in out.get("queries", []) if isinstance(q, str) and q.strip()]
    except Exception:
        qs = []
    return list(dict.fromkeys(qs))[:5] or fallback_queries(labels, topic)


async def _search(oa: Any, query: str, mode: str, until: str | None) -> list[dict[str, Any]] | None:
    """Results, or None when the search failed (so a dead service is not read as 'nothing found')."""
    try:
        return await oa.search(query, mode=mode, until=until, per_page=25)
    except Exception as e:
        log.warning("prior-work search failed: %s", e)
        return None


def neighbours(map_papers: list[dict[str, Any]], cell: dict[str, str]) -> list[dict[str, Any]]:
    """The three most cited map papers with each of the two values (the row and the column of the cell)."""
    out: dict[str, dict[str, Any]] = {}
    for d, v in cell.items():
        group = [p for p in map_papers if has_value(p, d, v)]
        for p in sorted(group, key=lambda p: -(p.get("citations") or 0))[:3]:
            out[p["id"]] = p
    return list(out.values())


def rank_candidates(
    papers: list[dict[str, Any]], labels: list[str], topic: str, exclude: set[str],
    lists: list[list[dict[str, Any]]] | None = None, keep: int = KEEP_CANDIDATES,
) -> list[dict[str, Any]]:
    """Best candidates first.

    With `lists` (the search results, each in the search engine's own relevance order) a paper is
    ranked by how high and how often the searches returned it (reciprocal-rank fusion). The searches
    were written to find the combination, synonyms included, so their order is better evidence than
    counting the label's words in the abstract, which cannot tell "model-based" from any abstract
    that says "model". Word overlap only breaks ties, and is the whole score when `lists` is absent.
    """
    want = (_label_tokens(labels[0]) | _label_tokens(labels[1]))
    topic_t = tokens(topic) - _STOP
    fused: dict[str, float] = {}
    for results in lists or []:
        for rank, p in enumerate(results):
            fused[p["id"]] = fused.get(p["id"], 0.0) + 1.0 / (60 + rank)
    scored = []
    for p in papers:
        if p["id"] in exclude or not (p.get("abstract") or "").strip():
            continue
        t = tokens(f"{p.get('title', '')} {p.get('abstract', '')}")
        both = sum(1 for lab in labels if mentions(f"{p.get('title', '')} {p.get('abstract', '')}", lab))
        scored.append((fused.get(p["id"], 0.0), both * 3 + 2 * len(t & want) + len(t & topic_t), p.get("citations") or 0, p))
    scored.sort(key=lambda s: (-s[0], -s[1], -s[2]))
    return [s[-1] for s in scored[:keep]]


async def screen_candidates(ctx: StageContext, papers: list[dict[str, Any]], keep: int = KEEP_CANDIDATES) -> list[dict[str, Any]]:
    """Drop candidates that are not about the map's topic, with the same check the map's papers passed.

    A paper on a neighbouring topic must not close a gap. A candidate whose screening failed or was
    not answered is kept, so a model outage cannot hide prior work.
    """
    verdicts: dict[str, tuple[bool, str]] = {}
    try:
        for start in range(0, len(papers), screen.BATCH):
            verdicts.update(await screen._screen_with_retry(ctx, papers[start : start + screen.BATCH]))
    except Exception as e:
        log.warning("candidate screening failed, keeping every candidate: %s", e)
        return papers[:keep]
    return [p for p in papers if verdicts.get(p["id"], (True, ""))[0]][:keep]


async def gather_candidates(
    ctx: StageContext, gap: dict[str, Any], labels: list[str], queries: list[str], map_papers: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    cell = gap["cell"]
    jobs = [_search(ctx.openalex, q, m, ctx.until) for q in queries for m in ("keyword", "semantic")]
    n_searches = len(jobs)
    for p in neighbours(map_papers, cell):
        jobs.append(_cited_by(ctx.openalex, p["id"], ctx.until))
    found: dict[str, dict[str, Any]] = {}
    results = await asyncio.gather(*jobs)
    if jobs and all(r is None for r in results):
        raise OpenAlexError("OpenAlex: every prior-work search failed")
    for batch in results:
        for p in batch or []:
            if ctx.until:
                p = {**p, "citations": citations_as_of(p, ctx.until)}
            found.setdefault(p["id"], p)
    in_map = {p["id"] for p in map_papers}
    searched = [r or [] for r in results[:n_searches]]  # citation lists carry no relevance order
    ranked = rank_candidates(list(found.values()), labels, ctx.project["topic"], in_map, lists=searched, keep=SCREEN_POOL)
    return await screen_candidates(ctx, ranked)


async def _cited_by(oa: Any, work_id: str, until: str | None) -> list[dict[str, Any]] | None:
    try:
        return await oa.cited_by(work_id, until=until, per_page=25)
    except Exception as e:
        log.warning("citation lookup failed: %s", e)
        return None


# ── Verdict and storage ──────────────────────────────────────────────────────


def prior_work(paper: dict[str, Any], why: str) -> dict[str, Any]:
    return {"paper": paper["title"], "authors": paper.get("authors", "Unknown"), "year": int(paper.get("year") or 0), "why": why}


def candidate_entry(paper: dict[str, Any], extraction: dict[str, Any], match: str) -> dict[str, Any]:
    return {
        "id": paper["id"],
        "title": paper["title"],
        "authors": paper.get("authors", "Unknown"),
        "year": int(paper.get("year") or 0),
        "doi": paper.get("doi", ""),
        "facets": extraction.get("facets") or {},
        **({"also": extraction["also"]} if extraction.get("also") else {}),
        **({"confirmed": extraction["confirmed"]} if extraction.get("confirmed") else {}),
        "match": match,
    }


def apply_verdict(
    gap: dict[str, Any], verdict: str, closed_by: dict | None, rebuttal: dict | None, closing_papers: int | None = None
) -> dict[str, Any]:
    """Fields to $set and $unset on the gap for a verdict; also refreshes its rank."""
    sets: dict[str, Any] = {"verdict": verdict}
    unsets: dict[str, str] = {}
    for name, value in (("closedBy", closed_by), ("rebuttal", rebuttal)):
        if value:
            sets[name] = value
        else:
            unsets[name] = ""
    if verdict == "closed":
        sets["pOpenOverride"] = P_OPEN_CLOSED
        if closing_papers:
            sets["closingPapers"] = closing_papers
        else:
            unsets["closingPapers"] = ""
    else:
        unsets["pOpenOverride"] = ""
        unsets["closingPapers"] = ""
    sets["rank"] = compute_rank({**{k: v for k, v in gap.items() if k not in unsets}, **sets})
    return {"$set": sets, **({"$unset": unsets} if unsets else {})}


def store_candidates(db: Any, project_id: str, gap_id: str, papers: list[tuple[dict, dict, str]]) -> None:
    for paper, extraction, match in papers:
        db.candidates.update_one(
            {"_id": f"{project_id}:{paper['id']}"},
            {
                "$set": {
                    "projectId": project_id,
                    **{k: paper.get(k) for k in ("id", "title", "authors", "year", "doi", "abstract", "citations")},
                    "facets": extraction.get("facets") or {},
                    "facetEvidence": extraction.get("facetEvidence") or {},
                    **({"also": extraction["also"]} if extraction.get("also") else {}),
                    **({"confirmed": extraction["confirmed"]} if extraction.get("confirmed") else {}),
                },
                "$addToSet": {"gapIds": gap_id},
            },
            upsert=True,
        )


async def judge(
    llm: Any,
    dims: list[dict[str, Any]],
    cell: dict[str, str],
    papers: list[dict[str, Any]],
    extractions: list[dict[str, Any]],
    topic: str = "",
) -> dict[str, Any]:
    """Match every candidate and decide the verdict, with a written reason for the deciding paper.

    A candidate that covers one value is asked directly about the other (second look) before it is
    counted as covering only one. A candidate that would close is then asked directly about the side
    the extraction assigned as well, and closes only if both answers are "does" with an exact quote.
    At most CONFIRM_TOP such candidates (most cited first) are confirmed per round; the next round
    only runs if none survived, so the verdict cannot flip to open because of the cap.
    `closing` counts the confirmed closing papers, `unfinished` is True when every confirmation
    question failed (the answer is then unknown, not "open").
    """
    labels = cell_labels(dims, cell)
    extractions = [dict(e) for e in extractions]  # the second look adds to them; the shared cache stays clean
    await recheck.read_and_match(llm, dims, cell, papers, extractions, topic)
    order = sorted(
        (i for i, e in enumerate(extractions) if recheck.match_kind(e, cell) == "closes"),
        key=lambda i: -(papers[i].get("citations") or 0),
    )
    asked = failed = 0
    for start in range(0, len(order), CONFIRM_TOP):
        chunk = order[start : start + CONFIRM_TOP]
        a, f = await recheck.confirm_closers(llm, dims, cell, papers, extractions, topic, chunk)
        asked, failed = asked + a, failed + f
        if any(recheck.match_kind(extractions[i], cell, strict=True) == "closes" for i in chunk):
            break
    kinds = [recheck.match_kind(e, cell, strict=True) for e in extractions]
    rows = list(zip(papers, extractions, kinds))
    verdict, best = "open", None
    for kind, name in (("closes", "closed"), ("partial", "partial")):
        pool = [r for r in rows if r[2] == kind]
        if pool:
            verdict, best = name, max(pool, key=lambda r: r[0].get("citations") or 0)
            break
    prior = None
    if best:
        paper, extraction, kind = best
        why = await explain(llm, kind, paper, facts_for(paper, extraction, cell, dims), labels)
        prior = prior_work(paper, why)
    return {
        "verdict": verdict, "prior": prior, "rows": rows, "best": best,
        "closing": sum(k == "closes" for k in kinds), "unfinished": asked > 0 and failed == asked and verdict != "closed",
    }


async def extract_cached(ctx: StageContext, cache: dict[str, dict], papers: list[dict[str, Any]]) -> list[dict[str, Any]]:
    todo = [p for p in papers if p["id"] not in cache]
    if todo:
        for p, e in zip(todo, await extract_mod.extract_papers(ctx.llm, ctx.dims, todo, ctx.project["topic"])):
            cache[p["id"]] = e
    return [cache[p["id"]] for p in papers]


def full_text_body(sections: list[dict[str, str]], limit: int = FULL_TEXT_CHARS) -> str:
    """The paper's sections in order, headed by their names, cut at `limit` characters."""
    out, size = [], 0
    for s in sections:
        part = f"{s['section']}. {s['text']}"
        if size + len(part) > limit:
            part = part[: max(0, limit - size)]
        if part:
            out.append(part)
            size += len(part) + 1
        if size >= limit:
            break
    return "\n".join(out)


async def full_text_look(ctx: StageContext, cell: dict[str, str], res: dict[str, Any]) -> dict[str, Any]:
    """FULL_TEXT=1: when only partly-closing papers were found, read the open-access full text of the most
    cited of them (FULL_TEXT_LOOK) and ask the same quoted questions on it, confirmed on both sides.

    A paper whose full text covers both values closes the gap. Quotes must be exact substrings of the
    full text shown. Returns `res` updated, with `fullText` = {"read", "closedBy"}.
    """
    from backend.pipeline import fulltext

    rows = list(res["rows"])
    order = sorted((i for i, r in enumerate(rows) if r[2] == "partial"), key=lambda i: -(rows[i][0].get("citations") or 0))
    read, closer = 0, None
    for i in order[:FULL_TEXT_LOOK]:
        paper, extraction, _ = rows[i]
        rec = await fulltext.fetch(ctx.db, ctx.openalex, {**paper, "projectId": ctx.project_id})
        if rec.get("status") != "ok":
            continue
        read += 1
        full = {**paper, "abstract": full_text_body(rec.get("sections") or [])}
        e2 = {**extraction, "also": {}, "confirmed": {}}
        kind = (await recheck.read_and_match(ctx.llm, ctx.dims, cell, [full], [e2], ctx.project["topic"], confirm=True))[0]
        if kind == "closes":
            rows[i] = (paper, e2, "closes")
            closer = i
            break
    out = {**res, "rows": rows, "fullText": {"read": read, "closedBy": rows[closer][0]["id"] if closer is not None else None}}
    if closer is not None:
        paper, e2, _ = rows[closer]
        why = await explain(ctx.llm, "closes", paper, facts_for(paper, e2, cell, ctx.dims), cell_labels(ctx.dims, cell))
        out.update(verdict="closed", prior=prior_work(paper, f"{why} (Read in the paper's open-access full text.)"),
                   best=rows[closer], closing=max(1, res.get("closing") or 0))
    return out


async def check_gap(ctx: StageContext, gap: dict[str, Any], map_papers: list[dict[str, Any]], cache: dict) -> str:
    """Check one gap, store the result and return the phrase for the log line."""
    cell = gap["cell"]
    labels = cell_labels(ctx.dims, cell)
    queries = await write_queries(ctx.llm, labels, ctx.project["topic"])
    papers = await gather_candidates(ctx, gap, labels, queries, map_papers)
    extractions = await extract_cached(ctx, cache, papers)
    res = await judge(ctx.llm, ctx.dims, cell, papers, extractions, ctx.project["topic"])
    if res["verdict"] == "partial" and ctx.settings is not None and getattr(ctx.settings, "full_text", False):
        res = await full_text_look(ctx, cell, res)
    verdict, prior, rows = res["verdict"], res["prior"], res["rows"]
    if res["unfinished"]:
        raise RuntimeError("every confirmation question failed")  # the gap stays unchecked
    ctx.db.gaps.update_one(
        {"_id": gap["_id"]},
        {
            "$set": {
                "tribunal": {
                    "queries": queries,
                    "candidates": [candidate_entry(p, e, m) for p, e, m in rows],
                    "checkedAt": now().isoformat(),
                    **({"closingPapers": res["closing"]} if verdict == "closed" else {}),
                    **({"fullText": res["fullText"]} if "fullText" in res else {}),
                }
            }
        },
    )
    store_candidates(ctx.db, ctx.project_id, gap["_id"], rows)
    closed_by = prior if verdict == "closed" else None
    rebuttal = prior if verdict == "partial" else None
    ctx.db.gaps.update_one({"_id": gap["_id"]}, apply_verdict(gap, verdict, closed_by, rebuttal, res["closing"]))
    if verdict == "closed":
        return f"already studied by {res['best'][0].get('authors')} ({res['best'][0].get('year')})"
    return "partly open" if verdict == "partial" else "still open"


async def run(ctx: StageContext) -> None:
    gaps = [
        g
        for g in ctx.db.gaps.find({"projectId": ctx.project_id, "kind": "empty-cell"})
        if len(g.get("cell") or {}) == 2 and g.get("dismissed") is None and not g.get("setAside") and not g.get("userClosed")
    ]
    gaps.sort(key=lambda g: -(g.get("detectorScore") or 0))
    gaps = gaps[: ctx.settings.tribunal_top_k]
    map_papers = ctx.mapped_papers()
    cache: dict[str, dict] = {}
    sem = asyncio.Semaphore(CONCURRENCY)
    done = 0

    async def one(gap: dict[str, Any]) -> None:
        nonlocal done
        async with sem:
            try:
                outcome = await check_gap(ctx, gap, map_papers, cache)
            except Exception:
                log.exception("prior-work check failed for gap %s", gap["_id"])
                outcome = None
            done += 1
            if outcome:
                a, b = cell_labels(ctx.dims, gap["cell"])
                await ctx.log(f"Checked “{a} × {b}”: {outcome}")
            else:
                await ctx.log(f"Could not finish checking {gap.get('title', 'a gap')}; it stays unchecked.")
            await ctx.count(checked=done)

    await asyncio.gather(*(one(g) for g in gaps))

    if ctx.settings is not None and ctx.settings.persistent_check:
        from backend.pipeline import textcheck  # imports this module

        await textcheck.run(ctx)

    if ctx.settings is not None and ctx.settings.full_text:
        from backend.pipeline import fulltext

        await fulltext.run(ctx)


# ── Challenge by DOI ─────────────────────────────────────────────────────────


async def check_challenge(project: dict[str, Any], gap: dict[str, Any], doi: str) -> dict[str, Any]:
    """Read the paper a user names and match it against the gap's cell; close the gap if it fills it."""
    db = get_db()
    dims = project["dims"]
    cell = gap.get("cell") or {}
    gap_id = gap.get("_id") or gap.get("id")
    db.challenges.update_one(
        {"_id": gap_id}, {"$set": {"projectId": project["_id"], "doi": doi, "state": "checking"}}, upsert=True
    )
    result: dict[str, Any] = {"outcome": "not-found", "text": "", "priorWork": None}
    paper = None
    try:
        paper = await get_openalex().by_doi(doi)
    except Exception:
        paper = None
    if paper is None:
        result["text"] = "We could not find a paper with that DOI, so the assessment of this gap does not change."
    elif len(cell) != 2 or not (paper.get("abstract") or "").strip():
        result.update(outcome="unrelated", text="We could not read enough of that paper to compare it with this gap, so the assessment of this gap does not change.")
    else:
        llm = get_router()
        extraction = (await extract_mod.extract_papers(llm, dims, [paper], project["topic"]))[0]
        kind = (await recheck.read_and_match(llm, dims, cell, [paper], [extraction], project["topic"], confirm=True))[0]
        facts = facts_for(paper, extraction, cell, dims)
        if kind == "closes":
            why = await explain(llm, kind, paper, facts, cell_labels(dims, cell))
            prior = prior_work(paper, why)
            db.gaps.update_one({"_id": gap_id}, apply_verdict(gap, "closed", prior, None, 1))
            store_candidates(db, project["_id"], gap_id, [(paper, extraction, kind)])
            result.update(outcome="closes", priorWork=prior, text=f"We read the paper you named. {why} The gap is now marked as already addressed.")
        elif kind == "partial":
            why = await explain(llm, kind, paper, facts, cell_labels(dims, cell))
            result.update(
                outcome="partial",
                priorWork=prior_work(paper, why),
                text="We read the paper you named. It covers one side of this gap but not both, so the assessment of this gap does not change.",
            )
        else:
            sides = "one side of this gap but not the other" if facts else "neither side of this gap"
            result.update(
                outcome="unrelated",
                text=f"We read the paper you named. It covers {sides}, so the assessment of this gap does not change.",
            )
    db.challenges.update_one(
        {"_id": gap_id},
        {"$set": {"projectId": project["_id"], "doi": doi, "state": "done", "outcome": result["text"], "checkedOn": today()}},
        upsert=True,
    )
    return result
