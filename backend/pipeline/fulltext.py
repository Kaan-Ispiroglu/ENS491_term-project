"""Full text of open-access papers, for the important papers only (FULL_TEXT=1, off by default).

1. Find a PDF: OpenAlex `best_oa_location.pdf_url` (then `open_access.oa_url` if it is a PDF),
   only when the location's licence is an open licence (Creative Commons or public domain).
2. Download it (size and time limits), extract the text with pypdf, and split it into sections by
   their headings (Introduction, Methods, Results, Limitations, Future work, ...).
3. Cache the result per paper in the `fulltext` collection, including failures, so a paper is
   fetched at most once.

The full text is never shown to a user. Other stages read sections from here and show only short
verbatim quotes with the section they come from.
"""

from __future__ import annotations

import asyncio
import io
import logging
import re
from typing import Any

import httpx

from backend.pipeline.base import now

log = logging.getLogger(__name__)

MAX_PDF_BYTES = 20_000_000
TIMEOUT = 40
OPEN_LICENCE = re.compile(r"^(cc[-_ ]?(by|0|zero)|public[-_ ]?domain|pd)", re.I)
# A heading: an optional number, a known section name, nothing else on the line.
_HEADING = re.compile(
    r"^\s*(?:\d+(?:\.\d+)*\.?|[IVX]+\.)?\s*"
    r"(abstract|introduction|background|related work|methods?|methodology|materials and methods|experiments?|"
    r"experimental setup|results?|evaluation|discussion|limitations?|threats to validity|future work|"
    r"conclusions?(?: and future work)?|acknowledg(?:e)?ments?|references)\s*:?\s*$",
    re.I,
)
STOP_AT = {"references", "acknowledgments", "acknowledgements", "acknowledgment", "acknowledgement"}


def pdf_location(work: dict[str, Any]) -> dict[str, str] | None:
    """{"url", "license"} of an openly licensed PDF from an OpenAlex work, or None."""
    best = work.get("best_oa_location") or {}
    licence = str(best.get("license") or "")
    if not OPEN_LICENCE.match(licence):
        return None
    url = best.get("pdf_url") or ""
    oa_url = (work.get("open_access") or {}).get("oa_url") or ""
    if not url and oa_url.lower().split("?")[0].endswith(".pdf"):
        url = oa_url
    return {"url": url, "license": licence} if url else None


def pdf_text(data: bytes) -> str:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def split_sections(text: str) -> list[dict[str, str]]:
    """Sections by heading, in order; text before the first heading is "Front matter".

    Stops at the references or acknowledgements. Whitespace inside a section is normalised to single
    spaces, so quotes are matched against the same text the sections hold.
    """
    out: list[dict[str, str]] = []
    name, buf = "Front matter", []

    def flush() -> None:
        body = " ".join(" ".join(buf).split())
        if body:
            out.append({"section": name, "text": body})

    for line in text.splitlines():
        m = _HEADING.match(line)
        if m:
            flush()
            heading = m.group(1).strip()
            if heading.lower() in STOP_AT:
                return out
            name, buf = heading[0].upper() + heading[1:].lower(), []
        else:
            buf.append(line)
    flush()
    return out


async def download(url: str, client: httpx.AsyncClient | None = None) -> bytes | None:
    """The PDF's bytes, or None (not a PDF, too large, or the request failed)."""
    own = client is None
    client = client or httpx.AsyncClient(timeout=TIMEOUT, follow_redirects=True)
    try:
        async with client.stream("GET", url) as r:
            if r.status_code != 200:
                return None
            data = bytearray()
            async for chunk in r.aiter_bytes():
                data += chunk
                if len(data) > MAX_PDF_BYTES:
                    return None
        return bytes(data) if bytes(data[:5]) == b"%PDF-" else None
    except httpx.HTTPError as e:
        log.warning("full text download failed for %s: %s", url, e)
        return None
    finally:
        if own:
            await client.aclose()


async def fetch(db: Any, openalex: Any, paper: dict[str, Any], client: httpx.AsyncClient | None = None) -> dict[str, Any]:
    """The cached full-text record of a paper, fetching it once: {"status", "sections"?, "url"?, "license"?}.

    status: "ok", "no-open-pdf" (no openly licensed PDF), "download-failed", "no-text".
    """
    key = f"{paper.get('projectId', '')}:{paper['id']}"
    hit = db.fulltext.find_one({"_id": key})
    if hit:
        return hit
    record: dict[str, Any] = {"_id": key, "paperId": paper["id"], "fetchedAt": now().isoformat()}
    try:
        work = await openalex.get(f"/works/{paper['id']}", {"select": "id,best_oa_location,open_access"})
    except Exception as e:
        log.warning("open-access lookup failed for %s: %s", paper["id"], e)
        return {"_id": key, "status": "lookup-failed"}  # not cached: worth trying again later
    loc = pdf_location(work or {})
    if not loc:
        record["status"] = "no-open-pdf"
    else:
        record.update(url=loc["url"], license=loc["license"])
        data = await download(loc["url"], client)
        if data is None:
            record["status"] = "download-failed"
        else:
            try:
                sections = split_sections(pdf_text(data))
            except Exception as e:
                log.warning("pdf text extraction failed for %s: %s", paper["id"], e)
                sections = []
            record.update(status="ok" if sections else "no-text", sections=sections)
    db.fulltext.replace_one({"_id": key}, record, upsert=True)
    return record


def cached_sections(db: Any, paper: dict[str, Any]) -> list[dict[str, str]]:
    """The full-text sections already cached for a paper, or [] (never fetches)."""
    hit = db.fulltext.find_one({"_id": f"{paper.get('projectId', '')}:{paper['id']}"}, {"status": 1, "sections": 1})
    return list(hit.get("sections") or []) if hit and hit.get("status") == "ok" else []


def important_papers(papers: list[dict[str, Any]], gaps: list[dict[str, Any]], top_n: int) -> list[dict[str, Any]]:
    """The top_n most cited map papers, plus the map papers named as closing or partly closing a gap."""
    by_id = {p["id"]: p for p in papers}
    chosen = [p["id"] for p in sorted(papers, key=lambda p: (-(p.get("citations") or 0), p["id"]))[:top_n]]
    for g in gaps:
        for c in (g.get("tribunal") or {}).get("candidates") or []:
            if c.get("match") in ("closes", "partial") and c.get("id") in by_id:
                chosen.append(c["id"])
    return [by_id[i] for i in dict.fromkeys(chosen)]


CONCURRENCY = 4


async def run(ctx: Any) -> dict[str, int]:
    """Build step (FULL_TEXT=1, at the end of the prior-work check): fetch the important papers' full text.

    Stores the outcome counts on the project as `fullText` and returns them.
    """
    papers = ctx.mapped_papers()
    gaps = list(ctx.db.gaps.find({"projectId": ctx.project_id}, {"tribunal.candidates": 1}))
    chosen = important_papers(papers, gaps, ctx.settings.full_text_top_n)
    sem = asyncio.Semaphore(CONCURRENCY)

    async def one(p: dict[str, Any]) -> str:
        async with sem:
            try:
                return (await fetch(ctx.db, ctx.openalex, p)).get("status", "lookup-failed")
            except Exception:
                log.exception("full text failed for %s", p["id"])
                return "download-failed"

    outcomes = await asyncio.gather(*(one(p) for p in chosen))
    counts = {"important": len(chosen), **{k: outcomes.count(k) for k in ("ok", "no-open-pdf", "download-failed", "no-text", "lookup-failed")}}
    ctx.update_project(fullText=counts)
    await ctx.log(
        f"Read the full text of {counts['ok']} of {counts['important']} important papers; "
        f"{counts['no-open-pdf']} had no openly licensed PDF and "
        f"{counts['download-failed'] + counts['no-text'] + counts['lookup-failed']} could not be read"
    )
    await ctx.count()  # the stage's last event stays the counters, as without this step
    return counts
