"""Crossref client: abstracts for papers that OpenAlex returns without one.

Many publishers deposit abstracts with Crossref but not with OpenAlex. The
abstract comes back as JATS XML in `message.abstract`; `jats_to_text` turns it
into the plain text that is stored and quoted. Responses are cached in
`source_cache` like the other clients. CROSSREF_MAILTO opts into Crossref's
polite pool (faster, more stable).
"""

from __future__ import annotations

import asyncio
import hashlib
import html
import logging
import os
import re
from datetime import datetime, timezone
from typing import Any
from urllib.parse import quote

import httpx

from backend.store.mongo import get_db

log = logging.getLogger(__name__)

BASE = "https://api.crossref.org/works"
_BLOCK_TAGS = re.compile(r"</?(?:jats:)?(?:p|title|sec|list|list-item|br|abstract|caption)\b[^>]*>", re.I)
_HEADING = re.compile(r"<(?:jats:)?title\b[^>]*>\s*abstract\s*:?\s*</(?:jats:)?title>", re.I)
_TAG = re.compile(r"<[^>]+>")
_LEAD = re.compile(r"^\s*abstract\s*(?:[:.\-\u2013\u2014]|\n)\s*", re.I)


class CrossrefError(RuntimeError):
    pass


def jats_to_text(jats: str | None) -> str:
    """JATS XML abstract -> plain text: tags dropped, entities decoded, whitespace collapsed,
    leading "Abstract" heading removed. Inline tags (italic, sub) join without a gap."""
    if not jats:
        return ""
    text = _HEADING.sub(" ", jats)
    text = _BLOCK_TAGS.sub("\n", text)
    text = _LEAD.sub("", html.unescape(_TAG.sub("", text)))
    return " ".join(text.split())


class Crossref:
    def __init__(self, mailto: str | None = None, use_cache: bool = True, concurrency: int = 5):
        self.mailto = (os.environ.get("CROSSREF_MAILTO", "") if mailto is None else mailto).strip()
        self.use_cache = use_cache
        self._sem = asyncio.Semaphore(concurrency)
        self.requests = 0

    async def abstract(self, doi: str) -> str:
        """Plain-text abstract for a DOI, or "" when Crossref has none. Raises CrossrefError on failure."""
        doi = doi.strip().removeprefix("https://doi.org/").removeprefix("doi:")
        if not doi:
            return ""
        key = hashlib.sha256(f"crossref:{doi.lower()}".encode()).hexdigest()
        cache = get_db().source_cache
        if self.use_cache:
            hit = cache.find_one({"_id": key})
            if hit is not None:
                return jats_to_text(hit["body"].get("abstract"))
        raw = await self._fetch(doi)
        if self.use_cache:
            cache.replace_one(
                {"_id": key},
                {
                    "_id": key,
                    "url": f"{BASE}/{doi}",
                    "params": {},
                    "body": {"abstract": raw},
                    "fetchedAt": datetime.now(timezone.utc),
                },
                upsert=True,
            )
        return jats_to_text(raw)

    async def _fetch(self, doi: str) -> str | None:
        params = {"mailto": self.mailto} if self.mailto else {}
        headers = {"User-Agent": f"ResearchLens/1.0 (mailto:{self.mailto})" if self.mailto else "ResearchLens/1.0"}
        delay = 1.0
        for _ in range(5):
            async with self._sem, httpx.AsyncClient(timeout=30) as client:
                try:
                    r = await client.get(f"{BASE}/{quote(doi, safe='/()')}", params=params, headers=headers)
                except httpx.HTTPError as e:
                    log.warning("crossref %s: %s", doi, e)
                    await asyncio.sleep(delay)
                    delay = min(delay * 2, 20)
                    continue
            self.requests += 1
            if r.status_code == 404:
                return None
            if r.status_code == 429 or r.status_code >= 500:
                retry = r.headers.get("retry-after")
                await asyncio.sleep(float(retry) if retry and retry.isdigit() else delay)
                delay = min(delay * 2, 20)
                continue
            if r.status_code >= 400:
                raise CrossrefError(f"Crossref HTTP {r.status_code} for {doi}")
            message: dict[str, Any] = (r.json() or {}).get("message") or {}
            return message.get("abstract")
        raise CrossrefError(f"Crossref {doi}: gave up after retries")


_client: Crossref | None = None


def get_crossref() -> Crossref:
    global _client
    if _client is None:
        _client = Crossref()
    return _client


def set_crossref(client: Crossref) -> None:
    global _client
    _client = client
