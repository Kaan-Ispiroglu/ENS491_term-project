"""OpenAlex client: keyword search (channel A), semantic search (channel B),
lookups by id, and forward citations.

Every response is cached in `source_cache` by URL and parameters, so builds,
tests and backtests are reproducible and cheap to repeat. The API key is sent
when configured; if OpenAlex refuses it (for example before the key is
activated), the client continues without a key and says so in `status()`.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import random
import re
import time
from datetime import date, datetime, timezone
from typing import Any, Literal

import httpx

from backend.config import get_settings
from backend.store.mongo import get_db

log = logging.getLogger(__name__)

BASE = "https://api.openalex.org"
SELECT = (
    "id,doi,title,display_name,publication_year,publication_date,abstract_inverted_index,authorships,"
    "primary_location,cited_by_count,counts_by_year,open_access,referenced_works,type"
)
SearchMode = Literal["keyword", "semantic"]


def invert_abstract(inv: dict[str, list[int]] | None) -> str:
    if not inv:
        return ""
    words: dict[int, str] = {}
    for word, positions in inv.items():
        for pos in positions:
            words[pos] = word
    return " ".join(words[i] for i in sorted(words))


def short_id(openalex_id: str) -> str:
    """'https://openalex.org/W123' -> 'W123'."""
    return openalex_id.rsplit("/", 1)[-1]


def authors_display(names: list[str]) -> str:
    """'Okafor', 'Okafor and Lind', 'Okafor et al.' using surnames, like the web demo data."""
    surnames = [n.split()[-1] for n in names if n.strip()]
    if not surnames:
        return "Unknown"
    if len(surnames) == 1:
        return surnames[0]
    if len(surnames) == 2:
        return f"{surnames[0]} and {surnames[1]}"
    return f"{surnames[0]} et al."


def normalize(work: dict[str, Any]) -> dict[str, Any]:
    """OpenAlex work -> the paper fields the pipeline stores."""
    loc = work.get("primary_location") or {}
    source = loc.get("source") or {}
    names = [a["author"]["display_name"] for a in work.get("authorships") or [] if a.get("author")]
    oa = work.get("open_access") or {}
    return {
        "id": short_id(work["id"]),
        "doi": (work.get("doi") or "").replace("https://doi.org/", ""),
        "title": work.get("title") or work.get("display_name") or "",
        "abstract": invert_abstract(work.get("abstract_inverted_index")),
        "year": work.get("publication_year") or 0,
        "publicationDate": work.get("publication_date") or "",
        "venue": source.get("display_name") or "",
        "authorList": names,
        "authors": authors_display(names),
        "citations": work.get("cited_by_count") or 0,
        "citationsByYear": {
            str(c["year"]): c.get("cited_by_count") or 0 for c in work.get("counts_by_year") or [] if c.get("year")
        },
        "openAccess": bool(oa.get("is_oa")),
        "referencedWorks": [short_id(r) for r in work.get("referenced_works") or []],
        "type": work.get("type") or "",
    }


class OpenAlexError(RuntimeError):
    pass


class OpenAlex:
    def __init__(self, api_key: str | None = None, use_cache: bool = True, concurrency: int = 5):
        self.api_key = get_settings().openalex_api_key if api_key is None else api_key
        self.key_refused = False
        self._refused_at = 0.0
        self.use_cache = use_cache
        self._sem = asyncio.Semaphore(concurrency)
        # Semantic search is rate-limited to about one request at a time.
        self._semantic = asyncio.Lock()
        self._last_semantic = 0.0
        self.requests = 0
        self.cost_usd = 0.0
        self.remaining_usd: float | None = None

    def status(self) -> dict[str, Any]:
        return {
            "apiKey": bool(self.api_key) and not self.key_refused,
            "keyRefused": self.key_refused,
            "requests": self.requests,
            "costUsd": round(self.cost_usd, 4),
            "remainingUsdToday": self.remaining_usd,
        }

    # ── Low level ────────────────────────────────────────────────────────────

    async def get(self, path: str, params: dict[str, Any], *, fresh: bool = False) -> dict[str, Any]:
        """`fresh` skips the cached answer (and replaces it): for questions whose answer changes over
        time, such as "what has been published since the last check"."""
        params = {k: v for k, v in params.items() if v is not None}
        key = hashlib.sha256(json.dumps([path, params], sort_keys=True).encode()).hexdigest()
        cache = get_db().source_cache
        if self.use_cache and not fresh:
            hit = cache.find_one({"_id": key})
            if hit is not None:
                return hit["body"]
        body = await self._fetch(path, params)
        if self.use_cache:
            cache.replace_one(
                {"_id": key},
                {"_id": key, "url": path, "params": params, "body": body, "fetchedAt": datetime.now(timezone.utc)},
                upsert=True,
            )
        return body

    async def _fetch(self, path: str, params: dict[str, Any]) -> dict[str, Any]:
        if "search.semantic" in params:
            async with self._semantic:
                wait = self._last_semantic + 1.1 - time.monotonic()
                if wait > 0:
                    await asyncio.sleep(wait)
                try:
                    return await self._fetch_retrying(path, params)
                finally:
                    self._last_semantic = time.monotonic()
        return await self._fetch_retrying(path, params)

    async def _fetch_retrying(self, path: str, params: dict[str, Any]) -> dict[str, Any]:
        delay = 1.0
        for attempt in range(8):
            send = dict(params)
            if self.key_refused and time.monotonic() - self._refused_at > 300:
                self.key_refused = False  # keys get activated later; try it again
            if self.api_key and not self.key_refused:
                send["api_key"] = self.api_key
            async with self._sem, httpx.AsyncClient(timeout=40) as client:
                try:
                    r = await client.get(f"{BASE}{path}", params=send)
                except httpx.HTTPError as e:
                    log.warning("openalex %s: %s", path, e)
                    await asyncio.sleep(delay)
                    delay = min(delay * 2, 30)
                    continue
            self.requests += 1
            remaining = r.headers.get("x-ratelimit-remaining-usd")
            if remaining is not None:
                try:
                    self.remaining_usd = float(remaining)
                except ValueError:
                    pass
            if r.status_code in (401, 403) and "api_key" in send:
                log.warning("openalex refused the API key (not activated?); continuing without it")
                self.key_refused = True
                self._refused_at = time.monotonic()
                continue
            if r.status_code == 429 and self.remaining_usd is not None and self.remaining_usd <= 0:
                raise OpenAlexError("OpenAlex daily budget used up")
            if r.status_code == 429 or r.status_code >= 500:
                retry = r.headers.get("retry-after")
                await asyncio.sleep(float(retry) if retry and retry.isdigit() else delay + random.random())
                delay = min(delay * 2, 30)
                continue
            if r.status_code >= 400:
                raise OpenAlexError(f"OpenAlex {path} HTTP {r.status_code}: {r.text[:300]}")
            body = r.json()
            cost = (body.get("meta") or {}).get("cost_usd") or 0
            self.cost_usd += cost
            _record_usage("openalex", cost)
            return body
        raise OpenAlexError(f"OpenAlex {path}: gave up after retries")

    # ── Searches ─────────────────────────────────────────────────────────────

    async def search(
        self,
        query: str,
        *,
        mode: SearchMode = "keyword",
        years: tuple[int, int] | None = None,
        until: str | None = None,
        per_page: int = 50,
        page: int = 1,
        sort: str | None = None,
        fresh: bool = False,
    ) -> list[dict[str, Any]]:
        """Search works. `until` (YYYY-MM-DD) restricts to papers published on or before it (backtests).
        `fresh` bypasses the response cache."""
        filters = []
        # OpenAlex's semantic search rejects date filters (HTTP 400) but accepts publication_year, so a
        # cutoff is applied there as a year cap plus a check of each result's date below.
        by_year_only = bool(until) and mode == "semantic"
        if by_year_only:
            last = int(until[:4])
            years = (min(years[0], last), min(years[1], last)) if years else (1900, last)
        if years:
            filters.append(f"publication_year:{years[0]}-{years[1]}")
        if until and not by_year_only:
            filters.append(f"to_publication_date:{until}")
        params: dict[str, Any] = {
            "per-page": per_page,
            "select": SELECT,
            "filter": ",".join(filters) or None,
        }
        if mode == "semantic":
            params["search.semantic"] = query
        else:
            params["search"] = query
            params["page"] = page
            params["sort"] = sort
        body = await self.get("/works", params, fresh=fresh)
        found = [normalize(w) for w in body.get("results") or [] if w.get("id")]
        if by_year_only:
            # An undated paper from the cutoff year could be from after the cutoff, so it is dropped too.
            found = [
                p for p in found
                if (p["publicationDate"] and p["publicationDate"] <= until)
                or (not p["publicationDate"] and p["year"] < int(until[:4]))
            ]
        return found

    @staticmethod
    def _filter(years: tuple[int, int] | None, until: str | None) -> str | None:
        filters = []
        if years:
            filters.append(f"publication_year:{years[0]}-{years[1]}")
        if until:
            filters.append(f"to_publication_date:{until}")
        return ",".join(filters) or None

    @staticmethod
    def _text_filters(query: str | list[str]) -> list[str]:
        """Title-and-abstract filters, one per phrase (OpenAlex ANDs filters).

        Counting on titles and abstracts rather than full text keeps numbers meaningful:
        a narrower phrase ANDed with the topic is always a subset of the topic.
        """
        phrases = [query] if isinstance(query, str) else query
        out = []
        for phrase in phrases:
            clean = " ".join(re.sub(r'[,:|"!]', " ", phrase).split())
            if clean:
                out.append(f"title_and_abstract.search:{clean}")
        return out

    async def count(
        self, query: str | list[str], *, years: tuple[int, int] | None = None, until: str | None = None
    ) -> int:
        """How many works mention every phrase in their title or abstract (one tiny request)."""
        filters = self._text_filters(query) + [f for f in [self._filter(years, until)] if f]
        body = await self.get("/works", {"per-page": 1, "select": "id", "filter": ",".join(filters)})
        return int((body.get("meta") or {}).get("count") or 0)

    async def year_counts(self, query: str | list[str], *, years: tuple[int, int] | None = None) -> dict[str, int]:
        """Works mentioning every phrase in title or abstract, per publication year."""
        filters = self._text_filters(query) + [f for f in [self._filter(years, None)] if f]
        body = await self.get("/works", {"group_by": "publication_year", "filter": ",".join(filters)})
        return {str(g["key"]): int(g["count"]) for g in body.get("group_by") or [] if g.get("key")}

    async def works(self, ids: list[str]) -> list[dict[str, Any]]:
        """Fetch works by OpenAlex id (W...) in batches of 50."""
        out: list[dict[str, Any]] = []
        for i in range(0, len(ids), 50):
            batch = [short_id(x) for x in ids[i : i + 50]]
            body = await self.get(
                "/works", {"filter": "openalex:" + "|".join(batch), "per-page": 50, "select": SELECT}
            )
            out.extend(normalize(w) for w in body.get("results") or [] if w.get("id"))
        return out

    async def by_doi(self, doi: str) -> dict[str, Any] | None:
        doi = doi.strip().removeprefix("https://doi.org/").removeprefix("doi:")
        params = {"filter": f"doi:{doi}", "per-page": 1, "select": SELECT}
        body = await self.get("/works", params)
        if not body.get("results"):  # a cached "not found" must not outlive the paper being indexed
            body = await self.get("/works", params, fresh=True)
        results = body.get("results") or []
        return normalize(results[0]) if results else None

    async def cited_by(
        self, work_id: str, *, per_page: int = 50, until: str | None = None, sort: str = "cited_by_count:desc"
    ) -> list[dict[str, Any]]:
        """Forward citations: works that cite `work_id`."""
        filters = [f"cites:{short_id(work_id)}"]
        if until:
            filters.append(f"to_publication_date:{until}")
        body = await self.get(
            "/works", {"filter": ",".join(filters), "per-page": per_page, "select": SELECT, "sort": sort}
        )
        return [normalize(w) for w in body.get("results") or [] if w.get("id")]


def _record_usage(service: str, cost: float) -> None:
    day = date.today().isoformat()
    get_db().usage.update_one(
        {"_id": f"{service}:{day}"},
        {"$inc": {"calls": 1, "costUsd": cost}, "$set": {"service": service, "day": day}},
        upsert=True,
    )


_client: OpenAlex | None = None


def get_openalex() -> OpenAlex:
    global _client
    if _client is None:
        _client = OpenAlex()
    return _client


def set_openalex(client: OpenAlex) -> None:
    global _client
    _client = client
