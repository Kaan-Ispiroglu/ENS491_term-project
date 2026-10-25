"""Semantic Scholar client: an optional third paper source.

Mirrors `openalex.py` (cache in `source_cache`, normalised fields, backoff on
429). Anonymous calls are rate-limited to the point of uselessness, so without
SEMANTIC_SCHOLAR_API_KEY the client returns nothing and logs once.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from datetime import datetime, timezone
from typing import Any

import httpx

from backend.config import get_settings
from backend.sources.openalex import authors_display
from backend.store.mongo import get_db

log = logging.getLogger(__name__)

BASE = "https://api.semanticscholar.org/graph/v1"
FIELDS = (
    "paperId,externalIds,title,abstract,year,publicationDate,venue,authors,"
    "citationCount,isOpenAccess,publicationTypes"
)


class SemanticScholarError(RuntimeError):
    pass


def normalize(paper: dict[str, Any]) -> dict[str, Any]:
    """Semantic Scholar paper -> the paper fields the pipeline stores (see openalex.normalize)."""
    names = [a["name"] for a in paper.get("authors") or [] if a.get("name")]
    types = paper.get("publicationTypes") or []
    return {
        "id": f"S2:{paper['paperId']}",
        "doi": (paper.get("externalIds") or {}).get("DOI") or "",
        "title": paper.get("title") or "",
        "abstract": paper.get("abstract") or "",
        "year": paper.get("year") or 0,
        "publicationDate": paper.get("publicationDate") or "",
        "venue": paper.get("venue") or "",
        "authorList": names,
        "authors": authors_display(names),
        "citations": paper.get("citationCount") or 0,
        "openAccess": bool(paper.get("isOpenAccess")),
        # Semantic Scholar does not expose reference lists in search results.
        "referencedWorks": [],
        "type": types[0].lower().replace(" ", "-") if types else "",
    }


class SemanticScholar:
    def __init__(self, api_key: str | None = None, use_cache: bool = True, concurrency: int = 1):
        self.api_key = get_settings().semantic_scholar_api_key if api_key is None else api_key
        self.use_cache = use_cache
        self._sem = asyncio.Semaphore(concurrency)
        self.requests = 0
        self._warned = False

    def status(self) -> dict[str, Any]:
        return {"apiKey": bool(self.api_key), "requests": self.requests}

    def _no_key(self) -> bool:
        if self.api_key:
            return False
        if not self._warned:
            log.warning("Semantic Scholar is disabled: no SEMANTIC_SCHOLAR_API_KEY (anonymous calls get HTTP 429)")
            self._warned = True
        return True

    async def get(self, path: str, params: dict[str, Any]) -> dict[str, Any] | None:
        """Cached GET. Returns None for HTTP 404 (not cached)."""
        params = {k: v for k, v in params.items() if v is not None}
        key = hashlib.sha256(json.dumps([path, params], sort_keys=True).encode()).hexdigest()
        cache = get_db().source_cache
        if self.use_cache:
            hit = cache.find_one({"_id": key})
            if hit is not None:
                return hit["body"]
        body = await self._fetch(path, params)
        if body is not None and self.use_cache:
            cache.replace_one(
                {"_id": key},
                {"_id": key, "url": path, "params": params, "body": body, "fetchedAt": datetime.now(timezone.utc)},
                upsert=True,
            )
        return body

    async def _fetch(self, path: str, params: dict[str, Any], json_body: Any = None) -> Any:
        headers = {"x-api-key": self.api_key} if self.api_key else {}
        delay = 1.0
        for _ in range(5):
            async with self._sem, httpx.AsyncClient(timeout=40) as client:
                try:
                    if json_body is None:
                        r = await client.get(f"{BASE}{path}", params=params, headers=headers)
                    else:
                        r = await client.post(f"{BASE}{path}", params=params, json=json_body, headers=headers)
                except httpx.HTTPError as e:
                    log.warning("semantic scholar %s: %s", path, e)
                    await asyncio.sleep(delay)
                    delay *= 2
                    continue
            self.requests += 1
            if r.status_code == 404:
                return None
            if r.status_code == 429 or r.status_code >= 500:
                await asyncio.sleep(float(r.headers.get("retry-after", delay)))
                delay *= 2
                continue
            if r.status_code >= 400:
                raise SemanticScholarError(f"Semantic Scholar {path} HTTP {r.status_code}: {r.text[:300]}")
            return r.json()
        raise SemanticScholarError(f"Semantic Scholar {path}: gave up after retries")

    async def search(
        self, query: str, years: tuple[int, int] | None = None, limit: int = 50
    ) -> list[dict[str, Any]]:
        if self._no_key():
            return []
        params = {
            "query": query,
            "limit": min(limit, 100),
            "fields": FIELDS,
            "year": f"{years[0]}-{years[1]}" if years else None,
        }
        body = await self.get("/paper/search", params)
        return [normalize(p) for p in (body or {}).get("data") or [] if p.get("paperId")]

    async def abstracts(self, dois: list[str]) -> dict[str, str]:
        """Abstracts by DOI through the batch endpoint (500 ids per call). Keys are lower-cased DOIs;
        papers Semantic Scholar does not know, or knows without an abstract, are left out.
        A failed call is logged and skipped: this is a best-effort fill, never a reason to stop a build."""
        if not dois or self._no_key():
            return {}
        out: dict[str, str] = {}
        for i in range(0, len(dois), 500):
            chunk = [d.strip().removeprefix("https://doi.org/").removeprefix("doi:") for d in dois[i : i + 500]]
            ids = [f"DOI:{d}" for d in chunk]
            key = hashlib.sha256(json.dumps(["/paper/batch", ids], sort_keys=True).encode()).hexdigest()
            cache = get_db().source_cache
            hit = cache.find_one({"_id": key}) if self.use_cache else None
            try:
                body = hit["body"]["rows"] if hit is not None else await self._fetch(
                    "/paper/batch", {"fields": "abstract,externalIds"}, json_body={"ids": ids}
                )
            except SemanticScholarError as e:
                log.warning("semantic scholar batch skipped: %s", e)
                continue
            if hit is None and self.use_cache and isinstance(body, list):
                cache.replace_one(
                    {"_id": key},
                    {
                        "_id": key,
                        "url": "/paper/batch",
                        "params": {"n": len(ids)},
                        "body": {"rows": body},
                        "fetchedAt": datetime.now(timezone.utc),
                    },
                    upsert=True,
                )
            for doi, row in zip(chunk, body if isinstance(body, list) else []):
                text = " ".join(((row or {}).get("abstract") or "").split())
                if text:
                    out[doi.lower()] = text
        return out

    async def paper(self, doi_or_id: str) -> dict[str, Any] | None:
        """Look up one paper by DOI (with or without 'doi:' / URL prefix) or Semantic Scholar id."""
        if self._no_key():
            return None
        ident = doi_or_id.strip().removeprefix("https://doi.org/").removeprefix("doi:")
        if ident.startswith("10."):
            ident = f"DOI:{ident}"
        body = await self.get(f"/paper/{ident}", {"fields": FIELDS})
        return normalize(body) if body and body.get("paperId") else None


_client: SemanticScholar | None = None


def get_semantic_scholar() -> SemanticScholar:
    global _client
    if _client is None:
        _client = SemanticScholar()
    return _client


def set_semantic_scholar(client: SemanticScholar) -> None:
    global _client
    _client = client
