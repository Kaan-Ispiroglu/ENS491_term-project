from __future__ import annotations

from datetime import date

from fastapi import APIRouter

from backend.config import get_settings
from backend.llm.router import get_router
from backend.sources.openalex import get_openalex
from backend.store.mongo import get_db, ping

router = APIRouter()


@router.get("/api/health")
def health() -> dict:
    db = get_db()
    usage = {u["service"]: {"calls": u.get("calls", 0), "costUsd": round(u.get("costUsd", 0), 4)}
             for u in db.usage.find({"day": date.today().isoformat()})}
    llm = get_router()
    mongo = ping(db)
    return {
        "ok": mongo["ok"] and bool(llm.providers),
        "mongo": mongo,
        "llm": {"providers": llm.status(), "calls": llm.calls, "cacheHits": llm.cache_hits},
        "openalex": get_openalex().status(),
        "semanticScholar": {"apiKey": bool(get_settings().semantic_scholar_api_key)},
        "auth": {"enabled": bool(get_settings().auth_jwks_url)},
        "usageToday": usage,
    }
