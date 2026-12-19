"""Settings read once from the environment (.env in development)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def _env(name: str, default: str = "") -> str:
    value = os.environ.get(name, default).strip()
    # Placeholders copied from examples count as unset.
    return "" if value.startswith("your_") else value


def _float(name: str, default: float) -> float:
    try:
        return float(_env(name) or default)
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    mongodb_uri: str = field(default_factory=lambda: _env("MONGODB_URI"))
    mongodb_db: str = field(default_factory=lambda: _env("MONGODB_DB", "researchlens"))
    # Where the in-memory store is snapshotted when no MONGODB_URI is set.
    snapshot_path: Path = field(default_factory=lambda: Path(_env("STORE_SNAPSHOT", str(ROOT / "data" / "store.json"))))

    openalex_api_key: str = field(default_factory=lambda: _env("OPENALEX_API_KEY"))
    semantic_scholar_api_key: str = field(default_factory=lambda: _env("SEMANTIC_SCHOLAR_API_KEY"))

    auth_jwks_url: str = field(default_factory=lambda: _env("AUTH_JWKS_URL"))
    auth_audience: str = field(default_factory=lambda: _env("AUTH_AUDIENCE"))
    auth_issuer: str = field(default_factory=lambda: _env("AUTH_ISSUER"))

    web_origin: str = field(default_factory=lambda: _env("WEB_ORIGIN", "http://localhost:5173"))

    # Pipeline sizes (PLAN.md §3). Smaller values make test builds fast.
    target_papers: int = field(default_factory=lambda: int(_float("TARGET_PAPERS", 600)))
    max_subqueries: int = field(default_factory=lambda: int(_float("MAX_SUBQUERIES", 12)))
    tribunal_top_k: int = field(default_factory=lambda: int(_float("TRIBUNAL_TOP_K", 10)))
    # Extraction accuracy r before a gold set exists (design doc default).
    default_extraction_accuracy: float = field(default_factory=lambda: _float("EXTRACTION_ACCURACY", 0.85))

    # Supervisor-feedback features (docs/DRAFT_FINAL_RESULTS.md), off by default.
    # PERSISTENT_CHECK=1: recurring-limitation and conflicting-finding gaps also get a prior-work check.
    persistent_check: bool = field(default_factory=lambda: _env("PERSISTENT_CHECK", "0") == "1")
    # CONTRADICTION_GAPS=1: detect gaps from papers whose stated findings conflict.
    contradiction_gaps: bool = field(default_factory=lambda: _env("CONTRADICTION_GAPS", "0") == "1")
    # PAPER_READING=1: the assistant can open one paper and answer from its text (pipeline/paper_reader.py).
    paper_reading: bool = field(default_factory=lambda: _env("PAPER_READING", "0") == "1")
    # FULL_TEXT=1: read the open-access PDF of the important papers (pipeline/fulltext.py).
    # FUTURE_WORK_GAPS=1: group future-work suggestions apart from limitations ("suggested but not reported done").
    future_work_gaps: bool = field(default_factory=lambda: _env("FUTURE_WORK_GAPS", "0") == "1")
    full_text: bool = field(default_factory=lambda: _env("FULL_TEXT", "0") == "1")
    # How many of the most cited map papers count as important for full text.
    full_text_top_n: int = field(default_factory=lambda: int(_float("FULL_TEXT_TOP_N", 20)))

    # Disable the nightly watch job (tests, one-off scripts).
    scheduler_enabled: bool = field(default_factory=lambda: _env("SCHEDULER", "1") != "0")


@lru_cache
def get_settings() -> Settings:
    return Settings()
