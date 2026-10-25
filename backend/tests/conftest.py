import os

# Before any backend import reads settings: no network, no real keys, small builds.
for key in list(os.environ):
    if key.endswith("_API_KEY") or key in {"MONGODB_URI", "AUTH_JWKS_URL"}:
        os.environ[key] = ""
os.environ.update({"SCHEDULER": "0", "TARGET_PAPERS": "120", "MAX_SUBQUERIES": "6", "TRIBUNAL_TOP_K": "4", "LLM_MAX_WAIT": "3"})

import mongomock  # noqa: E402
import pytest  # noqa: E402

from backend.llm.router import LLMRouter, set_router  # noqa: E402
from backend.sources.openalex import set_openalex  # noqa: E402
from backend.store import mongo  # noqa: E402
from backend.tests.fakes import FakeOpenAlex, FakeProvider  # noqa: E402


@pytest.fixture(autouse=True)
def db(tmp_path, monkeypatch):
    """A fresh in-memory database per test; snapshots go to a temp dir."""
    monkeypatch.setenv("STORE_SNAPSHOT", str(tmp_path / "store.json"))
    from backend.config import get_settings

    get_settings.cache_clear()
    database = mongomock.MongoClient().db
    mongo.use_db(database)
    yield database
    get_settings.cache_clear()


@pytest.fixture(autouse=True)
def fake_llm():
    provider = FakeProvider()
    set_router(LLMRouter([provider]))
    return provider


@pytest.fixture(autouse=True)
def fake_openalex():
    client = FakeOpenAlex()
    set_openalex(client)
    return client


@pytest.fixture(autouse=True)
def offline_crossref():
    """Abstract fill must never reach the real Crossref from a test."""
    from backend.sources.crossref import Crossref, set_crossref

    class NoCrossref(Crossref):
        async def abstract(self, doi):  # noqa: ARG002 - same signature as the real client
            return None

    client = NoCrossref()
    set_crossref(client)
    return client
