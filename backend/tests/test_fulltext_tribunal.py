"""Prior-work check reading full text (FULL_TEXT=1) when only partly-closing papers were found."""

from __future__ import annotations

import pytest

from backend.config import get_settings
from backend.pipeline import fulltext, tribunal
from backend.tests.test_tribunal import ABS_PARTIAL, paper, patch_extract, run_stage  # noqa: F401 (fixture)

BODY = [{"section": "Methods", "text": "We apply retrieval augmentation to summarization of long reports."}]


@pytest.fixture
def full_text_on(monkeypatch):
    monkeypatch.setenv("FULL_TEXT", "1")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def fake_fetch(sections, status="ok"):
    async def fetch(db, oa, p, client=None):
        fake_fetch.calls.append(p["id"])
        return {"status": status, "sections": sections}

    fake_fetch.calls = []
    return fetch


def test_full_text_closes_a_partly_open_gap(full_text_on, patch_extract, monkeypatch):
    monkeypatch.setattr(fulltext, "fetch", fake_fetch(BODY))
    gap, events = run_stage([paper("W2", "Retrieval for summaries", ABS_PARTIAL)], {"W2": {"method": "rag"}}, patch_extract)
    assert gap["verdict"] == "closed"
    assert gap["closedBy"]["paper"] == "Retrieval for summaries"
    assert "open-access full text" in gap["closedBy"]["why"]
    assert gap["tribunal"]["fullText"] == {"read": 1, "closedBy": "W2"}


def test_full_text_without_the_missing_value_stays_partial(full_text_on, patch_extract, monkeypatch):
    other = [{"section": "Results", "text": "Retrieval augmentation for summarization-style outputs only, as before."}]
    monkeypatch.setattr(fulltext, "fetch", fake_fetch(other))
    gap, _ = run_stage([paper("W2", "Retrieval for summaries", ABS_PARTIAL)], {"W2": {"method": "rag"}}, patch_extract)
    assert gap["verdict"] == "partial"
    assert gap["tribunal"]["fullText"] == {"read": 1, "closedBy": None}


def test_no_open_pdf_changes_nothing(full_text_on, patch_extract, monkeypatch):
    monkeypatch.setattr(fulltext, "fetch", fake_fetch([], status="no-open-pdf"))
    gap, _ = run_stage([paper("W2", "Retrieval for summaries", ABS_PARTIAL)], {"W2": {"method": "rag"}}, patch_extract)
    assert gap["verdict"] == "partial" and gap["tribunal"]["fullText"]["read"] == 0


def test_flag_off_never_reads_full_text(patch_extract, monkeypatch):
    monkeypatch.delenv("FULL_TEXT", raising=False)
    get_settings.cache_clear()
    fetch = fake_fetch(BODY)
    monkeypatch.setattr(fulltext, "fetch", fetch)
    gap, _ = run_stage([paper("W2", "Retrieval for summaries", ABS_PARTIAL)], {"W2": {"method": "rag"}}, patch_extract)
    assert gap["verdict"] == "partial" and "fullText" not in gap["tribunal"] and fake_fetch.calls == []


def test_body_is_cut_at_the_limit():
    body = tribunal.full_text_body([{"section": "A", "text": "x" * 50}, {"section": "B", "text": "y" * 50}], limit=60)
    assert len(body) <= 61 and body.startswith("A. x")
