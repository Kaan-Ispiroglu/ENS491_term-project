"""Prior-work check for gaps without a cell (PERSISTENT_CHECK=1): quoted answers, confirmed closers."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from backend.config import Settings, get_settings
from backend.llm.router import get_router, paid_tasks
from backend.pipeline import textcheck, tribunal
from backend.pipeline.base import StageContext
from backend.sources.openalex import get_openalex, set_openalex
from backend.store.mongo import get_db
from backend.tests.fakes import FakeOpenAlex

DIMS = [{"id": "method", "name": "Method", "values": [{"id": "rag", "label": "retrieval augmentation"}]}]
TITLE = "labelled data scarcity"


def paper(wid: str, abstract: str, year: int = 2023, citations: int = 10) -> dict[str, Any]:
    return {
        "id": wid, "doi": f"10.1/{wid.lower()}", "title": f"Paper {wid} on labelled data", "abstract": abstract,
        "year": year, "publicationDate": f"{year}-03-01", "venue": "", "authorList": ["Ann Okafor"], "authors": "Okafor",
        "citations": citations, "openAccess": True, "referencedWorks": [], "type": "article",
    }


def all_relevant(system: str, prompt: str, schema: dict | None) -> dict:
    import re

    return {"results": [{"id": int(i), "relevant": True, "why": "on topic"} for i in re.findall(r"^\[(\d+)\] ", prompt, re.M)]}


@pytest.fixture
def flag_on(monkeypatch, fake_llm):
    monkeypatch.setenv("PERSISTENT_CHECK", "1")
    get_settings.cache_clear()
    fake_llm.overrides.setdefault("screen.batch", all_relevant)
    yield
    get_settings.cache_clear()


def seed(corpus: list[dict[str, Any]], kind: str = "persistent") -> dict[str, Any]:
    db = get_db()
    set_openalex(FakeOpenAlex(corpus))
    project = {
        "_id": "p1", "userId": "u", "topic": "hallucination detection", "goal": "thesis", "window": [2020, 2024],
        "status": "ready", "dims": DIMS, "implausible": [], "createdOn": "2024-01-01", "builtOn": "2024-01-01",
        "coverage": 0.8, "seed": 1, "demo": False, "sinceLastVisit": [],
    }
    db.projects.insert_one(project)
    db.gaps.insert_one({
        "_id": "g2", "projectId": "p1", "id": "g2", "kind": kind, "title": TITLE,
        "claim": "Papers from 2021 to 2023 keep reporting the same limitation: labelled data scarcity.",
        "verdict": "unverified", "detectorScore": 0.7, "feasibility": 0.5, "grounds": ["3 papers state this limitation."],
        "warrant": "w", "question": "q", "study": {"data": "d", "method": "m", "baseline": "b", "metric": "x"},
        "quotes": [{"text": "Labelled data is scarce.", "paper": "Own", "authors": "A", "year": 2021, "section": "Abstract", "span": [0, 24]}],
        "paperIds": ["W100"], "detectedOn": "2024-01-01", "rank": 0.3, "watched": False, "dismissed": None,
    })
    return project


def run_stage(corpus, kind: str = "persistent"):
    project = seed(corpus, kind)
    events: list[tuple[str, dict]] = []

    async def emit(k, d):
        events.append((k, d))

    ctx = StageContext(project=project, db=get_db(), llm=get_router(), openalex=get_openalex(), settings=get_settings(), emit=emit)
    asyncio.run(tribunal.run(ctx))
    return get_db().gaps.find_one({"_id": "g2"}), [d["text"] for k, d in events if k == "log"]


CLOSER = paper("W1", "Hallucination detectors need labelled data. We overcome labelled data scarcity with synthetic labels.", 2023, 40)
OLDER = paper("W4", "We overcome labelled data scarcity for a neighbouring problem.", 2019, 99)
OWN = paper("W100", "We overcome labelled data scarcity in our own earlier work.", 2022, 80)
SIM = paper("W2", "We overcome labelled data scarcity only in simulation.", 2023, 30)
PART = paper("W3", "Our labelled data method partially reduces the scarcity problem.", 2023, 20)
OTHER = paper("W5", "Labelled data scarcity is a known problem for hallucination benchmarks.", 2023, 5)


def test_flags_are_off_by_default(monkeypatch):
    monkeypatch.delenv("PERSISTENT_CHECK", raising=False)
    monkeypatch.delenv("CONTRADICTION_GAPS", raising=False)
    s = Settings()
    assert s.persistent_check is False and s.contradiction_gaps is False


def test_flag_off_leaves_recurring_limitations_unchecked(fake_llm, monkeypatch):
    monkeypatch.delenv("PERSISTENT_CHECK", raising=False)
    get_settings.cache_clear()
    fake_llm.overrides.setdefault("screen.batch", all_relevant)
    gap, _ = run_stage([CLOSER])
    assert gap["verdict"] == "unverified" and "tribunal" not in gap
    assert not any(task.startswith("textcheck.") for task, _ in fake_llm.calls)


def test_confirmed_closer_closes_the_gap(flag_on):
    gap, logs = run_stage([CLOSER, OLDER, OWN, OTHER])
    assert gap["verdict"] == "closed"
    assert gap["pOpenOverride"] == tribunal.P_OPEN_CLOSED
    assert gap["closedBy"]["paper"] == CLOSER["title"] and gap["closedBy"]["year"] == 2023
    # The explanation quotes the paper verbatim.
    quote = gap["closedBy"]["why"].split("“", 1)[1].rstrip("”")
    assert quote in CLOSER["abstract"]
    ids = [c["id"] for c in gap["tribunal"]["candidates"]]
    assert "W4" not in ids, "older than the first report of the limitation"
    assert "W100" not in ids, "one of the gap's own papers"
    assert {c["id"]: c["match"] for c in gap["tribunal"]["candidates"]} == {"W1": "closes", "W5": "none"}
    assert gap["tribunal"]["closingPapers"] == 1
    assert any("already addressed by Okafor (2023)" in t for t in logs)


def test_closer_that_fails_the_second_question_does_not_close(flag_on):
    gap, logs = run_stage([SIM])
    assert gap["verdict"] == "open"
    assert gap["tribunal"]["candidates"][0]["match"] == "none"
    assert any("still open" in t for t in logs)


def test_partly_addressed_gives_a_partial_verdict(flag_on):
    gap, _ = run_stage([PART])
    assert gap["verdict"] == "partial"
    assert gap["rebuttal"]["paper"] == PART["title"]
    assert "closedBy" not in gap and "pOpenOverride" not in gap


def test_answer_without_an_exact_quote_counts_as_no(flag_on, fake_llm):
    def paraphrase(system, prompt, schema):
        return {"papers": [{"n": 1, "answer": "addresses", "quote": "they solved the lack of labels"}]}

    fake_llm.overrides["textcheck.judge"] = paraphrase
    gap, _ = run_stage([CLOSER])
    assert gap["verdict"] == "open"
    assert not any(task == "textcheck.confirm" for task, _ in fake_llm.calls)


def test_conflicting_findings_are_checked_too(flag_on):
    gap, _ = run_stage([CLOSER], kind="contradiction")
    assert gap["verdict"] == "closed"


def test_failed_confirmations_leave_the_gap_unchecked(flag_on, fake_llm):
    def down(system, prompt, schema):
        raise RuntimeError("provider down")

    fake_llm.overrides["textcheck.confirm"] = down
    gap, logs = run_stage([CLOSER])
    assert gap["verdict"] == "unverified" and "tribunal" not in gap
    assert any("stays unchecked" in t for t in logs)


def test_dismissed_gaps_are_skipped(flag_on):
    project = seed([CLOSER])
    get_db().gaps.update_one({"_id": "g2"}, {"$set": {"dismissed": "not relevant"}})
    ctx = StageContext(project=project, db=get_db(), llm=get_router(), openalex=get_openalex(), settings=get_settings(), emit=lambda *a: asyncio.sleep(0))
    assert textcheck.gaps_to_check(ctx) == []


def test_verdict_questions_go_to_the_paid_model(monkeypatch):
    monkeypatch.delenv("LLM_PAID_TASKS", raising=False)
    assert {"recheck.value", "textcheck.confirm", "detect.conflict"} <= paid_tasks()
