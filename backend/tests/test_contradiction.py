"""Conflicting-finding gaps (CONTRADICTION_GAPS=1): both sides quoted verbatim, the pair confirmed."""

from __future__ import annotations

import asyncio

import pytest

from backend.config import get_settings
from backend.pipeline import contradict, detect
from backend.tests.test_detect import make_ctx, make_papers

PRO = "Self-consistency improves hallucination detection on QA benchmarks."
PRO2 = "Self-consistency improves hallucination detection for short answers."
CON = "Self-consistency does not improve hallucination detection on long answers."
CON_DIALOGUE = "Self-consistency does not improve hallucination detection in dialogue."


def with_claims(claims: dict[int, list[str]], cite: dict[int, int] | None = None):
    """make_papers() with the given findings added to paper i's abstract (and to its claims)."""
    papers = make_papers()
    for i, texts in claims.items():
        p = papers[i]
        p["abstract"] += " " + " ".join(texts)
        p["claims"] = [{"text": t, "span": []} for t in texts]
        p["citations"] = (cite or {}).get(i, 10)
    return papers


def conflicts(db):
    return list(db.gaps.find({"projectId": "p1", "kind": "contradiction"}))


@pytest.fixture
def flag_on(monkeypatch):
    monkeypatch.setenv("CONTRADICTION_GAPS", "1")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_flag_off_finds_no_conflicts(db, fake_llm, monkeypatch):
    monkeypatch.delenv("CONTRADICTION_GAPS", raising=False)
    get_settings.cache_clear()
    events = []
    ctx = make_ctx(db, with_claims({0: [PRO], 1: [PRO2], 2: [CON]}), events)
    asyncio.run(detect.run(ctx))
    assert conflicts(db) == []
    assert not any(task.startswith(("detect.contradictions", "detect.conflict")) for task, _ in fake_llm.calls)
    assert any(d["text"].startswith("Found ") and "conflicting" not in d["text"] for t, d in events if t == "log")


def test_opposite_findings_make_a_gap_with_quotes_from_both_sides(db, flag_on):
    events = []
    papers = with_claims({0: [PRO], 1: [PRO2], 2: [CON]}, cite={0: 50, 1: 5, 2: 30})
    ctx = make_ctx(db, papers, events)
    asyncio.run(detect.run(ctx))
    (gap,) = conflicts(db)
    assert gap["title"] == "Self-consistency improves hallucination detection"
    assert gap["claim"].startswith("Papers disagree on whether self-consistency improves hallucination detection: 2 papers")
    assert gap["paperIds"] == sorted([papers[0]["id"], papers[1]["id"], papers[2]["id"]])
    texts = [q["text"] for q in gap["quotes"]]
    assert texts == [PRO, PRO2, CON], "supporting side first, most cited first"
    by_title = {p["title"]: p for p in papers}
    for q in gap["quotes"]:
        source = by_title[q["paper"]]["title"] + "\n" + by_title[q["paper"]]["abstract"]
        assert source[q["span"][0] : q["span"][1]] == q["text"] and q["section"] == "Abstract"
    assert 0 <= gap["detectorScore"] <= 1 and gap["verdict"] == "unverified"
    assert any("1 conflicting finding" in d["text"] for t, d in events if t == "log")


def test_too_few_papers_is_not_a_conflict(db, flag_on):
    asyncio.run(detect.run(make_ctx(db, with_claims({0: [PRO], 2: [CON]}))))
    assert conflicts(db) == []


def test_pair_that_is_not_confirmed_is_dropped(db, flag_on, fake_llm):
    asyncio.run(detect.run(make_ctx(db, with_claims({0: [PRO], 1: [PRO2], 2: [CON_DIALOGUE]}))))
    assert conflicts(db) == []
    assert any(task == "detect.conflict" for task, _ in fake_llm.calls)


def test_paper_on_both_sides_counts_for_neither(db, flag_on):
    papers = with_claims({0: [PRO], 1: [PRO2], 2: [CON], 3: [PRO, CON]})
    asyncio.run(detect.run(make_ctx(db, papers)))
    (gap,) = conflicts(db)
    assert papers[3]["id"] not in gap["paperIds"] and len(gap["paperIds"]) == 3


def test_finding_not_in_the_abstract_is_ignored(db, flag_on):
    papers = with_claims({0: [PRO], 1: [PRO2]})
    papers[2]["claims"] = [{"text": CON, "span": []}]  # never added to the abstract
    asyncio.run(detect.run(make_ctx(db, papers)))
    assert conflicts(db) == []


def test_grouping_failure_finds_nothing_and_does_not_stop_the_stage(db, flag_on, fake_llm):
    def down(system, prompt, schema):
        raise RuntimeError("provider down")

    fake_llm.overrides["detect.contradictions"] = down
    asyncio.run(detect.run(make_ctx(db, with_claims({0: [PRO], 1: [PRO2], 2: [CON]}))))
    assert conflicts(db) == []
    assert db.gaps.count_documents({"projectId": "p1", "kind": "empty-cell"}) > 0


def test_score_rewards_balance():
    ctx = type("C", (), {"dims": [], "project_id": "p1"})()
    p = lambda i, y: ({"id": f"W{i}", "year": y, "title": "t"}, {"text": "x" * 20, "span": (2, 22)})  # noqa: E731
    even = contradict.contradiction_gap(ctx, {"proposition": "X helps", "supports": [p(1, 2020), p(2, 2021)], "contradicts": [p(3, 2022), p(4, 2023)]})
    skew = contradict.contradiction_gap(ctx, {"proposition": "X helps", "supports": [p(1, 2020), p(2, 2021), p(5, 2022)], "contradicts": [p(3, 2023)]})
    assert even["detectorScore"] > skew["detectorScore"]
