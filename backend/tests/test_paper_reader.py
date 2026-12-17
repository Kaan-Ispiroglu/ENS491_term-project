"""Reading one paper in the assistant (PAPER_READING=1): passages as numbered sources, quotes verbatim."""

from __future__ import annotations

import re

import pytest

from backend.config import Settings, get_settings
from backend.pipeline import paper_reader
from backend.pipeline.assistant_context import build_context
from backend.tests.test_assistant import ask, seed

ABSTRACT = (
    "Large language models produce fluent but unsupported answers. We propose a retrieval check that compares each "
    "answer with the retrieved evidence. On three QA benchmarks the check finds 71% of hallucinated answers. "
    "It misses errors in long-form summaries. Our experiments cover only English. "
    "Future work should test the check in dialogue."
)


@pytest.fixture
def reading(monkeypatch):
    monkeypatch.setenv("PAPER_READING", "1")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def with_abstract(db, wid: str = "w1", abstract: str = ABSTRACT):
    seed(db)
    db.papers.update_one({"_id": f"p1:{wid}"}, {"$set": {"abstract": abstract}})


# ── Passages ─────────────────────────────────────────────────────────────────


def test_passages_are_exact_substrings_in_order():
    ps = paper_reader.split_passages("Abstract", ABSTRACT)
    assert len(ps) == 2 and [p.n for p in ps] == [1, 2]
    pos = 0
    for p in ps:
        i = ABSTRACT.index(p.text, pos)
        assert i >= pos
        pos = i + len(p.text)
    assert " ".join(p.text for p in ps) == ABSTRACT


def test_long_sentence_is_its_own_passage():
    long = "A" + "b" * 800 + ". Short one. Another one."
    ps = paper_reader.split_passages("Abstract", long)
    assert ps[0].text == "A" + "b" * 800 + "." and ps[1].text == "Short one. Another one."


def test_no_abstract_means_nothing_to_read():
    assert paper_reader.paper_sections({"abstract": "  "}) == []
    assert paper_reader.select_passages({"title": "T"}, "anything") == []


def test_selection_keeps_the_relevant_passages_in_reading_order(monkeypatch):
    text = " ".join(f"Sentence about topic{i}." for i in range(30))
    monkeypatch.setattr(paper_reader, "SENTENCES_PER_PASSAGE", 1)
    ps = paper_reader.select_passages({"abstract": text}, "what about topic7 and topic21", limit=3)
    assert len(ps) == 3
    assert {"Sentence about topic7.", "Sentence about topic21."} <= {p.text for p in ps}
    assert [p.n for p in ps] == sorted(p.n for p in ps)


# ── Context ──────────────────────────────────────────────────────────────────


def test_context_lists_each_passage_as_a_source(db):
    with_abstract(db)
    paper = db.papers.find_one({"_id": "p1:w1"})
    ctx = build_context(db, "dev", "What does it miss?", "p1", None, paper)
    assert "PAPER OPEN FOR READING" in ctx.text and ctx.paper is paper
    labels = [s["label"] for s in ctx.sources]
    assert any(lab.endswith("Abstract, passage 1.") for lab in labels)
    assert any(lab.endswith("Abstract, passage 2.") for lab in labels)


def test_context_without_a_paper_is_unchanged(db):
    seed(db)
    before = build_context(db, "dev", "What is studied?", "p1")
    assert "PAPER OPEN FOR READING" not in before.text and before.paper is None


# ── API ──────────────────────────────────────────────────────────────────────


def test_flag_is_off_by_default(monkeypatch):
    monkeypatch.delenv("PAPER_READING", raising=False)
    assert Settings().paper_reading is False


def test_reply_cites_and_quotes_the_open_paper(db, reading, fake_llm):
    with_abstract(db)
    r = ask(db, "What does this paper miss?", projectId="p1", paperId="w1")
    assert r.status_code == 200
    d = r.json()
    quoted = re.search(r"“(.*?)”", d["text"]).group(1)
    assert quoted in ABSTRACT, "the quote survived the verbatim check"
    assert any("Abstract, passage" in s["label"] for s in d["sources"])
    assert d["suggestions"]
    prompt = next(p for t, p in fake_llm.calls if t == "assistant.answer")
    assert "PAPER OPEN FOR READING" in prompt


def test_no_paper_section_without_a_paper_id(db, reading, fake_llm):
    seed(db)
    ask(db, "What is studied?", projectId="p1")
    prompt = next(p for t, p in fake_llm.calls if t == "assistant.answer")
    assert "PAPER OPEN FOR READING" not in prompt


def test_unknown_paper_is_404(db, reading):
    seed(db)
    assert ask(db, "hi", projectId="p1", paperId="nope").status_code == 404


def test_paper_of_another_users_map_is_404(db, reading):
    seed(db)
    db.papers.insert_one({"_id": "p2:w9", "projectId": "p2", "id": "w9", "title": "Hidden", "relevant": True, "abstract": ABSTRACT})
    assert ask(db, "hi", projectId="p2", paperId="w9").status_code == 404


def test_flag_off_answers_from_the_map_and_says_so(db, fake_llm, monkeypatch):
    monkeypatch.delenv("PAPER_READING", raising=False)
    get_settings.cache_clear()
    with_abstract(db)
    d = ask(db, "What does this paper miss?", projectId="p1", paperId="w1").json()
    assert d["text"].startswith("Reading a single paper is turned off")
    assert not any("passage" in s["label"] for s in d.get("sources", []))
    assert all("PAPER OPEN FOR READING" not in p for t, p in fake_llm.calls)
