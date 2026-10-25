"""API models: dump() uses the camelCase names of web/src/data/types.ts and omits unset fields."""

from __future__ import annotations

from backend.store.models import Confidence, Gap, PriorWork, Quote, StudySketch, dump


def _gap(**extra) -> Gap:
    return Gap(
        id="g1",
        kind="empty-cell",
        title="Unstudied pairing",
        claim="No paper combines retrieval with citation checking.",
        verdict="open",
        detector_score=0.7,
        feasibility=0.5,
        grounds=["W1"],
        warrant="Both facets appear in the map, the pair does not.",
        quotes=[],
        question="Does retrieval reduce invented references?",
        study=StudySketch(data="ref list", method="RAG", baseline="plain LLM", metric="precision"),
        detected_on="2026-10-25",
        **extra,
    )


def test_unset_optional_fields_are_omitted():
    out = dump(_gap())

    for key in ("cell", "confidence", "pOpenOverride", "rebuttal", "closedBy"):
        assert key not in out
    assert out["detectorScore"] == 0.7
    assert out["detectedOn"] == "2026-10-25"
    assert out["study"] == {"data": "ref list", "method": "RAG", "baseline": "plain LLM", "metric": "precision"}


def test_optional_fields_use_web_names():
    gap = _gap(
        cell={"method": "rag", "task": "citation-check"},
        confidence=Confidence(prior=0.2, coverage=0.8, extraction=0.85, papers_checked=40),
        p_open_override=0.12,
        rebuttal=PriorWork(paper="W9", authors="Lin", year=2023, why="Same pairing"),
        closed_by=PriorWork(paper="W9", authors="Lin", year=2023, why="Same pairing"),
    )
    out = dump(gap)

    assert out["cell"] == {"method": "rag", "task": "citation-check"}
    assert out["confidence"] == {"prior": 0.2, "coverage": 0.8, "extraction": 0.85, "papersChecked": 40}
    assert out["pOpenOverride"] == 0.12
    assert out["closedBy"]["why"] == "Same pairing"
    assert "p_open_override" not in out and "papers_checked" not in out["confidence"]


def test_quote_span_serialises_as_list():
    quote = Quote(text="invent citations", paper="W1", authors="Lovelace", year=2024, section="abstract", span=(3, 19))
    assert dump(quote) == {
        "text": "invent citations",
        "paper": "W1",
        "authors": "Lovelace",
        "year": 2024,
        "section": "abstract",
        "span": [3, 19],
    }


def test_camel_case_input_is_accepted():
    gap = Gap.model_validate(dump(_gap(p_open_override=0.4)))
    assert gap.p_open_override == 0.4
    assert gap.detector_score == 0.7
