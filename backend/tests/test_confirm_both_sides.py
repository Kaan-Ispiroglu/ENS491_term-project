"""P2: a gap is closed only when both values pass the direct question; P8 items 1 and 4."""

from __future__ import annotations

import asyncio

from backend.api.assistant import clean_text
from backend.pipeline import confidence, detect, tribunal
from backend.store.mongo import get_db
from backend.tests.test_detect import make_ctx as detect_ctx
from backend.tests.test_detect import make_papers
from backend.tests.test_tribunal import ABS_CLOSE, make_ctx, paper, patch_extract, run_stage, seed  # noqa: F401

BOTH = {"method": "rag", "task": "summ"}
# The extraction assigned both values, but the text states only the first as the paper's own work.
ABS_ONE_SIDE = "Retrieval augmentation is applied to document tasks. Summarization-style outputs are only a motivating example."


def test_both_facets_with_text_for_one_side_is_not_a_closer(patch_extract):
    corpus = [paper("W1", "Documents", ABS_ONE_SIDE)]
    gap, _ = run_stage(corpus, {"W1": BOTH}, patch_extract)
    assert gap["verdict"] == "partial"
    cand = gap["tribunal"]["candidates"][0]
    assert cand["match"] == "partial"
    assert cand["confirmed"]["task"]["answer"] == "mentions" and cand["confirmed"]["method"]["answer"] == "does"
    assert "closedBy" not in gap and "closingPapers" not in gap


def test_a_closer_ranked_sixth_still_closes_the_gap(patch_extract):
    corpus = [paper(f"W{i}", f"Decoy {i}", ABS_ONE_SIDE, citations=100 - i) for i in range(5)]
    corpus.append(paper("W9", "The real one", ABS_CLOSE, citations=1))
    gap, _ = run_stage(corpus, {p["id"]: BOTH for p in corpus}, patch_extract)
    assert tribunal.CONFIRM_TOP == 5
    assert gap["verdict"] == "closed" and gap["closedBy"]["paper"] == "The real one"
    assert gap["closingPapers"] == 1 and gap["tribunal"]["closingPapers"] == 1


def test_confirmed_closing_papers_are_counted_and_shown(patch_extract):
    corpus = [paper(f"W{i}", f"Closer {i}", ABS_CLOSE, citations=10 + i) for i in range(3)]
    gap, _ = run_stage(corpus, {p["id"]: BOTH for p in corpus}, patch_extract)
    assert gap["closingPapers"] == 3
    assert "found 3 papers on both ideas together" in confidence.band_basis(gap)
    assert "found a paper on both ideas together" in confidence.band_basis({**gap, "closingPapers": 1})


def test_confirmation_quote_is_what_the_report_cites(patch_extract):
    corpus = [paper("W1", "Grounded", ABS_CLOSE)]
    gap, _ = run_stage(corpus, {"W1": BOTH}, patch_extract)
    quote = gap["tribunal"]["candidates"][0]["confirmed"]["task"]["text"]
    assert quote in "Grounded\n" + ABS_CLOSE


def test_every_confirmation_failing_leaves_the_gap_unchecked(patch_extract, fake_llm):
    def boom(s, p, sc):
        raise RuntimeError("down")

    corpus = [paper("W1", "Grounded", ABS_CLOSE)]
    project = seed(corpus)
    patch_extract({"W1": BOTH})
    fake_llm.overrides["recheck.value"] = boom
    ctx, events = make_ctx(project)
    asyncio.run(tribunal.run(ctx))
    gap = get_db().gaps.find_one({"_id": "g1"})
    assert gap["verdict"] == "unverified" and "tribunal" not in gap
    logs = [d["text"] for k, d in events if k == "log"]
    assert any("Could not finish checking" in t for t in logs) and not any("still open" in t for t in logs)


def test_one_failed_confirmation_does_not_close(patch_extract, fake_llm):
    from backend.tests.test_tribunal import second_look

    def flaky(s, p, sc):
        if "VALUE: summarization" in p:
            raise RuntimeError("down")
        return second_look(s, p, sc)

    corpus = [paper("W1", "Grounded", ABS_CLOSE)]
    project = seed(corpus)
    patch_extract({"W1": BOTH})
    fake_llm.overrides["recheck.value"] = flaky
    ctx, _ = make_ctx(project)
    asyncio.run(tribunal.run(ctx))
    gap = get_db().gaps.find_one({"_id": "g1"})
    assert gap["verdict"] == "open"
    assert gap["tribunal"]["candidates"][0]["confirmed"]["task"]["answer"] == "unknown"


def test_challenge_must_also_pass_confirmation(patch_extract):
    project = seed([paper("W7", "Late", ABS_ONE_SIDE, 2024)])
    patch_extract({"W7": BOTH})
    gap = get_db().gaps.find_one({"_id": "g1"})
    res = asyncio.run(tribunal.check_challenge(project, gap, "10.1/w7"))
    assert res["outcome"] == "partial"
    assert get_db().gaps.find_one({"_id": "g1"})["verdict"] == "unverified"


# ── P8 item 1 ────────────────────────────────────────────────────────────────


def test_explanation_with_an_invented_quote_falls_back_to_the_template(patch_extract, fake_llm):
    fake_llm.overrides["tribunal.explain"] = lambda s, p, sc: {
        "text": 'Okafor (2023) write that "retrieval proves the best approach for every task" in this setting.'
    }
    corpus = [paper("W1", "Grounded summarization", ABS_CLOSE)]
    gap, _ = run_stage(corpus, {"W1": BOTH}, patch_extract)
    assert gap["verdict"] == "closed"
    assert "proves the best" not in gap["closedBy"]["why"]
    assert "study retrieval augmentation together with summarization" in gap["closedBy"]["why"]


def test_explanation_with_a_real_quote_or_a_short_name_is_kept(patch_extract, fake_llm):
    text = 'Okafor (2023) report that “Retrieval augmentation helps summarization” and study the “RAG” setting.'
    fake_llm.overrides["tribunal.explain"] = lambda s, p, sc: {"text": text}
    corpus = [paper("W1", "Grounded summarization", ABS_CLOSE)]
    gap, _ = run_stage(corpus, {"W1": BOTH}, patch_extract)
    assert gap["closedBy"]["why"] == text


def test_assistant_drops_the_sentence_with_an_invented_quote():
    context = '[1] quote: "Retrieval augmentation helps summarization of long documents"'
    text = (
        'The paper says "Retrieval augmentation helps summarization of long documents" [1]. '
        'It also says "this is the best method known to science" [1]. A short "RAG" name [1].'
    )
    out, order = clean_text(text, 1, context)
    assert "best method" not in out and "Retrieval augmentation helps" in out and "RAG" in out
    assert order == [1]
    assert "best method" in clean_text(text, 1)[0]  # no context given: nothing to check against


# ── P8 item 4 ────────────────────────────────────────────────────────────────


def test_rebuild_keeps_a_gap_closed_by_a_users_paper(db):
    ctx = detect_ctx(db, make_papers())
    asyncio.run(detect.run(ctx))
    gid = next(g["id"] for g in db.gaps.find() if g["kind"] == "empty-cell")
    prior = {"paper": "User paper", "authors": "Lee", "year": 2024, "why": "Lee (2024) study both."}
    db.gaps.update_one(
        {"_id": gid},
        {"$set": {"verdict": "closed", "closedBy": prior, "closingPapers": 1, "pOpenOverride": 0.03, "watched": True}},
    )
    db.challenges.insert_one({"_id": gid, "projectId": "p1", "userId": "u", "doi": "10.1/x", "state": "done"})
    other = next(g["id"] for g in db.gaps.find() if g["kind"] == "empty-cell" and g["id"] != gid)
    db.gaps.update_one({"_id": other}, {"$set": {"verdict": "closed", "closedBy": prior}})  # closed by the check, not a user
    asyncio.run(detect.run(ctx))
    g = db.gaps.find_one({"_id": gid})
    assert g["verdict"] == "closed" and g["closedBy"] == prior and g["userClosed"] is True
    assert g["closingPapers"] == 1 and g["pOpenOverride"] == 0.03 and g["watched"] is True
    assert g["rank"] < 0.1
    assert db.gaps.find_one({"_id": other})["verdict"] == "unverified"


def test_prior_work_check_skips_user_closed_gaps(patch_extract):
    project = seed([paper("W1", "Grounded", ABS_CLOSE)])
    get_db().gaps.update_one({"_id": "g1"}, {"$set": {"userClosed": True, "verdict": "closed"}})
    patch_extract({"W1": BOTH})
    ctx, _ = make_ctx(project)
    asyncio.run(tribunal.run(ctx))
    assert "tribunal" not in get_db().gaps.find_one({"_id": "g1"})
