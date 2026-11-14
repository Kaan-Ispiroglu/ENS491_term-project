"""Map refinement (split) and gap export, offline."""

from __future__ import annotations

import re

from fastapi.testclient import TestClient

from backend.app import create_app
from backend.llm.router import LLMRouter, set_router
from backend.pipeline.split import new_values, replace_value, slug
from backend.tests.fake_handlers import extract as fake_extract
from backend.tests.fakes import FakeProvider
from backend.tests.test_pipeline_e2e import _events

DIMS = [
    {"id": "method", "name": "Method", "values": [{"id": "dl", "label": "Deep learning"}, {"id": "rag", "label": "Retrieval"}, {"id": "ft", "label": "Fine-tuning"}]},
    {"id": "task", "name": "Task", "values": [{"id": "qa", "label": "Question answering"}, {"id": "sum", "label": "Summarisation"}]},
]
DL_WORDS = ["Transformers"] * 3 + ["Recurrent"] * 2 + ["Convolutional"]


def seed(db, user="dev"):
    db.projects.insert_one({"_id": "p1", "userId": user, "topic": "Hallucination", "goal": "thesis", "window": [2020, 2025], "status": "ready",
                            "dims": DIMS, "implausible": [], "createdOn": "2026-01-01", "coverage": 0.8})
    rows = [(f"dl{i}", "dl", w) for i, w in enumerate(DL_WORDS)] + [("r1", "rag", None), ("r2", "rag", None), ("f1", "ft", None)]
    for i, (wid, method, word) in enumerate(rows):
        label = {"dl": "Deep learning", "rag": "Retrieval", "ft": "Fine-tuning"}[method]
        title = f"{word} boost QA" if word else f"{label} helps QA"
        abstract = f"We study {word.lower()} and deep learning for question answering." if word else f"We use {label.lower()} for question answering."
        db.papers.insert_one({"_id": f"p1:{wid}", "projectId": "p1", "id": wid, "title": title, "abstract": abstract, "authors": "Lee",
                              "authorList": ["Ann Lee"], "year": 2023, "venue": "ACL", "citations": 100 - i, "relevant": True,
                              "facets": {"method": method, "task": "qa"},
                              "facetEvidence": {"method": {"text": "old evidence", "span": [0, 3]}, "task": {"text": "keep me", "span": [0, 2]}},
                              "claims": [{"text": "We study", "span": [0, 8]}], "limitations": []})


def post_suggest(c, **kw):
    return c.post("/api/projects/p1/split/suggest", json={"dimId": "method", "valueId": "dl", **kw})


def test_slug_helpers():
    assert slug("Réseaux  Profonds!") == "reseaux-profonds"
    vals = new_values(DIMS[0], "dl", ["Rag", "Deep nets"])
    assert [v["id"] for v in vals] == ["rag-2", "deep-nets"]
    assert [v["id"] for v in replace_value(DIMS[0], "dl", vals)["values"]] == ["rag-2", "deep-nets", "rag", "ft"]


def test_suggest_evidence_matches_counted_extractions(db):
    seed(db)
    prov = FakeProvider()
    set_router(LLMRouter([prov]))
    with TestClient(create_app()) as c:
        r = post_suggest(c)
    assert r.status_code == 200, r.text
    q = r.json()
    assert q["id"] == "split" and q["kind"] == "multi" and q["allowOther"] is True
    assert [o["label"] for o in q["options"]] == ["Transformers", "Recurrent", "Convolutional"]
    assert [o["evidence"] for o in q["options"]] == ["3 of 6 papers", "2 of 6 papers", "1 of 6 papers"]
    assert q["preselected"] == [o["id"] for o in q["options"]]
    tasks = [t for t, _ in prov.calls]
    assert tasks.count("split.suggest") == 1 and "extract.batch" in tasks
    suggest_prompt = next(p for t, p in prov.calls if t == "split.suggest")
    assert "Retrieval helps" not in suggest_prompt  # only papers with the value


def test_suggest_preselects_only_stated_values(db):
    seed(db)
    out = {"values": [{"label": "Transformers"}, {"label": "Quantum"}, {"label": "Deep learning"}]}
    set_router(LLMRouter([FakeProvider({"split.suggest": lambda s, p, sc: out})]))
    with TestClient(create_app()) as c:
        q = post_suggest(c).json()
    assert [o["label"] for o in q["options"]] == ["Transformers", "Quantum"]
    assert q["preselected"] == ["transformers"] and q["options"][1]["evidence"] == "0 of 6 papers"


def test_suggest_errors(db):
    seed(db)
    with TestClient(create_app()) as c:
        assert c.post("/api/projects/p1/split/suggest", json={"dimId": "nope", "valueId": "dl"}).status_code == 404
        assert post_suggest(c, valueId="nope").status_code == 404
        assert c.post("/api/projects/zzz/split/suggest", json={"dimId": "method", "valueId": "dl"}).status_code == 404
        db.projects.update_one({"_id": "p1"}, {"$set": {"status": "building"}})
        assert post_suggest(c).status_code == 409
        assert c.post("/api/projects/p1/split", json={"dimId": "method", "valueId": "dl", "into": ["A", "B"]}).status_code == 409


def test_split_rejects_bad_labels(db):
    seed(db)
    with TestClient(create_app()) as c:
        r = c.post("/api/projects/p1/split", json={"dimId": "method", "valueId": "dl", "into": ["Deep learning", "Same", "same"]})
    assert r.status_code == 422


def test_split_build_rereads_only_affected_papers(db):
    seed(db)
    seen: list[str] = []

    def extract(system, prompt, schema):
        seen.append(prompt)
        return fake_extract.handle(system, prompt, schema)

    set_router(LLMRouter([FakeProvider({"extract": extract})]))
    with TestClient(create_app()) as c:
        r = c.post("/api/projects/p1/split", json={"dimId": "method", "valueId": "dl", "into": ["Transformers", "Recurrent", "Convolutional"]})
        assert r.status_code == 200, r.text
        events = _events(c, "p1")
        assert events[-1][0] == "done", [d for k, d in events if k in ("error", "log")]
        project = c.get("/api/projects/p1").json()

    logs = [d["text"] for k, d in events if k == "log"]
    assert "Split “Deep learning” into 3 finer values and re-read 6 papers" in logs
    assert [d["stage"] for k, d in events if k == "stage" and d["state"] == "done"] == ["split", "detect", "tribunal", "confidence", "report"]
    method = next(d for d in project["dims"] if d["id"] == "method")
    assert [v["id"] for v in method["values"]] == ["transformers", "recurrent", "convolutional", "rag", "ft"]
    assert len(seen) == 1 and "Retrieval helps" not in seen[0] and "DIM task" not in seen[0] and "VALUE rag" not in seen[0]
    docs = {p["id"]: p for p in db.papers.find({"projectId": "p1"})}
    assert docs["dl0"]["facets"] == {"method": "transformers", "task": "qa"}
    assert docs["dl3"]["facets"]["method"] == "recurrent" and docs["dl5"]["facets"]["method"] == "convolutional"
    assert docs["dl0"]["facetEvidence"]["task"]["text"] == "keep me"
    assert "transformers" in docs["dl0"]["facetEvidence"]["method"]["text"].lower()
    assert docs["r1"]["facets"]["method"] == "rag" and docs["r1"]["facetEvidence"]["method"]["text"] == "old evidence"
    assert docs["dl0"]["claims"] == [{"text": "We study", "span": [0, 8]}]
    assert "pendingSplit" not in db.projects.find_one({"_id": "p1"})


def test_split_removes_facet_when_no_new_value_is_stated(db):
    seed(db)
    set_router(LLMRouter([FakeProvider()]))
    with TestClient(create_app()) as c:
        c.post("/api/projects/p1/split", json={"dimId": "method", "valueId": "dl", "into": ["Quantum", "Symbolic"]})
        _events(c, "p1")
    p = db.papers.find_one({"_id": "p1:dl0"})
    assert "method" not in p["facets"] and "method" not in p["facetEvidence"] and p["facets"]["task"] == "qa"


# ── export ───────────────────────────────────────────────────────────────────

QUOTE = "We study transformers and deep learning for question answering."


def seed_gap(db, user="dev"):
    seed(db, user)
    db.papers.update_one({"_id": "p1:dl0"}, {"$set": {"doi": "10.1/abc", "title": "Transformers & more_things"}})
    db.gaps.insert_one({
        "_id": "g1", "projectId": "p1", "id": "g1", "kind": "empty-cell", "title": "Fine-tuning for Summarisation: a gap?",
        "claim": "Nobody has combined them.", "cell": {"method": "ft", "task": "qa"}, "verdict": "open", "expected": 4.2,
        "confidence": {"prior": 0.5, "coverage": 0.8, "extraction": 0.8, "papersChecked": 20}, "detectorScore": 0.5, "feasibility": 0.7,
        "grounds": ["Zero papers sit in this cell"], "warrant": "Both are common.",
        "quotes": [{"text": QUOTE, "paper": "Transformers & more_things", "authors": "Lee", "year": 2023, "section": "Abstract", "span": [0, 5]}],
        "rebuttal": {"paper": "Retrieval helps QA", "authors": "Lee", "year": 2023, "why": "It covers retrieval only."},
        "closedBy": {"paper": "Candidate only", "authors": "Kim", "year": 2022, "why": "Related."},
        "question": "Does it work?", "study": {"data": "d", "method": "m", "baseline": "b", "metric": "x"},
        "detectedOn": "2026-01-02", "rank": 1.0, "dismissed": None,
    })
    db.candidates.insert_one({"_id": "p1:c1", "projectId": "p1", "id": "c1", "title": "Candidate only", "authors": "Kim", "year": 2022, "authorList": ["Jo Kim"]})


def test_export_markdown(db):
    seed_gap(db)
    with TestClient(create_app()) as c:
        r = c.get("/api/gaps/g1/export?format=md")
    assert r.status_code == 200
    assert r.headers["content-disposition"] == 'attachment; filename="fine-tuning-for-summarisation-a-gap.md"'
    md = r.text
    assert "# Fine-tuning for Summarisation: a gap?" in md and "Nobody has combined them." in md
    assert "**Likelihood.** Likely still open." in md and "%" not in md
    assert "read 20 papers and found none that covers both ideas or comes close" in md and "about 4.2 papers" in md
    assert f"“{QUOTE}”" in md and "Lee (2023), Abstract section" in md
    assert "Zero papers sit in this cell" in md and "Both are common." in md and "Does it work?" in md
    assert "It covers retrieval only." in md and "## References" in md and "- Data: d" in md


def test_export_markdown_band_follows_verdict(db):
    seed_gap(db)
    db.gaps.update_one({"_id": "g1"}, {"$set": {"verdict": "closed", "pOpenOverride": 0.03}})
    with TestClient(create_app()) as c:
        md = c.get("/api/gaps/g1/export").text
    assert "**Likelihood.** Probably already studied." in md and "%" not in md


def parse_bib(text: str) -> list[tuple[str, dict[str, str]]]:
    out = []
    for m in re.finditer(r"@(\w+)\{([^,]+),\n(.*?)\n\}", text, re.S):
        out.append((m.group(2), dict(re.findall(r"  (\w+) = \{(.*)\}", m.group(3)))))
    return out


def test_export_bibtex(db):
    seed_gap(db)
    with TestClient(create_app()) as c:
        r = c.get("/api/gaps/g1/export?format=bib")
    assert r.status_code == 200 and r.headers["content-disposition"].endswith('.bib"')
    entries = parse_bib(r.text)
    keys = [k for k, _ in entries]
    assert len(keys) == len(set(keys)) == 10 and "lee2023retrievala" in keys
    assert all(f.get("title") and f.get("year") for _, f in entries)
    assert r.text.count("@") == len(entries)
    first = dict(entries)[keys[0]]
    assert keys[0] == "lee2023transformers" and first["title"] == "{Transformers \\& more\\_things}" and first["doi"] == "10.1/abc"
    assert first["author"] == "Ann Lee" and first["journal"] == "ACL"
    

def test_export_ownership_and_format(db):
    seed_gap(db, user="other")
    with TestClient(create_app()) as c:
        assert c.get("/api/gaps/g1/export?format=md").status_code == 404
        assert c.get("/api/gaps/missing/export?format=bib").status_code == 404
