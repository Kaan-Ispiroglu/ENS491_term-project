"""Full text of open-access papers (FULL_TEXT=1): licence check, download, sections, cache. Offline."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from backend.config import Settings, get_settings
from backend.pipeline import fulltext, paper_reader
from backend.tests.test_assistant import ask, seed

LINES = [
    "A retrieval check for hallucinations",
    "1 Introduction",
    "Large language models produce unsupported answers.",
    "2 Methods",
    "We compare each answer with retrieved evidence.",
    "5 Limitations",
    "Our experiments cover only English.",
    "The check misses errors in long summaries.",
    "6 Future work",
    "We will test the check in dialogue.",
    "References",
    "[1] Someone. A cited paper. 2020.",
]


def make_pdf(lines: list[str]) -> bytes:
    """A minimal one-page PDF with one text line per entry (Helvetica), readable by pypdf."""
    def esc(s: str) -> str:
        return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    ops = ["BT", "/F1 11 Tf", "14 TL", "50 780 Td"] + [f"({esc(t)}) Tj T*" for t in lines] + ["ET"]
    stream = "\n".join(ops).encode()
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 842] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
    ]
    out, offsets = bytearray(b"%PDF-1.4\n"), []
    for i, body in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


PDF = make_pdf(LINES)
WORK_OK = {"best_oa_location": {"pdf_url": "https://example.org/w1.pdf", "license": "cc-by"}, "open_access": {"oa_url": ""}}


class FakeOA:
    def __init__(self, works: dict[str, dict]):
        self.works, self.calls = works, 0

    async def get(self, path, params, *, fresh=False):
        self.calls += 1
        return self.works.get(path.rsplit("/", 1)[-1], {})


def client_for(body: bytes, status: int = 200) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(lambda req: httpx.Response(status, content=body)))


def fetch(db, works, body=PDF, status=200, paper=None):
    paper = paper or {"id": "w1", "projectId": "p1"}
    return asyncio.run(fulltext.fetch(db, FakeOA(works), paper, client_for(body, status)))


# ── Pieces ───────────────────────────────────────────────────────────────────


def test_only_openly_licensed_pdfs():
    assert fulltext.pdf_location(WORK_OK) == {"url": "https://example.org/w1.pdf", "license": "cc-by"}
    assert fulltext.pdf_location({"best_oa_location": {"pdf_url": "https://x/a.pdf", "license": "publisher-specific-oa"}}) is None
    assert fulltext.pdf_location({"best_oa_location": {"pdf_url": "https://x/a.pdf", "license": None}}) is None
    oa_only = {"best_oa_location": {"pdf_url": None, "license": "cc0"}, "open_access": {"oa_url": "https://x/b.pdf"}}
    assert fulltext.pdf_location(oa_only)["url"] == "https://x/b.pdf"
    landing = {"best_oa_location": {"pdf_url": None, "license": "cc-by"}, "open_access": {"oa_url": "https://x/landing"}}
    assert fulltext.pdf_location(landing) is None


def test_sections_by_heading_stop_at_references():
    secs = fulltext.split_sections(fulltext.pdf_text(PDF))
    names = [s["section"] for s in secs]
    assert names == ["Front matter", "Introduction", "Methods", "Limitations", "Future work"]
    lim = next(s for s in secs if s["section"] == "Limitations")["text"]
    assert lim == "Our experiments cover only English. The check misses errors in long summaries."
    assert all("cited paper" not in s["text"] for s in secs)


# ── Fetch and cache ──────────────────────────────────────────────────────────


def test_fetch_downloads_extracts_and_caches(db):
    rec = fetch(db, {"w1": WORK_OK})
    assert rec["status"] == "ok" and rec["license"] == "cc-by"
    assert fulltext.cached_sections(db, {"id": "w1", "projectId": "p1"})[0]["section"] == "Front matter"
    oa = FakeOA({"w1": WORK_OK})
    asyncio.run(fulltext.fetch(db, oa, {"id": "w1", "projectId": "p1"}, client_for(b"never read")))
    assert oa.calls == 0, "a cached paper is not looked up again"


@pytest.mark.parametrize(
    "works,body,status,expect",
    [
        ({"w1": {"best_oa_location": {"pdf_url": "https://x/a.pdf", "license": "other-oa"}}}, PDF, 200, "no-open-pdf"),
        ({"w1": WORK_OK}, b"<html>paywall</html>", 200, "download-failed"),
        ({"w1": WORK_OK}, PDF, 404, "download-failed"),
        ({"w1": WORK_OK}, make_pdf([]), 200, "no-text"),
    ],
)
def test_failures_are_cached_with_a_reason(db, works, body, status, expect):
    assert fetch(db, works, body, status)["status"] == expect
    assert fulltext.cached_sections(db, {"id": "w1", "projectId": "p1"}) == []


def test_too_large_pdf_is_refused(db, monkeypatch):
    monkeypatch.setattr(fulltext, "MAX_PDF_BYTES", 100)
    assert fetch(db, {"w1": WORK_OK})["status"] == "download-failed"


def test_important_papers_are_most_cited_plus_closers():
    papers = [{"id": f"w{i}", "citations": c} for i, c in enumerate([5, 50, 20, 1])]
    gaps = [{"tribunal": {"candidates": [{"id": "w3", "match": "partial"}, {"id": "w0", "match": "none"}, {"id": "zz", "match": "closes"}]}}]
    assert [p["id"] for p in fulltext.important_papers(papers, gaps, 2)] == ["w1", "w2", "w3"]


# ── Reading a paper ──────────────────────────────────────────────────────────


def test_reader_prefers_full_text_sections():
    paper = {"abstract": "Short abstract here.", "fullTextSections": [{"section": "Limitations", "text": "Only English. Small data."}]}
    ps = paper_reader.select_passages(paper, "limits")
    assert [(p.section, p.text) for p in ps] == [("Limitations", "Only English. Small data.")]


def test_flags_off_by_default(monkeypatch):
    monkeypatch.delenv("FULL_TEXT", raising=False)
    s = Settings()
    assert s.full_text is False and s.full_text_top_n == 20


def test_assistant_reads_cached_full_text_when_on(db, fake_llm, monkeypatch):
    monkeypatch.setenv("PAPER_READING", "1")
    monkeypatch.setenv("FULL_TEXT", "1")
    get_settings.cache_clear()
    seed(db)
    db.papers.update_one({"_id": "p1:w1"}, {"$set": {"abstract": "An abstract that says little."}})
    fetch(db, {"w1": WORK_OK})
    d = ask(db, "What are its limitations?", projectId="p1", paperId="w1").json()
    labels = [s["label"] for s in d["sources"]]
    assert any("Limitations, passage 1." in lab for lab in labels)
    assert not any("Abstract, passage" in lab for lab in labels)
    get_settings.cache_clear()


# ── Build step ───────────────────────────────────────────────────────────────


def test_build_step_fetches_important_papers_and_counts(db, monkeypatch):
    from types import SimpleNamespace

    from backend.pipeline.base import StageContext

    async def fake_download(url, client=None):
        return PDF if "w1" in url else None

    monkeypatch.setattr(fulltext, "download", fake_download)
    for wid, cites in (("w1", 50), ("w2", 40), ("w3", 1)):
        db.papers.insert_one({"_id": f"p1:{wid}", "projectId": "p1", "id": wid, "title": wid, "citations": cites,
                              "relevant": True, "facets": {"a": "x", "b": "y"}})
    works = {"w1": WORK_OK, "w2": {"best_oa_location": {"pdf_url": "https://x/w2.pdf", "license": "cc-by"}}, "w3": {}}
    project = {"_id": "p1", "dims": [], "window": [2020, 2024], "topic": "t"}
    db.projects.insert_one(dict(project))
    logs = []

    async def emit(kind, data):
        logs.append(data.get("text", ""))

    ctx = StageContext(project=project, db=db, llm=None, openalex=FakeOA(works),  # type: ignore[arg-type]
                       settings=SimpleNamespace(full_text_top_n=2), emit=emit)  # type: ignore[arg-type]
    counts = asyncio.run(fulltext.run(ctx))
    assert counts["important"] == 2 and counts["ok"] == 1 and counts["download-failed"] == 1
    assert db.projects.find_one({"_id": "p1"})["fullText"] == counts
    assert db.fulltext.count_documents({}) == 2, "only the two most cited papers"
    assert any("Read the full text of 1 of 2 important papers" in t for t in logs)
