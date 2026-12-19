"""Offline stand-ins for the LLM providers and OpenAlex. No test touches the network.

FakeProvider answers an LLM task with the handler in
backend/tests/fake_handlers/<stage>.py, where <stage> is the part of the task
name before the first dot ("extract.batch" -> extract.py). A handler is
`def handle(system: str, prompt: str, schema: dict | None) -> dict | str`.
Each stage's handler parses that stage's own prompt format, so a stage author
owns both.

FakeOpenAlex serves a recorded corpus (fixtures/corpus_*.json, normalised
papers) with simple keyword matching for both search modes.
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Any, Callable

from backend.pipeline.base import tokens
from backend.sources.openalex import OpenAlex

FIXTURES = Path(__file__).parent / "fixtures"

Handler = Callable[[str, str, dict | None], Any]


class FakeProvider:
    name = "fake"
    model = "fake-1"

    def __init__(self, overrides: dict[str, Handler] | None = None):
        self.overrides = overrides or {}
        self.calls: list[tuple[str, str]] = []

    async def complete(self, system: str, prompt: str, schema: dict | None, temperature: float) -> str:
        task = _task_from(system)
        self.calls.append((task, prompt))
        handler = self.overrides.get(task) or self.overrides.get(task.split(".")[0])
        if handler is None:
            module = importlib.import_module(f"backend.tests.fake_handlers.{task.split('.')[0]}")
            handler = module.handle
        out = handler(system, prompt, schema)
        return out if isinstance(out, str) else json.dumps(out)


def _task_from(system: str) -> str:
    """Prompts start their system message with 'TASK: <name>' (see backend/llm/prompts)."""
    first = system.strip().splitlines()[0] if system.strip() else ""
    return first.removeprefix("TASK:").strip() or "unknown"


def load_corpus(name: str = "corpus_hallucination") -> list[dict[str, Any]]:
    return json.loads((FIXTURES / f"{name}.json").read_text())


class FakeOpenAlex(OpenAlex):
    def __init__(self, corpus: list[dict[str, Any]] | None = None):
        super().__init__(api_key="", use_cache=False)
        self.corpus = corpus if corpus is not None else load_corpus()
        self.by_id = {p["id"]: p for p in self.corpus}
        self.queries: list[tuple[str, str]] = []

    def _in_window(self, p, years, until):
        if years and not (years[0] <= p["year"] <= years[1]):
            return False
        if until and (p.get("publicationDate") or f"{p['year']}-01-01") > until:
            return False
        return True

    async def search(self, query, *, mode="keyword", years=None, until=None, per_page=50, page=1, sort=None, fresh=False):
        self.queries.append((mode, query))
        q = tokens(query)
        scored = []
        for p in self.corpus:
            if not self._in_window(p, years, until):
                continue
            words = tokens(p["title"] + " " + p["abstract"])
            hit = len(q & words)
            # The "semantic" channel weighs the abstract differently so the two channels overlap only partly.
            score = hit if mode == "keyword" else len(q & tokens(p["abstract"])) + 0.5 * len(q & tokens(p["title"]))
            if hit >= max(1, len(q) // 2):
                scored.append((score, p["citations"], p))
        scored.sort(key=lambda t: (-t[0], -t[1]))
        start = (page - 1) * per_page if mode == "keyword" else 0
        return [dict(p) for _, _, p in scored[start : start + per_page]]

    def _matches(self, query, years, until):
        q = tokens(query)
        for p in self.corpus:
            if self._in_window(p, years, until) and len(q & tokens(p["title"] + " " + p["abstract"])) >= max(1, len(q) // 2):
                yield p

    async def count(self, query, *, years=None, until=None):
        self.queries.append(("count", query))
        return len(self._all_match(query, years, until))

    async def year_counts(self, query, *, years=None):
        self.queries.append(("years", query))
        out: dict[str, int] = {}
        for p in self._all_match(query, years, None):
            out[str(p["year"])] = out.get(str(p["year"]), 0) + 1
        return out

    def _all_match(self, query, years, until):
        """Papers matching every phrase (the real client ANDs title-and-abstract filters)."""
        phrases = [query] if isinstance(query, str) else query
        sets = [{p["id"]: p for p in self._matches(q, years, until)} for q in phrases]
        if not sets:
            return []
        common = set(sets[0]).intersection(*sets[1:])
        return [sets[0][i] for i in common]

    async def get(self, path, params, *, fresh=False):
        """Single-work lookups (the open-access location for full text): the recorded corpus has none."""
        wid = path.rsplit("/", 1)[-1]
        return {"id": wid} if path.startswith("/works/") else {}

    async def works(self, ids):
        return [dict(self.by_id[i]) for i in ids if i in self.by_id]

    async def by_doi(self, doi):
        doi = doi.lower().removeprefix("https://doi.org/")
        return next((dict(p) for p in self.corpus if p.get("doi", "").lower() == doi), None)

    async def cited_by(self, work_id, *, per_page=50, until=None, sort="cited_by_count:desc"):
        out = [p for p in self.corpus if work_id in p.get("referencedWorks", []) and self._in_window(p, None, until)]
        out.sort(key=lambda p: -p["citations"])
        return [dict(p) for p in out[:per_page]]
