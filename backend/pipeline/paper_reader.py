"""One paper's text as numbered passages for the research assistant (PAPER_READING=1).

`paper_sections` is the single place that decides what text of a paper the assistant may read.
Today that is the abstract. When full text is available (supervisor feedback 1), the same function
returns the cached full-text sections instead, and nothing downstream changes.

Every passage is an exact substring of its section's text, so the assistant's existing check
(a quote must be found in the context) also holds for quotes from the paper.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from backend.pipeline.base import tokens

MAX_PASSAGES = 8
SENTENCES_PER_PASSAGE = 3
MAX_PASSAGE_CHARS = 700
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9“\"(])")
_NOISE = {"the", "and", "for", "with", "what", "which", "that", "this", "how", "are", "does", "paper", "about", "its", "they"}


@dataclass(frozen=True)
class Passage:
    section: str
    n: int  # 1-based position within its section
    text: str


def paper_sections(paper: dict[str, Any]) -> list[dict[str, str]]:
    """The readable sections of a paper, in reading order: [{"section", "text"}].

    The cached full-text sections when the caller attached them (`fullTextSections`, FULL_TEXT=1),
    otherwise the abstract; a paper with neither has no readable text.
    """
    full = [s for s in paper.get("fullTextSections") or [] if (s.get("text") or "").strip()]
    if full:
        return [{"section": s["section"], "text": s["text"]} for s in full]
    abstract = (paper.get("abstract") or "").strip()
    return [{"section": "Abstract", "text": abstract}] if abstract else []


def split_passages(section: str, text: str) -> list[Passage]:
    """Consecutive runs of up to SENTENCES_PER_PASSAGE sentences, each an exact substring of `text`."""
    starts = [0] + [m.end() for m in _SENTENCE_END.finditer(text)]
    bounds = list(zip(starts, starts[1:] + [len(text)]))
    out: list[Passage] = []
    i = 0
    while i < len(bounds):
        start, end = bounds[i]
        j = i + 1
        while j < len(bounds) and j - i < SENTENCES_PER_PASSAGE and bounds[j][1] - start <= MAX_PASSAGE_CHARS:
            end = bounds[j][1]
            j += 1
        chunk = text[start:end].rstrip()
        if chunk:
            out.append(Passage(section, len(out) + 1, chunk))
        i = j
    return out


def select_passages(paper: dict[str, Any], question: str, limit: int = MAX_PASSAGES) -> list[Passage]:
    """All passages when they fit; otherwise the ones sharing most words with the question, in reading order."""
    passages = [p for s in paper_sections(paper) for p in split_passages(s["section"], s["text"])]
    if len(passages) <= limit:
        return passages
    q = {t for t in tokens(question) if len(t) > 2 and t not in _NOISE}
    ranked = sorted(range(len(passages)), key=lambda i: (-len(q & tokens(passages[i].text)), i))
    keep = sorted(ranked[:limit])
    return [passages[i] for i in keep]
