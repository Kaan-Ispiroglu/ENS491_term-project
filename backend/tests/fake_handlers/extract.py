"""Deterministic extraction from the prompt text: label match -> containing sentence as the quote."""

from __future__ import annotations

import re
import zlib

from backend.pipeline.base import tokens

_SENT = re.compile(r"(?<=[.!?])\s+")


def _parse(prompt: str):
    dims: list[tuple[str, list[tuple[str, str]]]] = []
    papers: list[tuple[int, str, str]] = []
    for line in prompt.split("\n### PAPER ")[0].splitlines():
        if line.startswith("DIM "):
            dims.append((line[4:].split(" | ")[0].strip(), []))
        elif line.startswith("  VALUE ") and dims:
            vid, label = line[8:].split(" | ", 1)
            dims[-1][1].append((vid.strip(), label.strip()))
    for block in prompt.split("### PAPER ")[1:]:
        n, rest = block.split("\n", 1)
        title, _, abstract = rest.partition("\nABSTRACT: ")
        abstract = "" if abstract.strip() == "(no abstract available)" else abstract.strip()
        papers.append((int(n), title.removeprefix("TITLE: "), abstract))
    return dims, papers


def _alter(s: str) -> str:
    """Insert a word so the quote is no longer a substring of the source."""
    i = s.find(" ", len(s) // 2)
    return s + " indeed" if i == -1 else s[:i] + " indeed" + s[i:]


def handle(system: str, prompt: str, schema: dict | None) -> dict:
    dims, papers = _parse(prompt)
    out = []
    for n, title, abstract in papers:
        sentences = [title] + [s for s in _SENT.split(abstract) if s]
        facets = []
        for dim_id, values in dims:
            for vid, label in values:
                toks = tokens(label)
                hit = next((s for s in sentences if toks and toks <= tokens(s)), None)
                if hit:
                    quote = hit
                    if zlib.crc32(f"{title}|{dim_id}".encode()) % 13 == 0:
                        quote = _alter(hit)
                    facets.append({"dim": dim_id, "value": vid, "quote": quote})
                    if "[also]" in abstract:
                        # Marker in the paper text: give a second value of the dimension from another sentence.
                        more = next(
                            (
                                (v2, s)
                                for v2, l2 in values
                                if v2 != vid
                                for s in sentences
                                if tokens(l2) and tokens(l2) <= tokens(s) and s != hit
                            ),
                            None,
                        )
                        if more:
                            facets.append({"dim": dim_id, "value": more[0], "quote": more[1]})
                    break
        body = sentences[1:] or sentences
        limits = [s for s in body if re.search(r"however|limitation|future work", s, re.I)][:1]
        out.append(
            {
                "n": n,
                "facets": facets,
                "claims": [{"text": body[0]}] if body[0].strip() else [],
                "limitations": [{"text": s} for s in limits],
            }
        )
    return {"papers": out}
