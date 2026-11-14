"""Annotation file format shared by export_sample, score_gold and the annotators' spreadsheets.

One row per paper. Columns: id, year, title, abstract, then for every dimension
a value column (value id or "none") and a `<dim>__quote` column, then
`limitation`. CSV and JSONL share the layout. Dimension ids are recovered from
the column names, so a file is readable without its header JSON.

A value cell holds a value id, `none` (the paper does not state a value: this
is a label of its own, never a blank), or two value ids joined by `|` when the
paper clearly states both (`a|b`). Loading sorts the two ids, so `b|a` and
`a|b` are the same label. A quote cell for two values holds one quote per
value joined by ` || `.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from eval.metrics import MULTI_SEP, NONE

BASE_COLUMNS = ("id", "year", "title", "abstract")
LIMITATION = "limitation"
QUOTE_SUFFIX = "__quote"
QUOTE_SEP = " || "
MAX_VALUES = 2


def quote_column(dim: str) -> str:
    return f"{dim}{QUOTE_SUFFIX}"


def annotation_columns(dims: Sequence[str]) -> list[str]:
    cols = list(BASE_COLUMNS)
    for d in dims:
        cols += [d, quote_column(d)]
    return cols + [LIMITATION]


def _dims_from_columns(columns: Iterable[str]) -> list[str]:
    return [c for c in columns if c not in BASE_COLUMNS and c != LIMITATION and not c.endswith(QUOTE_SUFFIX)]


@dataclass
class Annotation:
    id: str
    title: str
    abstract: str
    labels: dict[str, str] = field(default_factory=dict)
    quotes: dict[str, str] = field(default_factory=dict)
    limitation: str = ""


def write_annotations(path: Path, rows: Sequence[Mapping[str, object]], dims: Sequence[str]) -> None:
    """Write rows as CSV or JSONL (by suffix). Missing dimension cells are written empty."""
    columns = annotation_columns(dims)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".jsonl":
        with path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps({c: row.get(c, "") for c in columns}, ensure_ascii=False) + "\n")
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({c: row.get(c, "") for c in columns})


def _read_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    if path.suffix == ".jsonl":
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        columns = list(rows[0].keys()) if rows else list(BASE_COLUMNS)
        return columns, [{k: "" if v is None else str(v) for k, v in r.items()} for r in rows]
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return list(reader.fieldnames or []), list(reader)


def load_annotations(path: Path, valid: Mapping[str, set[str]] | None = None) -> tuple[list[str], dict[str, Annotation]]:
    """Read an annotation file. Returns (dimension ids, annotations keyed by paper id).

    A blank value cell is an error: the annotator must write a value or "none".
    If `valid` is given (dimension id -> allowed value ids from the header JSON),
    any other value is an error too.
    """
    columns, rows = _read_rows(path)
    dims = _dims_from_columns(columns)
    out: dict[str, Annotation] = {}
    for n, row in enumerate(rows, start=2):
        pid = row["id"].strip()
        if not pid:
            raise ValueError(f"{path}: row {n} has no id")
        if pid in out:
            raise ValueError(f"{path}: duplicate id {pid}")
        ann = Annotation(id=pid, title=row.get("title", ""), abstract=row.get("abstract", ""))
        for d in dims:
            value = row.get(d, "").strip()
            if not value:
                raise ValueError(f"{path}: {pid} has no label for {d} (write a value id or '{NONE}')")
            parts = [x.strip() for x in value.split(MULTI_SEP)]
            if any(not x for x in parts) or len(set(parts)) != len(parts):
                raise ValueError(f"{path}: {pid} has a malformed label '{value}' for {d}")
            if len(parts) > 1 and NONE in parts:
                raise ValueError(f"{path}: {pid} combines '{NONE}' with a value for {d}")
            if len(parts) > MAX_VALUES:
                raise ValueError(f"{path}: {pid} has more than {MAX_VALUES} values for {d}")
            if valid is not None:
                for x in parts:
                    if x != NONE and x not in valid.get(d, set()):
                        raise ValueError(f"{path}: {pid} uses unknown value '{x}' for {d}")
            ann.labels[d] = MULTI_SEP.join(sorted(parts))
            ann.quotes[d] = row.get(quote_column(d), "").strip()
        ann.limitation = row.get(LIMITATION, "").strip()
        out[pid] = ann
    return dims, out


def quote_violations(ann: Annotation) -> list[str]:
    """Quote and limitation fields that are not exact substrings of the title or abstract (CLAUDE.md rule)."""
    source = f"{ann.title}\n{ann.abstract}"
    bad = [d for d, q in ann.quotes.items() if any(part and part not in source for part in q.split(QUOTE_SEP))]
    if ann.limitation and ann.limitation not in source:
        bad.append(LIMITATION)
    return bad


def load_header(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def header_values(header: Mapping) -> dict[str, set[str]]:
    return {d["id"]: {v["id"] for v in d["values"]} for d in header["dimensions"]}
