"""Export a year-stratified random sample of a built project's papers for annotation.

Usage (from the repo root, with MONGODB_URI set):
    python -m eval.gold.export_sample --project <projectId> --n 100 \
        --topic hallucination --out eval/gold/hallucination_annotate.csv

Writes the annotation file (see schema.py) and a header JSON next to it with
the dimension definitions (default: <topic>_dimensions.json next to --out). Annotators
receive the annotation file and the header only; they must not see extractions.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any

from eval.gold.schema import write_annotations
from eval.metrics import MULTI_SEP, NONE

DEFAULT_SEED = 491


def allocate(strata_sizes: dict[Any, int], n: int) -> dict[Any, int]:
    """Proportional allocation of n draws across strata (largest remainder), never above a stratum's size."""
    total = sum(strata_sizes.values())
    if n >= total:
        return dict(strata_sizes)
    quota = {k: n * s / total for k, s in strata_sizes.items()}
    alloc = {k: min(int(q), strata_sizes[k]) for k, q in quota.items()}
    remaining = n - sum(alloc.values())
    # Largest fractional remainder first; ties broken by stratum key for a stable result.
    order = sorted(quota, key=lambda k: (-(quota[k] - int(quota[k])), str(k)))
    while remaining > 0:
        progressed = False
        for k in order:
            if remaining == 0:
                break
            if alloc[k] < strata_sizes[k]:
                alloc[k] += 1
                remaining -= 1
                progressed = True
        if not progressed:
            break
    return alloc


def stratified_sample(rows: Sequence[dict[str, Any]], n: int, seed: int = DEFAULT_SEED) -> list[dict[str, Any]]:
    """Random sample of n rows, allocated across year strata in proportion to their size.

    Stratifying by year keeps old and recent work in the gold set in the same
    proportion as the map, so the extraction accuracy is not measured on only
    the recent or only the classic papers. Rows with no year form their own stratum.
    """
    if n < 1:
        raise ValueError("n must be at least 1")
    by_year: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_year[row.get("year")].append(row)
    rng = random.Random(seed)
    sizes = {y: len(members) for y, members in by_year.items()}
    alloc = allocate(sizes, n)
    chosen: list[dict[str, Any]] = []
    for year in sorted(by_year, key=lambda y: (y is None, y or 0)):
        members = sorted(by_year[year], key=lambda r: r["id"])
        chosen.extend(rng.sample(members, alloc[year]))
    return sorted(chosen, key=lambda r: (r.get("year") or 0, r["id"]))


def _eligible(papers: list[dict[str, Any]], include_irrelevant: bool) -> list[dict[str, Any]]:
    out = []
    for p in papers:
        if not (p.get("abstract") or "").strip():
            continue
        if not include_irrelevant and p.get("relevant") is not True:
            continue
        out.append(p)
    return out


def _dimension_header(project: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {"id": d["id"], "name": d["name"], "values": [{"id": v["id"], "label": v["label"]} for v in d["values"]]}
        for d in project.get("dims", [])
    ]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True, help="projectId of the built map")
    ap.add_argument("--n", type=int, required=True, help="number of papers to export")
    ap.add_argument("--topic", required=True, help="short topic name, e.g. hallucination")
    ap.add_argument("--out", required=True, type=Path, help="annotation file (.csv or .jsonl)")
    ap.add_argument("--header", type=Path, help="header JSON path (default: <topic>_dimensions.json next to --out)")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--include-irrelevant", action="store_true", help="also sample papers screened out as not relevant")
    ap.add_argument("--force", action="store_true", help="overwrite existing files (destroys annotator work)")
    args = ap.parse_args(argv)

    if args.out.suffix not in {".csv", ".jsonl"}:
        ap.error("--out must end in .csv or .jsonl")
    header_path = args.header or args.out.with_name(f"{args.topic}_dimensions.json")
    for path in (args.out, header_path):
        if path.exists() and not args.force:
            ap.error(f"{path} exists; pass --force to overwrite")

    from backend.store.mongo import get_db

    db = get_db()
    project = db.projects.find_one({"_id": args.project})
    if project is None:
        print(f"no project {args.project}", file=sys.stderr)
        return 1
    papers = list(db.papers.find({"projectId": args.project}))
    eligible = _eligible(papers, args.include_irrelevant)
    if args.n > len(eligible):
        print(f"only {len(eligible)} eligible papers, asked for {args.n}", file=sys.stderr)
        return 1

    sample = stratified_sample(
        [{"id": p["id"], "year": p.get("year"), "title": p.get("title", ""), "abstract": p["abstract"]} for p in eligible],
        args.n,
        args.seed,
    )
    dims = _dimension_header(project)
    dim_ids = [d["id"] for d in dims]
    write_annotations(args.out, sample, dim_ids)
    header = {
        "topic": args.topic,
        "project": args.project,
        "exportedOn": date.today().isoformat(),
        "seed": args.seed,
        "n": len(sample),
        "noneLabel": NONE,  # "none" = the text states no value (a label of its own)
        "multiValueSeparator": MULTI_SEP,  # "a|b": two values when a paper clearly states both
        "annotationFile": args.out.name,
        "dimensions": dims,
    }
    header_path.parent.mkdir(parents=True, exist_ok=True)
    header_path.write_text(json.dumps(header, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {len(sample)} papers to {args.out} and definitions to {header_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
