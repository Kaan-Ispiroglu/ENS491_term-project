"""Map diagnostics from METHOD_REVIEW.md section 6, as functions the report chapter can call for any map.

  python -m eval.diagnostics --project <id> [--runs 300] [--split-runs 200] [--fraction 0.7] [--seed 1]

Everything here calls the project's own `detect.split_by_fill` and `detect.find_cells`, so the numbers
follow the pipeline's current rules. `find_cells` reads its thresholds from the environment
(`MIN_EXPECTED`, `MIN_CELL_PAPERS`) and `detect.MIN_DIM_FILL` from `MIN_DIM_FILL` at import: the
diagnostics use whatever is configured when they run (the CLI prints the values it used).

The CLI reads the stored project read-only (eval/readonly.py) and never writes `data/store.json`.
`papers` below means every paper of the project, relevant or not, as stored.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from collections import Counter
from typing import Any

from backend.pipeline import detect
from backend.pipeline.base import has_value
from backend.pipeline.screen import CITED_MIN_K, CITED_PAPERS_PER_K


def _relevant(papers: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [p for p in papers if p.get("relevant") is True]


def _on_map(papers: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [p for p in papers if len(p.get("facets") or {}) >= 2]


def _recent_from(papers: list[dict[str, Any]], recent_from: int | None) -> int:
    if recent_from is not None:
        return recent_from
    years = [p["year"] for p in papers if p.get("year")]
    return (max(years) if years else 0) - 2


def thresholds() -> dict[str, float]:
    return {"MIN_EXPECTED": detect.min_expected(), "MIN_CELL_PAPERS": detect.min_cell_papers(), "MIN_DIM_FILL": detect.MIN_DIM_FILL}


def shuffle_test(
    papers: list[dict[str, Any]], dims: list[dict[str, Any]], runs: int = 300, seed: int = 1, recent_from: int | None = None
) -> dict[str, Any]:
    """How many reportable empty cells does the detector find when the dimensions are unrelated?

    Each usable dimension's values are permuted among the relevant papers that state one (so every
    value keeps its count and every paper keeps the number of values it states), then `find_cells` is
    run on the map papers. If the observed count is not clearly above the shuffled one, the "gaps" are
    what chance produces.
    """
    rel = _relevant(papers)
    usable, _ = detect.split_by_fill(rel, dims)
    rf = _recent_from(rel, recent_from)
    observed = len(detect.find_cells(_on_map(rel), usable, rf, []))
    rng = random.Random(seed)
    counts: list[int] = []
    for _ in range(runs):
        shuffled = [dict(p, facets=dict(p.get("facets") or {})) for p in rel]
        for d in usable:
            # a paper's values of the dimension (main and secondary) move together
            holders = [p for p in shuffled if p["facets"].get(d["id"])]
            values = [(p["facets"][d["id"]], list((p.get("alsoFacets") or {}).get(d["id"]) or [])) for p in holders]
            rng.shuffle(values)
            for p, (v, also) in zip(holders, values):
                p["facets"][d["id"]] = v
                p["alsoFacets"] = {**(p.get("alsoFacets") or {}), d["id"]: also}
        counts.append(len(detect.find_cells(_on_map(shuffled), usable, rf, [])))
    return {
        "runs": runs,
        "seed": seed,
        "usableDims": [d["id"] for d in usable],
        "mapped": len(_on_map(rel)),
        "observed": observed,
        "shuffledMean": statistics.fmean(counts) if counts else None,
        "shuffledSd": statistics.pstdev(counts) if counts else None,
        "shuffledMin": min(counts, default=None),
        "shuffledMax": max(counts, default=None),
        "shareRunsAtLeastObserved": sum(c >= observed for c in counts) / len(counts) if counts else None,
    }


def _covers(p: dict[str, Any], a: tuple[str, str], b: tuple[str, str]) -> bool:
    return val_in(p, *a) and val_in(p, *b)


def val_in(p: dict[str, Any], dim: str, val: str) -> bool:
    v = (p.get("facets") or {}).get(dim)
    if isinstance(v, (list, tuple, set)):  # a list-valued facet is tolerated
        return val in v or has_value(p, dim, val)
    return has_value(p, dim, val)


def split_test(
    papers: list[dict[str, Any]], dims: list[dict[str, Any]], fraction: float, runs: int = 200, seed: int = 1,
    recent_from: int | None = None,
) -> dict[str, Any]:
    """Do gaps found on part of the map stay unstudied in the rest?

    Each run keeps `fraction` of the map papers at random, runs the detector on them (usable
    dimensions chosen on that subsample), and counts how many of the reported cells a held-out paper
    covers. A high covered share means the detector's gaps are mostly cells that the full map fills.
    """
    rel = _on_map(_relevant(papers))
    rf = _recent_from(rel, recent_from)
    rng = random.Random(seed)
    n_keep = max(1, min(len(rel), round(fraction * len(rel))))
    detected_total = covered_total = runs_with = 0
    per_run: list[int] = []
    for _ in range(runs):
        idx = list(range(len(rel)))
        rng.shuffle(idx)
        kept = [rel[i] for i in idx[:n_keep]]
        held = [rel[i] for i in idx[n_keep:]]
        usable, _ = detect.split_by_fill(kept, dims)
        cells = detect.find_cells(kept, usable, rf, [])
        covered = sum(
            any(_covers(p, (c["dimA"], c["valA"]), (c["dimB"], c["valB"])) for p in held) for c in cells
        )
        per_run.append(len(cells))
        detected_total += len(cells)
        covered_total += covered
        runs_with += bool(cells)
    return {
        "runs": runs,
        "seed": seed,
        "fraction": fraction,
        "kept": n_keep,
        "heldOut": len(rel) - n_keep,
        "detectedMean": detected_total / runs if runs else None,
        "runsWithDetections": runs_with,
        "detectedTotal": detected_total,
        "coveredByHeldOut": covered_total,
        "coveredShare": covered_total / detected_total if detected_total else None,
    }


def default_k(papers: list[dict[str, Any]]) -> int:
    """The pipeline's own threshold for the citation list (screen.add_cited_works)."""
    base = [p for p in _relevant(papers) if set(p.get("channels") or []) - {"C"}]
    return max(CITED_MIN_K, round(len(base) / CITED_PAPERS_PER_K))


def citation_recall(papers: list[dict[str, Any]], window: tuple[int, int] | list[int], k: int) -> dict[str, Any]:
    """Of the in-window works cited by at least `k` relevant papers, how many did the searches find?

    Stored fields only; nothing is fetched. A cited work can only be judged if it is in the project,
    so works cited often but never harvested (not in the project, window unknown) are counted in
    `notInProject` and left out of the recall, which therefore flatters the searches: it is an upper
    bound. Works that only entered through the citation list (channel "C") count as missed. "Found"
    means channel A or B. The cited-by papers are the relevant papers with a channel other than "C",
    as in the pipeline's own citation-list step.
    """
    lo, hi = int(window[0]), int(window[1])
    by_id = {p["id"]: p for p in papers if p.get("id")}
    base = [p for p in _relevant(papers) if set(p.get("channels") or []) - {"C"}]
    cited = Counter(w for p in base for w in set(p.get("referencedWorks") or []))
    listed = sorted(w for w, n in cited.items() if n >= k)
    in_project = [by_id[w] for w in listed if w in by_id]
    in_window = [p for p in in_project if p.get("year") and lo <= p["year"] <= hi]
    relevant = [p for p in in_window if p.get("relevant") is True]
    found = [p for p in relevant if {"A", "B"} & set(p.get("channels") or [])]
    return {
        "k": k,
        "window": [lo, hi],
        "listed": len(listed),
        "notInProject": len(listed) - len(in_project),
        "inProject": len(in_project),
        "inWindow": len(in_window),
        "inWindowRelevant": len(relevant),
        "foundByAB": len(found),
        "recall": len(found) / len(relevant) if relevant else None,
    }


def main(argv: list[str] | None = None) -> int:
    from eval import readonly

    ap = argparse.ArgumentParser(prog="python -m eval.diagnostics", description=__doc__.split("\n\n")[0])
    ap.add_argument("--project", required=True)
    ap.add_argument("--runs", type=int, default=300, help="shuffle runs")
    ap.add_argument("--split-runs", type=int, default=200)
    ap.add_argument("--fraction", type=float, default=0.7, help="share of map papers kept in each split")
    ap.add_argument("--k", type=int, default=None, help="citation-list threshold (default: the pipeline's)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--store", default=None, help="snapshot file to read (default: the app's)")
    args = ap.parse_args(argv)

    from pathlib import Path

    src = Path(args.store) if args.store else readonly.source_path()
    before = readonly.fingerprint(src)
    with readonly.isolated():
        project, papers = readonly.load_project(args.project, src)
        dims = project["dims"]
        k = args.k or default_k(papers)
        out = {
            "project": args.project,
            "papers": len(papers),
            "relevant": len(_relevant(papers)),
            "thresholds": thresholds(),
            "shuffleTest": shuffle_test(papers, dims, args.runs, args.seed),
            "splitTest": split_test(papers, dims, args.fraction, args.split_runs, args.seed),
            "citationRecall": citation_recall(papers, project["window"], k),
        }
    out["storeUnchanged"] = readonly.fingerprint(src) == before
    print(json.dumps(out, indent=2, default=lambda o: None if isinstance(o, float) and math.isnan(o) else str(o)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
