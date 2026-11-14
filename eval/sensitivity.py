"""Detection rate of the prior-work check (docs/IMPLEMENTATION_SPEC.md P6).

Cells of a built map that hold papers are known to be studied. For a sample of them the real prior-work
check is run as if each were an unstudied combination; the map's own papers are never candidates (as for
a real gap), so the check has to find other work on the combination. The share it finds is `s`, the
input the likelihood formula needs.

  python -m eval.sensitivity run --project <id> --n 30 [--seed 1] [--dry-run] [--store path] [--out dir]

Safety: the source project is read from the store file (read-only, eval/readonly.py) into an in-memory
scratch database; STORE_SNAPSHOT is pointed at a temp path and MONGODB_URI is cleared before anything
can save, and the file's hash is compared before and after. Only `eval/results/sensitivity_<id>.json`
is written. A live run spends money (about $0.80 OpenAlex + $0.30 model for 30 cells); `--dry-run`
makes no network or model call.

Rate definition: a cell counts as detected when the check's verdict is "closed" (some other paper
states both values, confirmed by the check). "partial" (only one side confirmed) and "open" are both
misses; `partial` is reported separately.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
from datetime import date
from itertools import combinations
from pathlib import Path
from typing import Any

from backend.pipeline import detect, tribunal
from backend.pipeline.base import StageContext, dim_name, dim_value_label, paper_values, value_kind
from backend.pipeline.coverage import wilson

RESULTS = Path(__file__).resolve().parent / "results"
# (name, min map papers, max map papers)
STRATA: list[tuple[str, int, int | None]] = [("1", 1, 1), ("2-3", 2, 3), ("4-9", 4, 9), ("10+", 10, None)]
MIN_CELLS_FOR_S = 10
# Per cell, from the spec: queries 1 + screening 2 + extraction 2-3 + second look and confirmation 3-4 +
# explanation 1 model calls; about 16 OpenAlex requests (8 searches plus neighbours' citation lists).
OPENALEX_PER_CELL = 16
LLM_PER_CELL = 10


def stratum_of(n: int) -> str:
    for name, lo, hi in STRATA:
        if n >= lo and (hi is None or n <= hi):
            return name
    raise ValueError(f"no stratum for {n} papers")


def _values(paper: dict[str, Any], dim: str) -> list[str]:
    """The paper's values of a dimension, as `find_cells` counts them (`paper_values`); a list-valued facet is tolerated."""
    v = (paper.get("facets") or {}).get(dim)
    if isinstance(v, (list, tuple)):
        paper = {**paper, "facets": {**paper["facets"], dim: v[0] if v else None}, "alsoFacets": {
            **(paper.get("alsoFacets") or {}), dim: [str(x) for x in v[1:]] + list((paper.get("alsoFacets") or {}).get(dim) or [])}}
    return [str(x) for x in paper_values(paper, dim)]


def cell_inventory(papers: list[dict[str, Any]], dims: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Every populated choice x choice cell of a usable pair of dimensions, with its number of map papers.

    Usable dimensions are those `detect.split_by_fill` keeps over the relevant papers; map papers are the
    relevant ones that state at least two values (as `StageContext.mapped_papers`).
    """
    relevant = [p for p in papers if p.get("relevant") is True]
    usable, _ = detect.split_by_fill(relevant, dims)
    on_map = [p for p in relevant if len(p.get("facets") or {}) >= 2]
    out: list[dict[str, Any]] = []
    for a, b in combinations(usable, 2):
        ka = {v["id"]: value_kind(v) for v in a["values"]}
        kb = {v["id"]: value_kind(v) for v in b["values"]}
        counts: dict[tuple[str, str], int] = {}
        for p in on_map:
            for va in _values(p, a["id"]):
                for vb in _values(p, b["id"]):
                    if ka.get(va) == "choice" and kb.get(vb) == "choice":
                        counts[(va, vb)] = counts.get((va, vb), 0) + 1
        for (va, vb), n in sorted(counts.items()):
            out.append({"cell": {a["id"]: va, b["id"]: vb}, "n": n, "stratum": stratum_of(n)})
    return out


def sample_cells(inventory: list[dict[str, Any]], n: int, seed: int = 1) -> list[dict[str, Any]]:
    """`n // 4` cells per stratum (the remainder goes one each to the first strata), fewer if a stratum is small.

    Deterministic for a given inventory and seed: each stratum is sorted before a seeded draw.
    """
    rng = random.Random(seed)
    base, extra = divmod(n, len(STRATA))
    chosen: list[dict[str, Any]] = []
    for i, (name, _lo, _hi) in enumerate(STRATA):
        pool = sorted((c for c in inventory if c["stratum"] == name), key=lambda c: sorted(c["cell"].items()))
        quota = base + (1 if i < extra else 0)
        chosen += rng.sample(pool, min(quota, len(pool)))
    return chosen


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Per-stratum counts, rates with Wilson intervals, and `s`. Rows with an error are counted apart."""
    strata: dict[str, dict[str, Any]] = {}
    for name, _lo, _hi in STRATA:
        mine = [r for r in rows if r["stratum"] == name]
        done = [r for r in mine if not r.get("error")]
        strata[name] = _rate([r["verdict"] for r in done], len(mine) - len(done))
    return {"strata": strata, "s": choose_s(rows)}


def _rate(verdicts: list[str], errors: int = 0) -> dict[str, Any]:
    n, closed = len(verdicts), sum(v == "closed" for v in verdicts)
    low, high = wilson(closed, n)
    return {
        "n": n, "closed": closed, "partial": sum(v == "partial" for v in verdicts),
        "open": sum(v == "open" for v in verdicts), "errors": errors,
        "rate": closed / n if n else None, "low": low if n else None, "high": high if n else None,
    }


def choose_s(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The 1-paper stratum's rate; the strata 1-3 pooled when it has under 10 cells."""
    ok = [r for r in rows if not r.get("error")]
    one = [r["verdict"] for r in ok if r["stratum"] == "1"]
    if len(one) >= MIN_CELLS_FOR_S:
        return {**_rate(one), "basis": "stratum 1"}
    pooled = [r["verdict"] for r in ok if r["stratum"] in ("1", "2-3")]
    basis = "strata 1 and 2-3 pooled (stratum 1 has under 10 cells)"
    if len(pooled) < MIN_CELLS_FOR_S:
        basis += f"; only {len(pooled)} cells, too few to rely on"
    return {**_rate(pooled), "basis": basis}


# ── Dry run ──────────────────────────────────────────────────────────────────


def plan(sample: list[dict[str, Any]]) -> dict[str, Any]:
    k = len(sample)
    by = {name: sum(c["stratum"] == name for c in sample) for name, _l, _h in STRATA}
    return {"cells": k, "byStratum": by, "total": {"openalex": k * OPENALEX_PER_CELL, "llm": k * LLM_PER_CELL}}


def print_plan(project_id: str, inventory: list[dict[str, Any]], p: dict[str, Any]) -> None:
    from eval import backtest

    avail = {name: sum(c["stratum"] == name for c in inventory) for name, _l, _h in STRATA}
    print(f"Project {project_id}: {len(inventory)} populated choice x choice cells; sampling {p['cells']}")
    for name, _l, _h in STRATA:
        print(f"  stratum {name:5s} {p['byStratum'][name]:3d} sampled of {avail[name]:3d} available")
    t = p["total"]
    print(f"  {'prior-work checks':28s} OpenAlex requests <= {t['openalex']:5d}   LLM calls <= {t['llm']:5d}")
    c = backtest.estimate_cost(t)
    print(
        f"  estimated cost (upper bound): LLM ${c['llm']:.2f} + OpenAlex ${c['openalex']:.2f} = ${c['total']:.2f}; "
        f"OpenAlex alone is {c['openalexDays']:.1f} day(s) of the ${backtest.OPENALEX_DAILY_BUDGET_USD:.0f}/day free budget"
    )
    print(
        f"    (rates measured on one real 600-paper build: ${backtest.LLM_USD_PER_CALL}/LLM call, "
        f"${backtest.OPENALEX_USD_PER_REQUEST}/OpenAlex request; cached answers cost nothing)"
    )


# ── Live run ─────────────────────────────────────────────────────────────────


async def _noop(kind: str, data: dict[str, Any]) -> None:
    return None


def _scratch_db(project: dict[str, Any], papers: list[dict[str, Any]]):
    import mongomock

    from backend.store import mongo

    db = mongomock.MongoClient().db
    mongo.use_db(db)
    db.projects.insert_one(dict(project))
    if papers:
        db.papers.insert_many([dict(p) for p in papers])
    return db


def synthetic_gap(project_id: str, cell: dict[str, str]) -> dict[str, Any]:
    gid = detect.gap_id(project_id, "sensitivity|" + "|".join(f"{a}={b}" for a, b in sorted(cell.items())))
    return {
        "_id": gid, "id": gid, "projectId": project_id, "kind": "empty-cell", "cell": dict(cell), "cells2d": True,
        "verdict": "unverified", "detectorScore": 0.5, "feasibility": 0.5, "rank": 0.0, "dismissed": None,
    }


async def run_checks(ctx: StageContext, sample: list[dict[str, Any]], concurrency: int = 3, check=None) -> list[dict[str, Any]]:
    """Run the prior-work check on each sampled cell as if it were a gap; one row per cell."""
    check = check or tribunal.check_gap
    map_papers = ctx.mapped_papers()
    cache: dict[str, dict] = {}
    sem = asyncio.Semaphore(concurrency)
    labels = lambda cell: [dim_value_label(ctx.dims, d, v) for d, v in cell.items()]  # noqa: E731

    async def one(c: dict[str, Any]) -> dict[str, Any]:
        gap = synthetic_gap(ctx.project_id, c["cell"])
        ctx.db.gaps.replace_one({"_id": gap["_id"]}, gap, upsert=True)
        row: dict[str, Any] = {
            "cell": " x ".join(labels(c["cell"])), "cellIds": c["cell"], "mapPapers": c["n"], "stratum": c["stratum"],
        }
        async with sem:
            try:
                await check(ctx, gap, map_papers, cache)
            except Exception as e:  # noqa: BLE001 - one failed cell must not lose the others
                return {**row, "verdict": None, "closingPapers": None, "candidatesRead": None, "error": f"{type(e).__name__}: {e}"}
        done = ctx.db.gaps.find_one({"_id": gap["_id"]}) or {}
        cands = (done.get("tribunal") or {}).get("candidates") or []
        return {
            **row, "verdict": done.get("verdict"),
            "closingPapers": sum(1 for x in cands if x.get("match") == "closes"),
            "candidatesRead": len(cands), "candidateIds": [x["id"] for x in cands],
        }

    return list(await asyncio.gather(*(one(c) for c in sample)))


def write_result(out_dir: Path, project_id: str, meta: dict[str, Any], rows: list[dict[str, Any]]) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"sensitivity_{project_id}.json"
    path.write_text(json.dumps({**meta, "rows": rows, **summarize(rows)}, indent=2, ensure_ascii=False))
    return path


# ── CLI ──────────────────────────────────────────────────────────────────────


def main(argv: list[str] | None = None) -> int:
    from eval import readonly

    ap = argparse.ArgumentParser(prog="python -m eval.sensitivity", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run", help="measure the detection rate on cells of a built map")
    run.add_argument("--project", required=True)
    run.add_argument("--n", type=int, default=30, help="cells to sample (default 30)")
    run.add_argument("--seed", type=int, default=1)
    run.add_argument("--dry-run", action="store_true", help="print the planned requests and stop (no network, no model)")
    run.add_argument("--store", default=None, help="snapshot file to read (default: the app's)")
    run.add_argument("--out", default=str(RESULTS), help="results directory")
    args = ap.parse_args(argv)

    src = Path(args.store) if args.store else readonly.source_path()
    before = readonly.fingerprint(src)
    with readonly.isolated():
        project, papers = readonly.load_project(args.project, src)
        inventory = cell_inventory(papers, project["dims"])
        sample = sample_cells(inventory, args.n, args.seed)
        p = plan(sample)
        if args.dry_run:
            print_plan(args.project, inventory, p)
            if readonly.fingerprint(src) != before:
                print("error: the store file changed", file=sys.stderr)
                return 1
            return 0
        if not sample:
            print("error: the map has no populated choice x choice cells", file=sys.stderr)
            return 2

        from backend.config import get_settings
        from backend.llm.router import get_router
        from backend.sources.openalex import get_openalex

        db = _scratch_db(project, papers)
        ctx = StageContext(
            project=db.projects.find_one({"_id": args.project}), db=db, llm=get_router(), openalex=get_openalex(),
            settings=get_settings(), emit=_noop,
        )
        print_plan(args.project, inventory, p)
        rows = asyncio.run(run_checks(ctx, sample))
    unchanged = readonly.fingerprint(src) == before
    meta = {
        "project": args.project, "n": args.n, "seed": args.seed, "sampled": len(sample), "ranOn": date.today().isoformat(),
        "inventory": {name: sum(c["stratum"] == name for c in inventory) for name, _l, _h in STRATA},
        "rate": "share of cells whose check verdict is 'closed' (some other paper confirmed to state both values)",
        "storeUnchanged": unchanged,
    }
    path = write_result(Path(args.out), args.project, meta, rows)
    res = summarize(rows)
    print(f"wrote {path}")
    for name, r in res["strata"].items():
        rate = "n/a" if r["rate"] is None else f"{r['rate']:.2f} [{r['low']:.2f}, {r['high']:.2f}]"
        print(f"  stratum {name:5s} n={r['n']:3d} closed={r['closed']:3d} partial={r['partial']:3d} open={r['open']:3d} rate {rate}")
    s = res["s"]
    print(f"  s = {s['rate']} ({s['basis']})")
    if not unchanged:
        print("error: the store file changed", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
