"""Forecasting backtest (PLAN.md §4 items 2-6).

An episode freezes the literature at a cutoff T, runs the pipeline on it, and
checks every predicted unstudied combination against papers published after T.
A combination is "filled" when a later paper's extracted facets cover the cell
(the same structured matching the prior-work check uses). Baselines and
ablations are scored by exactly the same check.

  python -m eval.backtest run eval/episodes/<name>.json [--horizon-months 24]
        [--baselines legacy,plain,linkpred] [--ablations no-prior-work,...]
        [--model-cutoff] [--dry-run]
  python -m eval.backtest summarize

Builds run in-process against the configured database; no server is needed.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import csv
import hashlib
import json
import math
import statistics
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Iterator

from backend.config import get_settings
from backend.jobs import runner
from backend.llm.router import LLMRouter, get_router, set_router
from backend.pipeline import extract as extract_mod
from backend.pipeline import recheck, tribunal
from backend.pipeline.base import StageContext, dim_value_label
from backend.pipeline.confidence import gap_probability, load_likelihood, p_before_check
from backend.pipeline.harvest import title_only_max, year_bands
from backend.sources.openalex import get_openalex
from backend.store.mongo import get_db
from eval import metrics
from eval.baselines import BASELINES, run_baseline, strong
from eval.baselines import ablations as abl
from eval.baselines.common import BaselineEnv, Cell, cell_key, covered_keys

RESULTS = Path(__file__).resolve().parent / "results"
EPISODES = Path(__file__).resolve().parent / "episodes"
STAGES = ["harvest", "screen", "extract", "coverage", "detect", "tribunal", "confidence"]
ABLATION_STAGES = [abl.HARVEST_STAGE if s == "harvest" else s for s in STAGES]
OPINION_STAGES = [abl.TRIBUNAL_STAGE, "confidence"]
BINS = 10


# ── Episodes ─────────────────────────────────────────────────────────────────


@dataclass
class Episode:
    name: str
    topic: str
    goal: str
    dims: list[dict[str, Any]]
    window: tuple[int, int]
    cutoff: date
    horizon_months: int | None = None
    description: str = ""

    @property
    def window_end(self) -> int:
        """The map covers every year up to the cutoff's; the search date filter does the exact cut."""
        return max(self.window[0], min(self.window[1], self.cutoff.year))


def load_episode(path: str | Path) -> Episode:
    raw = json.loads(Path(path).read_text())
    ep = Episode(
        name=raw["name"],
        topic=raw["topic"],
        goal=raw.get("goal", ""),
        dims=raw["dims"],
        window=(int(raw["window"][0]), int(raw["window"][1])),
        cutoff=date.fromisoformat(raw["cutoff"]),
        horizon_months=raw.get("horizonMonths"),
        description=raw.get("description", ""),
    )
    if len(ep.dims) < 2 or any(len(d["values"]) < 2 for d in ep.dims):
        raise ValueError(f"{ep.name}: an episode needs at least two dimensions with two values each")
    if ep.window[0] >= ep.cutoff.year:
        raise ValueError(f"{ep.name}: the window must start before the cutoff")
    return ep


def add_months(d: date, months: int) -> date:
    y, m = divmod(d.year * 12 + d.month - 1 + months, 12)
    first = date(y, m + 1, 1)
    nxt = date(y + (m + 1) // 12, (m + 1) % 12 + 1, 1)
    return first.replace(day=min(d.day, (nxt - first).days))


# ── Running builds ───────────────────────────────────────────────────────────


@contextlib.contextmanager
def using_router(router: LLMRouter) -> Iterator[None]:
    previous = get_router()
    set_router(router)
    try:
        yield
    finally:
        set_router(previous)


def create_project(ep: Episode, suffix: str) -> str:
    """A project document for the episode, built from its definition (no scoping step)."""
    db = get_db()
    pid = f"bt-{ep.name}-{suffix}"
    for coll in ("papers", "gaps", "candidates", "jobs", "build_events"):
        db[coll].delete_many({"projectId": pid})
    db.projects.replace_one(
        {"_id": pid},
        {
            "_id": pid,
            "userId": "backtest",
            "topic": ep.topic,
            "goal": ep.goal,
            "window": [ep.window[0], ep.window_end],
            "status": "building",
            "dims": ep.dims,
            "implausible": [],
            "createdOn": date.today().isoformat(),
            "coverage": 0,
            "extraction": None,
            "seed": 0,
            "demo": False,
            "sinceLastVisit": [],
        },
        upsert=True,
    )
    return pid


async def run_build(pid: str, until: str, stages: list[str]) -> None:
    build_id = runner.start_build(pid, until=until, stages=stages)
    task = runner._tasks.get(build_id)
    if task is not None:
        await task
    job = get_db().jobs.find_one({"_id": build_id})
    if not job or job["state"] != "done":
        raise RuntimeError(f"build for {pid} did not finish: {(job or {}).get('error', 'unknown error')}")


def predictions_from_db(pid: str, dims: list[dict[str, Any]], order: str = "rank") -> list[dict[str, Any]]:
    """Predicted unstudied combinations of a built project, best first."""
    gaps = [
        g
        for g in get_db().gaps.find({"projectId": pid, "kind": "empty-cell"})
        if len(g.get("cell") or {}) == 2 and not g.get("dismissed")
    ]
    field = "rank" if order == "rank" else "detectorScore"
    gaps.sort(key=lambda g: (-(g.get(field) or 0.0), g["_id"]))
    out = []
    for i, g in enumerate(gaps, 1):
        cell = g["cell"]
        out.append(
            {
                "rank": i,
                "key": cell_key(cell, dims),
                "cell": cell,
                "labels": " × ".join(dim_value_label(dims, d, v) for d, v in cell.items()),
                "pOpen": gap_probability(g),
                "verdict": g.get("verdict"),
                "detectorScore": g.get("detectorScore"),
                "studiedAtT": g.get("verdict") == "closed",
                "expected": g.get("expected"),
                "closingPapers": g.get("closingPapers"),
            }
        )
    return out


def predictions_from_cells(cells: list[Cell], dims: list[dict[str, Any]], closed: set[str], covered: set[str]) -> list[dict[str, Any]]:
    out = []
    for i, cell in enumerate(cells, 1):
        key = cell_key(cell, dims)
        out.append(
            {
                "rank": i,
                "key": key,
                "cell": cell,
                "labels": " × ".join(dim_value_label(dims, d, v) for d, v in cell.items()),
                "pOpen": None,
                "verdict": None,
                "detectorScore": None,
                "studiedAtT": key in closed or key in covered,
            }
        )
    return out


# ── Ground truth ─────────────────────────────────────────────────────────────


# Bump when the matching that decides whether a later paper fills a cell changes.
MATCHER_VERSION = "second-look-confirm-1"


def dims_hash(dims: list[dict[str, Any]]) -> str:
    return hashlib.sha1(json.dumps(dims, sort_keys=True).encode()).hexdigest()


class GroundTruth:
    """Which cells a paper published in (T, T+horizon] fills, and when. Cached in a JSON file."""

    def __init__(self, ep: Episode, end: date, llm: Any, openalex: Any, path: Path, concurrency: int = 3):
        self.ep, self.end, self.llm, self.openalex, self.path = ep, end, llm, openalex, path
        self.sem = asyncio.Semaphore(concurrency)
        self.status: dict[str, dict[str, Any]] = {}
        self.extractions: dict[str, dict[str, Any]] = {}
        if path.exists():
            saved = json.loads(path.read_text())
            same = saved.get("end") == end.isoformat() and saved.get("cutoff") == ep.cutoff.isoformat()
            if same and (saved.get("dimsHash"), saved.get("matcher")) == (dims_hash(ep.dims), MATCHER_VERSION):
                self.status = saved.get("cells", {})
            elif same:
                print(f"[{ep.name}] ground-truth cache ignored: the dimensions or the matching changed")
        project = {"_id": f"gt-{ep.name}", "topic": ep.topic, "dims": ep.dims, "window": [ep.cutoff.year, end.year]}
        self.ctx = StageContext(
            project=project, db=get_db(), llm=llm, openalex=openalex, settings=get_settings(), emit=_noop
        )

    def _date(self, p: dict[str, Any]) -> str:
        return p.get("publicationDate") or f"{p.get('year') or 0}-07-01"

    async def _later_papers(self, queries: list[str]) -> list[dict[str, Any]]:
        t, end = self.ep.cutoff.isoformat(), self.end.isoformat()

        async def one(q: str, mode: str) -> list[dict[str, Any]]:
            try:
                return await self.openalex.search(q, mode=mode, years=(self.ep.cutoff.year, self.end.year), until=end, per_page=25)
            except Exception:
                return []

        found: dict[str, dict[str, Any]] = {}
        for batch in await asyncio.gather(*(one(q, m) for q in queries for m in ("keyword", "semantic"))):
            for p in batch:
                if t < self._date(p) <= end:
                    found.setdefault(p["id"], p)
        return list(found.values())

    async def resolve(self, key: str, cell: Cell) -> dict[str, Any]:
        if key in self.status:
            return self.status[key]
        async with self.sem:
            labels = tribunal.cell_labels(self.ep.dims, cell)
            queries = await tribunal.write_queries(self.llm, labels, self.ep.topic)
            later = await self._later_papers(queries)
            ranked = tribunal.rank_candidates(later, labels, self.ep.topic, set())
            extractions = await tribunal.extract_cached(self.ctx, self.extractions, ranked)
            # Same matching as the prior-work check, second look included, so a later paper that
            # states both ideas is not missed because the extraction assigned only one value.
            extractions = [dict(e) for e in extractions]
            kinds = await recheck.read_and_match(self.llm, self.ep.dims, cell, ranked, extractions, self.ep.topic, confirm=True)
            closing = [p for p, k in zip(ranked, kinds) if k == "closes"]
        dates = sorted(self._date(p) for p in closing)
        self.status[key] = {
            "cell": cell,
            "filled": bool(closing),
            "fillDate": dates[0] if dates else None,
            "fillingPapers": [
                {"id": p["id"], "title": p["title"], "date": self._date(p)}
                for p in sorted(closing, key=lambda p: self._date(p))[:5]
            ],
            "laterPapersChecked": len(ranked),
            "queries": queries,
        }
        return self.status[key]

    async def resolve_all(self, cells: dict[str, Cell]) -> None:
        await asyncio.gather(*(self.resolve(k, c) for k, c in cells.items()))
        self.save()

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(
                {
                    "cutoff": self.ep.cutoff.isoformat(),
                    "end": self.end.isoformat(),
                    "dimsHash": dims_hash(self.ep.dims),
                    "matcher": MATCHER_VERSION,
                    "cells": self.status,
                },
                indent=2,
                ensure_ascii=False,
            )
        )


async def _noop(kind: str, data: dict[str, Any]) -> None:
    return None


# ── Scoring ──────────────────────────────────────────────────────────────────


def attach_truth(preds: list[dict[str, Any]], gt: GroundTruth) -> list[dict[str, Any]]:
    out = []
    for p in preds:
        st = gt.status.get(p["key"])
        row = dict(p)
        row["filled"] = None if st is None else bool(st["filled"])
        row["fillDate"] = None if st is None else st["fillDate"]
        out.append(row)
    return out


def score_method(preds: list[dict[str, Any]], cutoff: date, k: int = 5) -> dict[str, Any]:
    """Hit@k, Precision@k (also with already-studied cells removed), time-to-fill and calibration."""
    keys = [p["key"] for p in preds]
    filled = {p["key"] for p in preds if p["filled"]}
    novel = [p["key"] for p in preds if not p["studiedAtT"]]
    top = preds[:k]
    ttf = [
        d
        for p in top
        if p["filled"] and (d := metrics.time_to_fill(cutoff, [p["fillDate"]])) is not None
    ]
    points = [[p["pOpen"], 0 if p["filled"] else 1, p["key"]] for p in preds if p["pOpen"] is not None and p["filled"] is not None]
    out: dict[str, Any] = {
        "k": k,
        "n_predictions": len(preds),
        "hit_at_k": metrics.hit_at_k(keys, filled, k),
        "precision_at_k": metrics.precision_at_k(keys, filled, k),
        "hit_at_k_novel": metrics.hit_at_k(novel, filled, k),
        "precision_at_k_novel": metrics.precision_at_k(novel, filled, k),
        "n_filled_top_k": len(ttf),
        "ttf_days": ttf,
        "median_ttf_days": statistics.median(ttf) if ttf else None,
        "n_calibrated": len(points),
        "calibration": points,
        "brier": None,
        "ece": None,
        "reliability": None,
    }
    if points:
        probs, outcomes = [x[0] for x in points], [x[1] for x in points]
        out.update(brier=metrics.brier_score(probs, outcomes), ece=metrics.expected_calibration_error(probs, outcomes, BINS))
        out["reliability"] = reliability_data(probs, outcomes)
    return out


def reliability_data(probs: list[float], outcomes: list[int]) -> dict[str, list]:
    centers, observed, counts = metrics.reliability_curve(probs, outcomes, BINS)
    return {
        "centers": [float(c) for c in centers],
        "observed": [None if math.isnan(o) else float(o) for o in observed],
        "counts": [int(c) for c in counts],
    }


def write_predictions_csv(path: Path, preds: list[dict[str, Any]], cutoff: date) -> None:
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rank", "cell", "labels", "p_open", "verdict", "studied_at_cutoff", "detector_score", "filled", "fill_date", "days_to_fill", "expected", "closing_papers"])
        for p in preds:
            days = metrics.time_to_fill(cutoff, [p["fillDate"]]) if p.get("fillDate") else None
            w.writerow(
                [
                    p["rank"],
                    p["key"],
                    p["labels"],
                    "" if p["pOpen"] is None else round(p["pOpen"], 4),
                    p["verdict"] or "",
                    int(p["studiedAtT"]),
                    "" if p["detectorScore"] is None else round(p["detectorScore"], 4),
                    "" if p["filled"] is None else int(p["filled"]),
                    p["fillDate"] or "",
                    "" if days is None else int(days),
                    "" if p.get("expected") is None else round(float(p["expected"]), 4),
                    "" if p.get("closingPapers") is None else int(p["closingPapers"]),
                ]
            )


# ── Episode runner ───────────────────────────────────────────────────────────


def _before_cutoff(p: dict[str, Any], cutoff: date) -> bool:
    """Dated on or before the cutoff; an undated paper counts only if its year is before the cutoff year."""
    if p.get("publicationDate"):
        return p["publicationDate"] <= cutoff.isoformat()
    return (p.get("year") or 0) < cutoff.year


async def run_episode(
    ep: Episode,
    *,
    out_root: Path = RESULTS,
    horizon_months: int = 24,
    baselines: list[str] = (),  # type: ignore[assignment]
    ablations: list[str] = (),  # type: ignore[assignment]
    k: int = 5,
    gt_top: int = 10,
    leakage: LLMRouter | None = None,
    plain_llm: LLMRouter | None = None,
    log=print,
) -> dict[str, Any]:
    """Run the pipeline, ablations and baselines on one episode and write eval/results/<episode>/.

    `plain_llm` is the router for the plain-LLM baseline (the CLI passes the strong-model router, see
    baselines/strong.py). Under `leakage` it is ignored: the plain baseline then uses the leakage model.
    None means the same router as the pipeline (tests only).
    """
    horizon = ep.horizon_months or horizon_months
    end = add_months(ep.cutoff, horizon)
    out_dir = out_root / ep.name / ("leakage" if leakage is not None else "")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "episode.json").write_text(json.dumps({**json.loads(json.dumps(ep.__dict__, default=str)), "horizonMonths": horizon}, indent=2))

    truth_llm = get_router()
    experiment_llm = leakage if leakage is not None else truth_llm
    until = ep.cutoff.isoformat()
    variant = "leakage" if leakage is not None else "standard"
    methods: dict[str, list[dict[str, Any]]] = {}

    with using_router(experiment_llm), abl.replacement_stages():
        main = create_project(ep, variant)
        log(f"[{ep.name}] building the map and checking prior work up to {until}")
        await run_build(main, until, STAGES)
        methods["pipeline"] = predictions_from_db(main, ep.dims)
        map_papers = [p for p in get_db().papers.find({"projectId": main, "relevant": True}) if len(p.get("facets") or {}) >= 2]
        late = [p["id"] for p in map_papers if not _before_cutoff(p, ep.cutoff)]
        assert not late, f"map contains papers from after the cutoff, or undated ones from the cutoff year: {late[:5]}"
        closed = {p["key"] for p in methods["pipeline"] if p["studiedAtT"]}
        covered = covered_keys(ep.dims, map_papers)

        for name in ablations:
            log(f"[{ep.name}] ablation {name}")
            if name == "no-prior-work":
                ranked = predictions_from_db(main, ep.dims, order="detector")
                params = load_likelihood()
                p0 = abl.no_check_p_open()
                checked = {p["key"] for p in methods["pipeline"] if p["pOpen"] is not None}
                for p in ranked:
                    # Measured parameters: P0 from the cell's own expected count; otherwise the fixed prior.
                    own = p0 if params is None else p_before_check(float(p.get("expected") or 0), params["pi0"])
                    p["pOpen"] = own if p["key"] in checked else None
                methods["ablation:no-prior-work"] = ranked
            elif name == "citation-sampling":
                pid = create_project(ep, f"{variant}-citations")
                await run_build(pid, until, ABLATION_STAGES)
                methods["ablation:citation-sampling"] = predictions_from_db(pid, ep.dims)
            elif name == "llm-opinion":
                pid = f"bt-{ep.name}-{variant}-opinion"
                abl.clone_project(get_db(), main, pid)
                await run_build(pid, until, OPINION_STAGES)
                methods["ablation:llm-opinion"] = predictions_from_db(pid, ep.dims)
            else:
                raise KeyError(f"unknown ablation {name!r}; choose from {', '.join(abl.ABLATIONS)}")

        env = BaselineEnv(
            topic=ep.topic, goal=ep.goal, dims=ep.dims, window=(ep.window[0], ep.window_end), until=until,
            llm=experiment_llm, openalex=get_openalex(), map_papers=map_papers,
        )
        baseline_models: dict[str, Any] = {}
        for name in baselines:
            log(f"[{ep.name}] baseline {name}")
            if name == "plain" and plain_llm is not None and leakage is None:
                env.llm = plain_llm
            cells = await run_baseline(name, env, limit=10)
            if name in ("legacy", "plain"):
                baseline_models[name] = strong.describe(env.llm)
            env.llm = experiment_llm
            methods[f"baseline:{name}"] = predictions_from_cells(cells, ep.dims, closed, covered)

    # Ground truth always uses the standard model: it reads papers after T, so it cannot leak.
    gt = GroundTruth(ep, end, truth_llm, get_openalex(), out_dir / "ground_truth.json")
    wanted: dict[str, Cell] = {}
    for preds in methods.values():
        for p in preds[: max(gt_top, k)]:
            wanted[p["key"]] = p["cell"]
        for p in preds:
            if p["pOpen"] is not None:
                wanted[p["key"]] = p["cell"]
    log(f"[{ep.name}] reading papers published {ep.cutoff} to {end} for {len(wanted)} cells")
    await gt.resolve_all(wanted)

    results: dict[str, Any] = {
        "episode": ep.name,
        "variant": variant,
        "topic": ep.topic,
        "cutoff": ep.cutoff.isoformat(),
        "horizonEnd": end.isoformat(),
        "horizonMonths": horizon,
        "censored": end > date.today(),
        "leakageModel": getattr(leakage, "model_id", None),
        "baselineModels": baseline_models,
        "mapPapers": len(map_papers),
        "methods": {},
    }
    for name, preds in methods.items():
        scored = attach_truth(preds, gt)
        results["methods"][name] = {"metrics": score_method(scored, ep.cutoff, k), "predictions": scored}
        write_predictions_csv(out_dir / f"predictions_{name.replace(':', '_')}.csv", scored, ep.cutoff)
    (out_dir / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    return results


# ── Summary ──────────────────────────────────────────────────────────────────

COLUMNS = [
    "episode", "variant", "method", "n_predictions", "hit_at_5", "precision_at_5", "hit_at_5_novel",
    "precision_at_5_novel", "median_days_to_fill", "n_filled_top5", "brier", "ece", "n_calibrated",
]


def _row(episode: str, variant: str, method: str, m: dict[str, Any]) -> dict[str, Any]:
    return {
        "episode": episode, "variant": variant, "method": method, "n_predictions": m["n_predictions"],
        "hit_at_5": m["hit_at_k"], "precision_at_5": m["precision_at_k"], "hit_at_5_novel": m["hit_at_k_novel"],
        "precision_at_5_novel": m["precision_at_k_novel"], "median_days_to_fill": m["median_ttf_days"],
        "n_filled_top5": m["n_filled_top_k"], "brier": m["brier"], "ece": m["ece"], "n_calibrated": m["n_calibrated"],
    }


def _mean(xs: list[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def summarize(results_dir: Path = RESULTS) -> list[dict[str, Any]]:
    """Per-episode rows plus pooled rows (mean over episodes; Brier and reliability over all pooled gaps)."""
    files = sorted(results_dir.glob("*/results.json")) + sorted(results_dir.glob("*/leakage/results.json"))
    runs = [json.loads(f.read_text()) for f in files]
    rows: list[dict[str, Any]] = []
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for run in runs:
        for method, body in run["methods"].items():
            rows.append(_row(run["episode"], run["variant"], method, body["metrics"]))
            grouped.setdefault((run["variant"], method), []).append(body["metrics"])
    reliability_rows: list[list[Any]] = []
    for (variant, method), ms in sorted(grouped.items()):
        points = [pt for m in ms for pt in m["calibration"]]
        ttf = [d for m in ms for d in m["ttf_days"]]
        pooled = {
            "episode": f"ALL ({len(ms)})", "variant": variant, "method": method,
            "n_predictions": sum(m["n_predictions"] for m in ms),
            "hit_at_5": _mean([m["hit_at_k"] for m in ms]),
            "precision_at_5": _mean([m["precision_at_k"] for m in ms]),
            "hit_at_5_novel": _mean([m["hit_at_k_novel"] for m in ms]),
            "precision_at_5_novel": _mean([m["precision_at_k_novel"] for m in ms]),
            "median_days_to_fill": statistics.median(ttf) if ttf else None,
            "n_filled_top5": len(ttf), "brier": None, "ece": None, "n_calibrated": len(points),
        }
        if points:
            probs, outcomes = [p[0] for p in points], [p[1] for p in points]
            pooled["brier"] = metrics.brier_score(probs, outcomes)
            pooled["ece"] = metrics.expected_calibration_error(probs, outcomes, BINS)
            rel = reliability_data(probs, outcomes)
            reliability_rows += [[variant, method, c, o, n] for c, o, n in zip(rel["centers"], rel["observed"], rel["counts"])]
        rows.append(pooled)

    results_dir.mkdir(parents=True, exist_ok=True)

    def cell(v: Any) -> str:
        return "" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))

    with (results_dir / "summary.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        w.writerows([[cell(r[c]) for c in COLUMNS] for r in rows])
    with (results_dir / "reliability.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "method", "bin_center", "observed_open_rate", "count"])
        w.writerows([[v, m, f"{c:.2f}", cell(o), n] for v, m, c, o, n in reliability_rows])
    head = ["Episode", "Variant", "Method", "Hit@5", "P@5", "P@5 novel", "Median days to fill", "Brier", "ECE", "n cal."]
    lines = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    for r in rows:
        vals = [r["episode"], r["variant"], r["method"], cell(r["hit_at_5"]), cell(r["precision_at_5"]),
                cell(r["precision_at_5_novel"]), cell(r["median_days_to_fill"]), cell(r["brier"]), cell(r["ece"]), cell(r["n_calibrated"])]
        lines.append("| " + " | ".join(vals) + " |")
    notes = (
        "\nP@5 novel leaves out cells that were already studied at the cutoff (found by the prior-work check or "
        "already on the map) before taking the top 5. Pooled rows average Hit@5 and P@5 over episodes; Brier, ECE "
        "and the reliability bins pool every checked gap (outcome 1 = still open at the end of the horizon).\n"
    )
    (results_dir / "summary.md").write_text("\n".join(lines) + "\n" + notes)
    return rows


# ── Dry run ──────────────────────────────────────────────────────────────────


def plan(ep: Episode, horizon_months: int, baselines: list[str], ablations: list[str], gt_top: int = 10) -> dict[str, Any]:
    """Upper-bound request counts for one episode (cached responses make real runs cheaper)."""
    s = get_settings()
    bands = len(year_bands((ep.window[0], ep.window_end)))
    found = int(1.5 * s.target_papers)
    relevant = int(0.7 * found)
    top = s.tribunal_top_k
    # Citation-list step at the end of screening: up to 300 works fetched 50 per request, screened 20 per call.
    cited_oa, cited_llm = math.ceil(300 / 50), math.ceil(300 / 20)
    harvest_oa = s.max_subqueries * bands * 2 + 20 + math.ceil(20 * 15 / 50) + cited_oa
    harvest_llm = 1 + cited_llm
    map_llm = math.ceil(found / 20) + math.ceil(relevant / 10)
    # Papers without an abstract (up to TITLE_ONLY_MAX) are screened and read from their titles too.
    map_llm += math.ceil(title_only_max() / 20) + math.ceil(title_only_max() / 10)
    # Detection also reads again the papers that state one value of a candidate combination
    # (about 225 questions, 8 per call, on a 277-paper map). The prior-work check screens its
    # candidates (2 calls per gap) asks half-matching ones about the other value (about 2) and confirms the assigned side of closing ones (2).
    detect_llm = 1 + math.ceil(relevant * 0.5 / 100) + math.ceil(relevant * 0.8 / 8)
    check_oa, check_llm = top * (5 * 2 + 6), top * (8 + 2)
    build = {"openalex": harvest_oa + check_oa, "llm": harvest_llm + map_llm + detect_llm + check_llm}
    parts = {"pipeline build": dict(build)}
    for name in ablations:
        if name == "citation-sampling":
            parts["ablation citation-sampling"] = {"openalex": s.max_subqueries * 2 + 26 + check_oa, "llm": build["llm"]}
        elif name == "llm-opinion":
            parts["ablation llm-opinion"] = {"openalex": check_oa, "llm": top * 2}
        elif name == "no-prior-work":
            parts["ablation no-prior-work"] = {"openalex": 0, "llm": 0}
    for name in baselines:
        parts[f"baseline {name}"] = {"openalex": {"legacy": 1}.get(name, 0), "llm": {"legacy": 2, "plain": 1}.get(name, 0)}
    cells = (1 + len(baselines) + len([a for a in ablations if a != "no-prior-work"])) * gt_top
    parts["ground truth"] = {"openalex": cells * 10, "llm": cells * (5 + 2)}
    total = {k: sum(p[k] for p in parts.values()) for k in ("openalex", "llm")}
    return {
        "episode": ep.name, "cutoff": ep.cutoff.isoformat(),
        "horizonEnd": add_months(ep.cutoff, ep.horizon_months or horizon_months).isoformat(),
        "parts": parts, "total": total,
    }


# Measured on one real 600-paper build: about $0.18 of LLM spend (Claude Haiku 5.5 via OpenRouter) for
# 150-200 calls (taken as 175) and about $0.17 of OpenAlex spend for ~100 searches.
LLM_USD_PER_CALL = round(0.18 / 175, 5)
OPENALEX_USD_PER_REQUEST = 0.0017
OPENALEX_DAILY_BUDGET_USD = 1.0


def estimate_cost(total: dict[str, int]) -> dict[str, float]:
    """Dollar estimate for planned request counts, from the measured per-request rates above."""
    llm = total["llm"] * LLM_USD_PER_CALL
    oa = total["openalex"] * OPENALEX_USD_PER_REQUEST
    return {"llm": llm, "openalex": oa, "total": llm + oa, "openalexDays": oa / OPENALEX_DAILY_BUDGET_USD}


# ── CLI ──────────────────────────────────────────────────────────────────────


def _names(value: str, allowed: tuple[str, ...] | list[str]) -> list[str]:
    if not value:
        return []
    names = list(allowed) if value == "all" else [n.strip() for n in value.split(",") if n.strip()]
    bad = [n for n in names if n not in allowed]
    if bad:
        raise SystemExit(f"unknown name(s) {', '.join(bad)}; choose from {', '.join(allowed)}")
    return names


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m eval.backtest", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run", help="run one episode")
    run.add_argument("episode", help="path to an episode JSON file (eval/episodes/<name>.json)")
    run.add_argument("--horizon-months", type=int, default=24)
    run.add_argument("--baselines", default="", help=f"comma list or 'all': {', '.join(BASELINES)}")
    run.add_argument("--ablations", default="", help=f"comma list or 'all': {', '.join(abl.ABLATIONS)}")
    run.add_argument("--model-cutoff", action="store_true", help="use the open model from LEAKAGE_* (leakage control)")
    run.add_argument("--force", action="store_true", help="with --model-cutoff: run even if the model may know the future")
    run.add_argument("--gt-top", type=int, default=10, help="score the top N cells of every method (default 10)")
    run.add_argument("--out", default=str(RESULTS), help="results directory")
    run.add_argument("--dry-run", action="store_true", help="print the planned requests and stop")
    summ = sub.add_parser("summarize", help="pool every episode's results into summary.csv and summary.md")
    summ.add_argument("--results", default=str(RESULTS))
    args = ap.parse_args(argv)

    if args.cmd == "summarize":
        rows = summarize(Path(args.results))
        print(f"{len(rows)} rows written to {args.results}/summary.csv and summary.md")
        return 0

    ep = load_episode(args.episode)
    baselines = _names(args.baselines, list(BASELINES))
    ablations = _names(args.ablations, abl.ABLATIONS)
    if args.dry_run:
        p = plan(ep, args.horizon_months, baselines, ablations, args.gt_top)
        print(f"Episode {p['episode']}: literature frozen at {p['cutoff']}, outcomes read to {p['horizonEnd']}")
        for name, c in p["parts"].items():
            print(f"  {name:28s} OpenAlex requests <= {c['openalex']:5d}   LLM calls <= {c['llm']:5d}")
        print(f"  {'total':28s} OpenAlex requests <= {p['total']['openalex']:5d}   LLM calls <= {p['total']['llm']:5d}")
        c = estimate_cost(p["total"])
        print(
            f"  estimated cost (upper bound): LLM ${c['llm']:.2f} + OpenAlex ${c['openalex']:.2f} = ${c['total']:.2f}; "
            f"OpenAlex alone is {c['openalexDays']:.1f} day(s) of the ${OPENALEX_DAILY_BUDGET_USD:.0f}/day free budget"
        )
        print(
            f"    (rates measured on one real 600-paper build: ${LLM_USD_PER_CALL}/LLM call, ${OPENALEX_USD_PER_REQUEST}/OpenAlex request; "
            "cached answers cost nothing; the plain baseline's strong model costs more per call than the rate shown)"
        )
        return 0

    leakage = None
    if args.model_cutoff:
        from eval.baselines import leakage as lk

        if not args.force:
            lk.check_cutoff(ep.cutoff, lk.trained_until())
        leakage = lk.leakage_router_from_env()
    plain_llm = None
    if "plain" in baselines and leakage is None:
        # Fail before the (paid) build if the strong model is not usable.
        try:
            plain_llm = strong.strong_router_from_env(verify=True)
        except strong.BaselineModelUnavailable as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        print(f"plain baseline model: {plain_llm.model_id}")
    try:
        results = asyncio.run(
            run_episode(
                ep, out_root=Path(args.out), horizon_months=args.horizon_months, baselines=baselines,
                ablations=ablations, gt_top=args.gt_top, leakage=leakage, plain_llm=plain_llm,
            )
        )
    except strong.BaselineModelUnavailable as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    for name, body in results["methods"].items():
        m = body["metrics"]
        print(f"{name:28s} Hit@5 {m['hit_at_k']:.2f}  P@5 {m['precision_at_k']:.2f}  Brier {m['brier'] if m['brier'] is None else round(m['brier'], 3)}")
    if results["censored"]:
        print("warning: the horizon ends in the future, so late fills are not counted yet", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
