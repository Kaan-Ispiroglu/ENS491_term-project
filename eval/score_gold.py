"""Score annotations against each other or against the project's extractions.

Two subcommands:

  agreement  Cohen's kappa per dimension between two annotators' files.
      python -m eval.score_gold agreement A.csv B.csv [--header H.json] [--out F.json]

  accuracy   Per-dimension precision/recall/F1 of the extractor against the
             adjudicated gold file, and r (extraction accuracy) for P(open).
      python -m eval.score_gold accuracy GOLD.csv --topic T --project <projectId>
      python -m eval.score_gold accuracy GOLD.csv --topic T --extractions X.jsonl

  --extractions lines look like {"id": "<OpenAlex W id>", "facets": {"<dim>": "<value>"}}.
  A gold cell may hold two values joined by "|"; the extractor is correct if its value is either.
  The result also lists recall per dimension value ("perValueRecall").
  The accuracy result goes to eval/results/extraction_accuracy.json (or --out),
  and the pipeline reads its "overall" field as r.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path
from typing import Any

from eval.gold.schema import Annotation, header_values, load_annotations, load_header, quote_violations
from eval.metrics import NONE, cohen_kappa, extraction_accuracy, gold_values, per_dimension_f1, per_value_recall

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def _header_for(path: Path, header: Path | None) -> dict | None:
    """The explicit header, else the only *_dimensions.json next to the annotation file, else None (no value check)."""
    if header is not None:
        return load_header(header)
    found = sorted(path.parent.glob("*_dimensions.json"))
    return load_header(found[0]) if len(found) == 1 else None


def _load(path: Path, header: dict | None) -> tuple[list[str], dict[str, Annotation]]:
    valid = header_values(header) if header else None
    return load_annotations(path, valid)


def cmd_agreement(args: argparse.Namespace) -> dict[str, Any]:
    header = _header_for(args.a, args.header)
    dims_a, a = _load(args.a, header)
    dims_b, b = _load(args.b, header)
    dims = [d for d in dims_a if d in set(dims_b)]
    shared = sorted(set(a) & set(b))
    if not shared:
        raise ValueError("the two files share no paper ids")
    per_dim = {}
    for d in dims:
        la = [a[i].labels[d] for i in shared]
        lb = [b[i].labels[d] for i in shared]
        kappa = cohen_kappa(la, lb)
        per_dim[d] = {
            "kappa": None if kappa != kappa else round(kappa, 4),
            "percentAgreement": round(sum(x == y for x, y in zip(la, lb)) / len(shared), 4),
        }
    return {
        "n": len(shared),
        "onlyInA": len(set(a) - set(b)),
        "onlyInB": len(set(b) - set(a)),
        "perDimension": per_dim,
        "date": date.today().isoformat(),
    }


def _extractions_from_mongo(project_id: str) -> dict[str, dict[str, str]]:
    from backend.store.mongo import get_db

    db = get_db()
    if db.projects.find_one({"_id": project_id}) is None:
        raise ValueError(f"no project {project_id}")
    return {p["id"]: dict(p.get("facets") or {}) for p in db.papers.find({"projectId": project_id}, {"id": 1, "facets": 1})}


def _extractions_from_jsonl(path: Path) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        if "id" not in row:
            raise ValueError(f"{path}:{n} has no id")
        out[row["id"]] = dict(row.get("facets") or {})
    return out


def _also_from_mongo(project_id: str) -> dict[str, dict[str, list[str]]]:
    from backend.store.mongo import get_db

    return {
        p["id"]: dict(p.get("alsoFacets") or {})
        for p in get_db().papers.find({"projectId": project_id}, {"id": 1, "alsoFacets": 1})
    }


def _also_from_jsonl(path: Path) -> dict[str, dict[str, list[str]]]:
    rows = (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    return {r["id"]: dict(r.get("alsoFacets") or {}) for r in rows if "id" in r}


def with_secondary(
    pred: dict[str, dict[str, str]], also: dict[str, dict[str, list[str]]], gold: dict[str, dict[str, str]]
) -> dict[str, dict[str, str]]:
    """A paper with a secondary value counts as correct if either of its values equals a gold value.

    Where the main value is not a gold value but a secondary one is, the secondary value is scored in its place.
    """
    out = {pid: dict(row) for pid, row in pred.items()}
    for pid, row in out.items():
        for d, v in list(row.items()):
            wanted = gold_values(gold.get(pid, {}).get(d))
            if v in wanted:
                continue
            hit = next((s for s in (also.get(pid) or {}).get(d) or [] if s in wanted), None)
            if hit:
                row[d] = hit
    return out


def cmd_accuracy(args: argparse.Namespace) -> dict[str, Any]:
    if bool(args.project) == bool(args.extractions):
        raise ValueError("give exactly one of --project or --extractions")
    header = _header_for(args.gold, args.header)
    dims, gold_ann = _load(args.gold, header)
    extracted = _extractions_from_mongo(args.project) if args.project else _extractions_from_jsonl(args.extractions)

    gold = {pid: dict(ann.labels) for pid, ann in gold_ann.items()}
    pred = {pid: {d: extracted[pid].get(d, NONE) for d in dims} for pid in gold if pid in extracted}
    also = _also_from_mongo(args.project) if args.project else _also_from_jsonl(args.extractions)
    pred = with_secondary(pred, also, gold)
    # A gold paper the pipeline never extracted is a miss on every stated facet, not a skipped paper.
    pred_full = {pid: pred.get(pid, {}) for pid in gold}

    f1 = per_dimension_f1(gold, pred_full)
    r = extraction_accuracy(gold, pred_full)
    if r != r:
        # No stated value in the gold file: writing NaN would reach the pipeline as a "measured" accuracy.
        raise ValueError("the gold file states no value for any dimension, so extraction accuracy is undefined")
    per_dim = {}
    for d, s in f1["perDimension"].items():
        stated = s["tp"] + s["fn"]
        per_dim[d] = {
            "r": None if s["recall"] != s["recall"] else round(s["recall"], 4),
            "precision": None if s["precision"] != s["precision"] else round(s["precision"], 4),
            "f1": None if s["f1"] != s["f1"] else round(s["f1"], 4),
            "stated": stated,
        }
    violations = [pid for pid, ann in gold_ann.items() if quote_violations(ann)]
    return {
        "overall": round(r, 4),
        "perDimension": per_dim,
        "f1Micro": round(f1["micro"], 4),
        "f1Macro": round(f1["macro"], 4),
        "perValueRecall": {
            d: {v: {**c, "recall": round(c["recall"], 4)} for v, c in vals.items()}
            for d, vals in per_value_recall(gold, pred_full).items()
        },
        "n": len(gold),
        "missingPapers": len(gold) - len(pred),
        "quoteViolations": violations,
        "topic": args.topic,
        "date": date.today().isoformat(),
        "gold": args.gold.name,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    ag = sub.add_parser("agreement", help="kappa between two annotators")
    ag.add_argument("a", type=Path)
    ag.add_argument("b", type=Path)
    ag.add_argument("--header", type=Path, help="header JSON (default: sibling <stem>_dimensions.json if present)")
    ag.add_argument("--out", type=Path)

    ac = sub.add_parser("accuracy", help="extraction accuracy against adjudicated gold")
    ac.add_argument("gold", type=Path, help="adjudicated gold file")
    ac.add_argument("--topic", required=True)
    ac.add_argument("--project", help="projectId in MongoDB")
    ac.add_argument("--extractions", type=Path, help="JSONL export of extractions")
    ac.add_argument("--header", type=Path)
    ac.add_argument("--out", type=Path, default=RESULTS / "extraction_accuracy.json")

    args = ap.parse_args(argv)
    try:
        result = cmd_agreement(args) if args.cmd == "agreement" else cmd_accuracy(args)
    except (ValueError, FileNotFoundError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    if args.out:
        out = args.out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"wrote {out}")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
