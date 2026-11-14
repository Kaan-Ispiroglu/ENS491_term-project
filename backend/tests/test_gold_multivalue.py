"""Gold labels: "none" as its own label, two values per dimension, per-value recall."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from eval import score_gold
from eval.gold.schema import load_annotations, quote_violations, write_annotations
from eval.metrics import extraction_accuracy, per_dimension_f1, per_value_recall

ABSTRACT = "We fine-tune a model and also use retrieval."


def _file(tmp_path: Path, name: str, rows: list[dict]) -> Path:
    path = tmp_path / name
    write_annotations(path, rows, ["m"])
    return path


def _row(pid: str, m: str, quote: str = "") -> dict:
    return {"id": pid, "year": 2023, "title": "T", "abstract": ABSTRACT, "m": m, "m__quote": quote, "limitation": ""}


def test_blank_is_rejected_but_none_is_a_label(tmp_path):
    with pytest.raises(ValueError, match="no label"):
        load_annotations(_file(tmp_path, "a.csv", [_row("p1", "")]))
    _, ann = load_annotations(_file(tmp_path, "b.csv", [_row("p1", "none")]))
    assert ann["p1"].labels["m"] == "none"


def test_two_values_are_sorted_and_validated(tmp_path):
    valid = {"m": {"ft", "rag"}}
    _, ann = load_annotations(_file(tmp_path, "a.csv", [_row("p1", "rag|ft")]), valid)
    assert ann["p1"].labels["m"] == "ft|rag"
    for bad in ("ft|none", "ft|zzz", "ft|ft", "ft|", "ft|rag|x"):
        with pytest.raises(ValueError):
            load_annotations(_file(tmp_path, "c.csv", [_row("p1", bad)]), {"m": {"ft", "rag", "x"}} if bad == "ft|rag|x" else valid)


def test_quotes_checked_per_value(tmp_path):
    _, ok = load_annotations(_file(tmp_path, "a.csv", [_row("p1", "ft|rag", "fine-tune a model || use retrieval")]))
    assert quote_violations(ok["p1"]) == []
    _, bad = load_annotations(_file(tmp_path, "b.csv", [_row("p1", "ft|rag", "fine-tune a model || invented")]))
    assert quote_violations(bad["p1"]) == ["m"]


def test_accuracy_counts_either_gold_value():
    # p1 gold ft|rag, pred rag: correct. p2 gold ft, pred rag: wrong. r = 1/2.
    gold = {"p1": {"m": "ft|rag"}, "p2": {"m": "ft"}}
    pred = {"p1": {"m": "rag"}, "p2": {"m": "rag"}}
    assert extraction_accuracy(gold, pred) == pytest.approx(0.5)
    s = per_dimension_f1(gold, pred)["perDimension"]["m"]
    # p1 tp; p2 fp and fn.
    assert (s["tp"], s["fp"], s["fn"]) == (1, 1, 1)


def test_per_value_recall():
    # ft: gold on p1 and p2; the pipeline said rag on both -> 0/2.
    # rag: gold on p1 (second value) and p3; the pipeline said rag on both -> 2/2.
    gold = {"p1": {"m": "ft|rag"}, "p2": {"m": "ft"}, "p3": {"m": "rag"}, "p4": {"m": "none"}}
    pred = {"p1": {"m": "rag"}, "p2": {"m": "rag"}, "p3": {"m": "rag"}, "p4": {"m": "ft"}}
    res = per_value_recall(gold, pred)["m"]
    assert res["ft"] == {"gold": 2, "recovered": 0, "recall": 0.0}
    assert res["rag"] == {"gold": 2, "recovered": 2, "recall": 1.0}
    assert "none" not in res


def test_score_gold_accuracy_reports_per_value_recall(tmp_path):
    gold = _file(tmp_path, "g.csv", [_row("p1", "ft|rag"), _row("p2", "ft"), _row("p3", "none")])
    ext = tmp_path / "x.jsonl"
    ext.write_text("\n".join(json.dumps({"id": i, "facets": {"m": v}}) for i, v in [("p1", "rag"), ("p2", "rag")]) + "\n")
    out = tmp_path / "out.json"
    assert score_gold.main(["accuracy", str(gold), "--topic", "t", "--extractions", str(ext), "--out", str(out)]) == 0
    res = json.loads(out.read_text())
    assert res["overall"] == 0.5
    assert res["perValueRecall"]["m"]["ft"] == {"gold": 2, "recovered": 0, "recall": 0.0}


def test_agreement_treats_two_values_as_one_label(tmp_path):
    a = _file(tmp_path, "a.csv", [_row("p1", "ft|rag"), _row("p2", "ft")])
    b = _file(tmp_path, "b.csv", [_row("p1", "rag|ft"), _row("p2", "none")])
    out = tmp_path / "o.json"
    assert score_gold.main(["agreement", str(a), str(b), "--out", str(out)]) == 0
    assert json.loads(out.read_text())["perDimension"]["m"]["percentAgreement"] == 0.5


def test_accuracy_refuses_a_gold_file_that_states_nothing():
    import math

    from eval.metrics import extraction_accuracy

    assert math.isnan(extraction_accuracy({"p": {"d": "none"}}, {"p": {}}))  # the case cmd_accuracy now rejects
