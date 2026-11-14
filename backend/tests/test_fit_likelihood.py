import csv
import json

import pytest

from backend.pipeline import confidence
from eval import backtest, fit_likelihood as fit

HEADER = ["rank", "cell", "labels", "p_open", "verdict", "studied_at_cutoff", "detector_score", "filled", "fill_date", "days_to_fill", "expected", "closing_papers"]


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        for verdict, e, k, filled in rows:
            w.writerow([1, "a|b", "a x b", "", verdict, 0, "", filled, "", "", e, k])


def test_predictions_csv_has_expected_and_closing_papers(tmp_path):
    preds = [{"rank": 1, "key": "k", "labels": "l", "pOpen": 0.5, "verdict": "closed", "detectorScore": 0.1, "studiedAtT": True,
              "filled": False, "fillDate": None, "expected": 2.5, "closingPapers": 2}]
    from datetime import date
    backtest.write_predictions_csv(tmp_path / "p.csv", preds, date(2023, 1, 1))
    row = next(csv.DictReader((tmp_path / "p.csv").open()))
    assert row["expected"] == "2.5" and row["closing_papers"] == "2"


def test_fit_recovers_pi0_and_reports(tmp_path, capsys):
    # Cells with e=0 and no check effect (s=0): P = pi0. 7 of 10 stayed open -> best pi0 is 0.7.
    write_csv(tmp_path / "pred.csv", [("open", 0, "", 0)] * 7 + [("open", 0, "", 1)] * 3)
    rows = fit.read_rows([tmp_path / "pred.csv"])
    assert fit.fit_pi0(fit.scored(rows), s=0.0, f=0.1) == 0.7
    assert fit.main(["--fit", str(tmp_path / "pred.csv"), "--s", "0.0", "--f", "0.1"]) == 0
    out = capsys.readouterr().out
    assert "pi0 = 0.7" in out and "same data" in out and "base-rate Brier" in out
    assert not (tmp_path / "likelihood.json").exists()


def test_write_makes_a_file_that_qualifies_only_with_enough_data(tmp_path):
    write_csv(tmp_path / "pred.csv", [("open", 1.0, "", 0)] * 20 + [("closed", 1.0, 2, 1)] * 10)
    out = tmp_path / "likelihood.json"
    args = ["--fit", str(tmp_path / "pred.csv"), "--s", "0.5", "--f", "0.1", "--out", str(out), "--write"]
    assert fit.main(args) == 0
    assert confidence.load_likelihood(out) is None  # no sensitivity cells recorded
    assert fit.main(args + ["--sensitivity-cells", "20"]) == 0
    assert json.loads(out.read_text())["n"]["backtestGaps"] == 30
    assert confidence.load_likelihood(out)["calibratedOn"] == 30


def test_f_from_sheet_and_lambda(tmp_path):
    sheet = tmp_path / "closers.csv"
    sheet.write_text("paper,correct\n" + "\n".join(f"p{i},{0 if i == 0 else 1}" for i in range(30)))
    f, n = fit.f_from_sheet(sheet)
    assert n == 30 and f == pytest.approx(1 / 30)
    sheet.write_text("paper,correct\n" + "\n".join(f"p{i},1" for i in range(30)))
    assert fit.f_from_sheet(sheet)[0] == pytest.approx(1 / 31)
    # lambda: partly open in 6 of 10 filled gaps, 2 of 10 unfilled -> 3; needs 20 partly-open gaps
    rows = [{"verdict": "partial" if i < 6 else "open", "open": 0} for i in range(10)] + [{"verdict": "partial" if i < 2 else "open", "open": 1} for i in range(10)]
    assert fit.estimate_lambda(rows) == (None, 8)
    big = rows * 3
    assert fit.estimate_lambda(big) == (pytest.approx(3.0), 24)
