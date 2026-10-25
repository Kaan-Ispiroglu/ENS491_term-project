"""Hand-computed checks for eval/metrics.py. Expected values are worked out on paper in each test."""

from __future__ import annotations

import math
from datetime import date

import numpy as np
import pytest

from eval.metrics import (
    brier_score,
    cohen_kappa,
    expected_calibration_error,
    extraction_accuracy,
    hit_at_k,
    per_dimension_f1,
    precision_at_k,
    reliability_curve,
    reliability_table,
    time_to_fill,
)


def test_kappa_on_known_example():
    # Agreement 8/10. Both say yes 5 times, so chance agreement is 0.5 * 0.5 + 0.5 * 0.5 = 0.5.
    # kappa = (0.8 - 0.5) / (1 - 0.5) = 0.6.
    a = list("yyyyynnnnn")
    b = list("yyyynynnnn")
    assert cohen_kappa(a, b) == pytest.approx(0.6)


def test_kappa_treats_none_as_a_label():
    # a: none, none, A, A  b: none, A, A, A. p_o = 3/4. p_e = 0.5 * 0.25 + 0.5 * 0.75 = 0.5.
    # kappa = (0.75 - 0.5) / 0.5 = 0.5.
    assert cohen_kappa(["none", "none", "A", "A"], ["none", "A", "A", "A"]) == pytest.approx(0.5)


def test_kappa_undefined_when_everyone_uses_one_label():
    assert math.isnan(cohen_kappa(["none"] * 4, ["none"] * 4))


def test_kappa_rejects_unequal_lengths():
    with pytest.raises(ValueError):
        cohen_kappa(["a"], ["a", "b"])


def test_f1_counts_each_error_kind():
    # One dimension, three papers.
    # p1: gold v1, pred v1 -> TP.
    # p2: gold none, pred v1 -> FP (a value on a paper that states none).
    # p3: gold v2, pred missing -> FN.
    gold = {"p1": {"a": "v1"}, "p2": {"a": "none"}, "p3": {"a": "v2"}}
    pred = {"p1": {"a": "v1"}, "p2": {"a": "v1"}}
    s = per_dimension_f1(gold, pred)["perDimension"]["a"]
    assert (s["tp"], s["fp"], s["fn"]) == (1, 1, 1)
    assert s["f1"] == pytest.approx(0.5)
    assert s["precision"] == pytest.approx(0.5)
    assert s["recall"] == pytest.approx(0.5)


def test_wrong_value_is_a_fp_and_a_fn():
    gold = {"p1": {"a": "v2"}}
    pred = {"p1": {"a": "v1"}}
    s = per_dimension_f1(gold, pred)["perDimension"]["a"]
    assert (s["tp"], s["fp"], s["fn"]) == (0, 1, 1)
    assert s["f1"] == 0.0


def test_none_on_none_is_not_counted():
    gold = {"p1": {"a": "none"}}
    pred = {"p1": {"a": "none"}}
    s = per_dimension_f1(gold, pred)["perDimension"]["a"]
    assert (s["tp"], s["fp"], s["fn"]) == (0, 0, 0)
    assert math.isnan(s["f1"])


def test_micro_and_macro_averages():
    # Dimension a: tp 1, fp 1, fn 1 -> F1 0.5.
    # Dimension b: p1 none/none (ignored), p2 w/w -> tp 1 -> F1 1.0.
    # Macro = (0.5 + 1.0) / 2 = 0.75. Micro pools tp 2, fp 1, fn 1: 4 / 6.
    gold = {"p1": {"a": "v1", "b": "none"}, "p2": {"a": "none", "b": "w"}, "p3": {"a": "v2", "b": "none"}}
    pred = {"p1": {"a": "v1", "b": "none"}, "p2": {"a": "v1", "b": "w"}}
    res = per_dimension_f1(gold, pred)
    assert res["macro"] == pytest.approx(0.75)
    assert res["micro"] == pytest.approx(4 / 6)


def test_extraction_accuracy_is_recall_on_stated_facets():
    # Stated facets: p1/a (v1) and p3/a (v2). Recovered: p1 only. r = 1/2.
    # p2/a is none in gold, so it is not in the denominator; the spurious v1 on p2 does not count either.
    gold = {"p1": {"a": "v1"}, "p2": {"a": "none"}, "p3": {"a": "v2"}}
    pred = {"p1": {"a": "v1"}, "p2": {"a": "v1"}, "p3": {}}
    assert extraction_accuracy(gold, pred) == pytest.approx(0.5)


def test_extraction_accuracy_nan_without_stated_facets():
    assert math.isnan(extraction_accuracy({"p1": {"a": "none"}}, {"p1": {"a": "v1"}}))


def test_hit_and_precision_at_k():
    predicted = ["g1", "g2", "g3", "g4", "g5", "g6"]
    assert hit_at_k(predicted, {"g4"}, 5) == 1.0
    assert hit_at_k(predicted, {"g4"}, 3) == 0.0
    # Two filled gaps in the top 5 over k = 5.
    assert precision_at_k(predicted, {"g1", "g5", "g6"}, 5) == pytest.approx(2 / 5)
    # A list shorter than k is not rewarded: one filled gap out of k = 5 is 1/5, not 1/1.
    assert precision_at_k(["g1"], {"g1"}, 5) == pytest.approx(1 / 5)


def test_time_to_fill_uses_first_fill_after_cutoff():
    # Fills before the cutoff do not count. The earliest later fill is 2024-02-01, 31 days after 2024-01-01.
    days = time_to_fill("2024-01-01", ["2023-12-01", "2024-03-01", "2024-02-01"])
    assert days == 31.0
    assert time_to_fill(date(2024, 1, 1), ["2023-06-01"]) is None


def test_brier_score():
    # (0.9 - 1)^2 + (0.2 - 0)^2 + (0.6 - 0)^2 = 0.01 + 0.04 + 0.36 = 0.41; mean over 3 = 0.41 / 3.
    assert brier_score([0.9, 0.2, 0.6], [1, 0, 0]) == pytest.approx(0.41 / 3)


def test_brier_rejects_bad_input():
    with pytest.raises(ValueError):
        brier_score([1.2], [1])
    with pytest.raises(ValueError):
        brier_score([0.5], [2])


def test_reliability_bins():
    # Width 0.1 bins. 0.05 -> bin 0 (center 0.05), 0.15 -> bin 1 (center 0.15), 0.95 -> bin 9.
    # Outcomes 0, 1, 1: bin 0 observed 0, bin 1 observed 1, bin 9 observed 1, other bins empty (NaN).
    centers, observed, counts = reliability_curve([0.05, 0.15, 0.95], [0, 1, 1], bins=10)
    assert centers == pytest.approx([0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95])
    assert list(counts) == [1, 1, 0, 0, 0, 0, 0, 0, 0, 1]
    assert observed[0] == 0.0 and observed[1] == 1.0 and observed[9] == 1.0
    assert np.isnan(observed[2])


def test_probability_one_goes_to_last_bin():
    _, _, counts = reliability_curve([1.0], [1], bins=10)
    assert counts[9] == 1 and counts.sum() == 1


def test_ece_is_weighted_gap_between_predicted_and_observed():
    # Bin 0: mean predicted 0.05, observed 0 -> gap 0.05.
    # Bin 1: mean predicted 0.15, observed 1 -> gap 0.85.
    # Bin 9: mean predicted 0.95, observed 1 -> gap 0.05.
    # Each bin holds one of three items: (0.05 + 0.85 + 0.05) / 3.
    assert expected_calibration_error([0.05, 0.15, 0.95], [0, 1, 1]) == pytest.approx(0.95 / 3)


def test_reliability_table_reports_mean_predicted():
    centers, mean_pred, observed, counts = reliability_table([0.12, 0.18, 0.95], [1, 0, 1], bins=10)
    assert mean_pred[1] == pytest.approx(0.15)
    assert observed[1] == pytest.approx(0.5)
    assert counts[1] == 2
    assert centers[1] == pytest.approx(0.15)
