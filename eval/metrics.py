"""Metrics for the evaluation chapter: annotator agreement, extraction accuracy,
gap forecasting, and calibration of P(open).

Labelings are mappings paper id -> dimension id -> value id. The string "none"
(NONE) means the paper states no value on that dimension; a missing key or a
None value also counts as "none".
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime

import numpy as np

NONE = "none"
# A gold label may hold two values for one dimension, written "a|b" (see gold/ANNOTATION_GUIDE.md).
MULTI_SEP = "|"

Labeling = Mapping[str, Mapping[str, str | None]]


def _label(value: str | None) -> str:
    if value is None or value == "":
        return NONE
    return value


def gold_values(value: str | None) -> frozenset[str]:
    """The set of values a gold label states: {"a"} for "a", {"a", "b"} for "a|b", {NONE} for none or empty."""
    label = _label(value)
    parts = frozenset(x.strip() for x in label.split(MULTI_SEP) if x.strip())
    return parts or frozenset({NONE})


def _to_date(value: date | datetime | str) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(value[:10])


def cohen_kappa(a: Sequence[str | None], b: Sequence[str | None]) -> float:
    """Unweighted Cohen's kappa for two annotators labelling the same items.

    Labels are compared as they are; "none" is an ordinary label, so two
    annotators who both say "none" agree. Returns NaN when chance agreement is
    1 (both annotators used a single identical label throughout), where kappa
    is undefined.
    """
    if len(a) != len(b):
        raise ValueError(f"annotators labelled {len(a)} and {len(b)} items")
    if not a:
        raise ValueError("no items to compare")
    la = [_label(x) for x in a]
    lb = [_label(x) for x in b]
    n = len(la)
    p_o = sum(x == y for x, y in zip(la, lb)) / n
    labels = set(la) | set(lb)
    p_e = sum((la.count(k) / n) * (lb.count(k) / n) for k in labels)
    if p_e == 1.0:
        return float("nan")
    return (p_o - p_e) / (1.0 - p_e)


@dataclass(frozen=True)
class DimensionScore:
    """Counts and scores for one dimension. F1 is NaN when there is nothing to find or predict."""

    tp: int
    fp: int
    fn: int

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else float("nan")

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else float("nan")

    @property
    def f1(self) -> float:
        denom = 2 * self.tp + self.fp + self.fn
        return 2 * self.tp / denom if denom else float("nan")


def _count(gold: Labeling, pred: Labeling) -> dict[str, DimensionScore]:
    """Per-dimension TP/FP/FN over the papers in `gold`.

    A value is a positive. Correct value: TP. Value predicted where gold says
    "none" or a different value: FP. Gold value that is missing or "none" in
    the prediction, or that was predicted as a different value: FN. Papers
    only in `pred` are ignored, because gold defines the evaluated sample.
    """
    dim_set: set[str] = set()
    for paper in gold.values():
        dim_set.update(paper)
    counts = {d: [0, 0, 0] for d in sorted(dim_set)}
    for pid, g_row in gold.items():
        p_row = pred.get(pid, {})
        for d in counts:
            g = gold_values(g_row.get(d))
            p = _label(p_row.get(d))
            if g == {NONE} and p == NONE:
                continue
            # A paper with two gold values is matched by either one.
            if p in g:
                counts[d][0] += 1
                continue
            if p != NONE:
                counts[d][1] += 1
            if g != {NONE}:
                counts[d][2] += 1
    return {d: DimensionScore(*c) for d, c in counts.items()}


def per_dimension_f1(gold: Labeling, pred: Labeling) -> dict[str, object]:
    """Precision, recall and F1 per dimension, plus micro and macro averages.

    Micro pools TP/FP/FN over all dimensions before computing F1. Macro is the
    unweighted mean of per-dimension F1, ignoring dimensions where F1 is
    undefined. Returns {"perDimension": {dim: {tp, fp, fn, precision, recall,
    f1}}, "micro": float, "macro": float}.
    """
    scores = _count(gold, pred)
    tp = sum(s.tp for s in scores.values())
    fp = sum(s.fp for s in scores.values())
    fn = sum(s.fn for s in scores.values())
    micro = DimensionScore(tp, fp, fn).f1
    f1s = [s.f1 for s in scores.values() if not math.isnan(s.f1)]
    macro = float(np.mean(f1s)) if f1s else float("nan")
    return {
        "perDimension": {
            d: {"tp": s.tp, "fp": s.fp, "fn": s.fn, "precision": s.precision, "recall": s.recall, "f1": s.f1}
            for d, s in scores.items()
        },
        "micro": micro,
        "macro": macro,
    }


def extraction_accuracy(gold: Labeling, pred: Labeling) -> float:
    """r for P(open): the share of gold-stated facets the extractor recovered with the right value.

    Denominator: gold facets whose value is not "none". Numerator: those
    where the prediction has the same value. Predicted values on facets the
    paper does not state are not counted here (they are false positives, see
    per_dimension_f1).

    Why recall: P(open) asks how likely a paper that closes a gap is detected
    as closing it. Detection fails when its facets are missed or recorded
    with a wrong value, so the probability that a closing paper's stated facets
    are recovered is recall on stated facets. Spurious facets can cause a false
    closure, which is a separate error that the per-dimension precision reports.
    Returns NaN when the gold set states no facets.
    """
    stated = 0
    recovered = 0
    for pid, g_row in gold.items():
        p_row = pred.get(pid, {})
        for d, g_val in g_row.items():
            g = gold_values(g_val)
            if g == {NONE}:
                continue
            stated += 1
            if _label(p_row.get(d)) in g:
                recovered += 1
    return recovered / stated if stated else float("nan")


def per_value_recall(gold: Labeling, pred: Labeling) -> dict[str, dict[str, dict[str, object]]]:
    """Recall for each value of each dimension: of the gold papers that have the value, how many the pipeline assigned it.

    A gold paper with two values counts once under each. The pipeline assigns
    one value per dimension, so a paper is recovered under value v when its
    prediction is v. Returns {dim: {value: {"gold": n, "recovered": k,
    "recall": k / n}}}; "none" is not a value. Values that no gold paper has
    are absent (their recall is undefined).
    """
    out: dict[str, dict[str, dict[str, object]]] = {}
    for pid, g_row in gold.items():
        p_row = pred.get(pid, {})
        for d, g_val in g_row.items():
            for v in gold_values(g_val) - {NONE}:
                cell = out.setdefault(d, {}).setdefault(v, {"gold": 0, "recovered": 0})
                cell["gold"] += 1
                if _label(p_row.get(d)) == v:
                    cell["recovered"] += 1
    for d in out:
        out[d] = {v: {**c, "recall": c["recovered"] / c["gold"]} for v, c in sorted(out[d].items())}
    return out


def hit_at_k(predicted: Sequence[str], filled: Iterable[str], k: int) -> float:
    """1.0 if any of the top-k predicted gaps was filled after the cutoff, else 0.0.

    Averaging over episodes gives Hit@k. `predicted` is ordered best first.
    """
    if k < 1:
        raise ValueError("k must be at least 1")
    filled_set = set(filled)
    return 1.0 if any(g in filled_set for g in predicted[:k]) else 0.0


def precision_at_k(predicted: Sequence[str], filled: Iterable[str], k: int) -> float:
    """Share of the top-k predicted gaps that were filled after the cutoff.

    Divides by k, not by the number of predictions, so a short list cannot
    score well by being short.
    """
    if k < 1:
        raise ValueError("k must be at least 1")
    filled_set = set(filled)
    return sum(1 for g in predicted[:k] if g in filled_set) / k


def time_to_fill(cutoff: date | datetime | str, fill_dates: Iterable[date | datetime | str]) -> float | None:
    """Days from the cutoff to the first later paper that fills the gap, or None if none does.

    `fill_dates` are the publication dates of papers that fill the gap. Only
    dates on or after the cutoff count, since earlier papers were in the
    frozen literature. Callers take the median over gaps and report how many
    gaps were never filled.
    """
    start = _to_date(cutoff)
    later = [_to_date(d) for d in fill_dates]
    later = [d for d in later if d >= start]
    if not later:
        return None
    return float((min(later) - start).days)


def _check_probs(probs: Sequence[float], outcomes: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(probs, dtype=float)
    o = np.asarray(outcomes, dtype=float)
    if p.shape != o.shape or p.ndim != 1:
        raise ValueError("probs and outcomes must be equal-length 1-D sequences")
    if p.size == 0:
        raise ValueError("no predictions")
    if np.any((p < 0) | (p > 1)) or np.any(np.isnan(p)):
        raise ValueError("probabilities must lie in [0, 1]")
    if not np.all((o == 0) | (o == 1)):
        raise ValueError("outcomes must be 0 or 1")
    return p, o


def brier_score(probs: Sequence[float], outcomes: Sequence[int]) -> float:
    """Mean squared error between predicted probability and the 0/1 outcome. Lower is better.

    Always-predicting the base rate scores base_rate * (1 - base_rate), so a
    forecast needs to beat that to add information.
    """
    p, o = _check_probs(probs, outcomes)
    return float(np.mean((p - o) ** 2))


def _bin_index(p: np.ndarray, bins: int) -> np.ndarray:
    # p == 1.0 goes into the last bin rather than a bin past the end.
    return np.minimum((p * bins).astype(int), bins - 1)


def reliability_table(
    probs: Sequence[float], outcomes: Sequence[int], bins: int = 10
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per-bin (centers, mean predicted probability, observed frequency, counts).

    Same bins as reliability_curve. Mean predicted and observed are NaN for
    empty bins. The ECE is computed from this table.
    """
    if bins < 1:
        raise ValueError("bins must be at least 1")
    p, o = _check_probs(probs, outcomes)
    idx = _bin_index(p, bins)
    centers = (np.arange(bins) + 0.5) / bins
    counts = np.bincount(idx, minlength=bins)
    sum_p = np.bincount(idx, weights=p, minlength=bins)
    sum_o = np.bincount(idx, weights=o, minlength=bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_p = np.where(counts > 0, sum_p / counts, np.nan)
        observed = np.where(counts > 0, sum_o / counts, np.nan)
    return centers, mean_p, observed, counts


def reliability_curve(
    probs: Sequence[float], outcomes: Sequence[int], bins: int = 10
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reliability diagram data: (bin centers, observed frequency, counts).

    Bins are equal width on [0, 1]. Observed frequency is the mean outcome in
    the bin and is NaN for empty bins. A calibrated forecaster has observed
    frequency close to the bin centre (or to the mean predicted probability,
    which is what the ECE uses).
    """
    centers, _, observed, counts = reliability_table(probs, outcomes, bins)
    return centers, observed, counts


def expected_calibration_error(probs: Sequence[float], outcomes: Sequence[int], bins: int = 10) -> float:
    """Expected calibration error: the bin-size-weighted mean of |observed frequency - mean predicted probability|.

    Bins are the same as reliability_curve. Empty bins contribute nothing.
    Lower is better; 0 means perfectly calibrated within the binning.
    """
    _, mean_p, observed, counts = reliability_table(probs, outcomes, bins)
    n = counts.sum()
    filled = counts > 0
    return float(np.sum(counts[filled] / n * np.abs(observed[filled] - mean_p[filled])))
