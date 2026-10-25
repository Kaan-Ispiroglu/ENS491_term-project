"""Low-rank factorization of a dimension-pair count matrix.

A zero cell that a rank-2 model still expects to be busy (because its row and
column behave like the dense block around it) is a more surprising gap than a
zero cell in a sparse corner. Zero cells are treated as unobserved when fitting. numpy only, deterministic.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-9


def factorization_scores(counts: np.ndarray, rank: int = 2, iters: int = 300) -> np.ndarray:
    """Predicted paper count for every cell, from a non-negative factorization of log1p(counts).

    Read the value at a zero cell as "how many papers the rest of the matrix
    suggests should be there". Same shape as `counts`.
    """
    x = np.log1p(np.asarray(counts, dtype=float))
    if x.ndim != 2 or x.size == 0 or x.sum() <= 0:
        return np.zeros(np.shape(counts), dtype=float)
    r = max(1, min(rank, *x.shape))
    rng = np.random.default_rng(0)
    scale = np.sqrt(x.mean() / r)
    w = rng.random((x.shape[0], r)) * scale + 0.05
    h = rng.random((r, x.shape[1])) * scale + 0.05
    m = (x > 0).astype(float)  # zeros are what we predict, so they must not pull the fit down
    for _ in range(iters):
        h *= (w.T @ x) / (w.T @ (m * (w @ h)) + EPS)
        w *= (x @ h.T) / ((m * (w @ h)) @ h.T + EPS)
    return np.clip(np.expm1(w @ h), 0.0, None)
