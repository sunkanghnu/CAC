"""Ranking helper for selectors whose scores can be non-finite or degenerate.

Kept in its own module so that patching the ranking logic does not change the
source hash of `base.py` (which every method's cache key depends on).
"""
from __future__ import annotations

import numpy as np


def zero_variance_mask(X) -> np.ndarray:
    """True for constant columns (sparse-safe: var = E[x^2] - E[x]^2)."""
    if hasattr(X, "multiply"):
        import scipy.sparse as sp
        Xs = sp.csc_matrix(X)
        mean = np.asarray(Xs.mean(axis=0)).ravel()
        mean_sq = np.asarray(Xs.multiply(Xs).mean(axis=0)).ravel()
        var = mean_sq - mean ** 2
    else:
        var = np.nanvar(np.asarray(X, dtype=float), axis=0)
    return var <= 1e-12


def rank_by_scores(scores, descending: bool = True, invalid=None) -> np.ndarray:
    """Feature indices best->worst; non-finite / degenerate scores sink to the tail.

    Constant features are degenerate candidates: f_classif returns NaN for them and
    the Laplacian score returns 0 (its best value), so a constant column can top the
    ranking. `np.argsort(s)[::-1]` additionally moved NaN to the FRONT, which is how
    80 all-zero Arcene columns were selected for every k <= 80.
    `np.argsort` keeps NaN last in ascending order, so fill with NaN and negate
    instead of reversing. With nothing to exclude the result is bit-identical to the
    historical ``np.argsort(s)[::-1]`` / ``np.argsort(s)``.
    """
    s = np.asarray(scores, dtype=float)
    bad = ~np.isfinite(s)
    if invalid is not None:
        bad |= np.asarray(invalid, dtype=bool)
    if not bad.any():
        return np.argsort(s)[::-1] if descending else np.argsort(s)
    s = np.where(bad, np.nan, s)
    return np.argsort(-s) if descending else np.argsort(s)
