# -*- coding: utf-8 -*-
"""Vectorized ReliefF (high-dimensional fallback) with skrebate-equivalent score semantics."""
from __future__ import annotations

# DEPRECATED 2026-12-01: not imported by any code path since the criterion-side
# wide-matrix branch moved to methods/relieff.py::_fit_scores (fseval/stats.py
# ::_c_relieff).  Kept only so the relieff component key (which lists this file
# in stats._COMP_MODULES) stays stable; do not add new call sites.
import numpy as np


def relieff_scores_vec(X: np.ndarray, y: np.ndarray,
                       n_neighbors: int = 10, discrete_threshold: int = 20,
                       seed: int = 42) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    n, p = X.shape
    # Min-max normalization of continuous features (skrebate diff convention).
    rng = np.random.default_rng(seed)
    rng  # keep deterministic (no effect without random neighbors)
    span = X.max(axis=0) - X.min(axis=0)
    span = np.where(span < 1e-12, 1.0, span)
    Xn = (X - X.min(axis=0)) / span

    # Euclidean distance matrix (neighbor search on raw X, as in skrebate).
    D2 = ((X ** 2).sum(axis=1)[:, None] + (X ** 2).sum(axis=1)[None, :]
          - 2.0 * (X @ X.T))
    np.fill_diagonal(D2, np.inf)
    k = min(n_neighbors, n - 1)
    nbr_idx = np.argpartition(D2, k, axis=1)[:, :k]          # (n, k)

    # Feature diff: 0 same-class / 1 different-class (classification); regression weighted by target distance.
    yv = np.asarray(y)
    if yv.dtype.kind in "fi" and len(np.unique(yv)) > 8:
        # Regression: weight = target distance (RReliefF-style continuous convention).
        yd = np.abs(yv[:, None] - yv[None, :])
        w = yd / (yd.max() + 1e-12)
    else:
        yl = np.asarray(yv.astype(int))
        w = (yl[:, None] != yl[None, :]).astype(float)

    # Neighbor diff: W[f] = sum_i sum_{j in N(i)} w(i,j) * |X_i,f - X_j,f| (normalized).
    # Accumulate in feature chunks to avoid the full (n*k, p) matrix (p up to 1e5).
    i_idx = np.repeat(np.arange(n), k)
    j_idx = nbr_idx.ravel()
    w_ij = w[i_idx, j_idx]                                     # (n*k,)
    W = np.zeros(p)
    chunk = 1024
    for s in range(0, p, chunk):
        e = min(s + chunk, p)
        diff = np.abs(Xn[i_idx, s:e] - Xn[j_idx, s:e])         # (n*k, chunk)
        W[s:e] = (w_ij[:, None] * diff).sum(axis=0)
    Wc = w_ij.sum()
    if Wc < 1e-12:
        return np.zeros(p)
    return W / (Wc * k + 1e-12)
