"""Inf-FS fast path.

The production centrality is the solution of

    (I - alpha*A) r = 1,   x = |r - 1|

on A = abs(correlation(X)), with zero diagonal.  Important: the Neumann
series sum_k alpha^k A^k 1 converges only when alpha*rho(A) < 1.  On
correlated high-dimensional data rho(A) scales with p (gisette p=5000 has
rho ~ 2e2), so alpha=0.9 is far outside the series radius.  A truncated
Neumann expansion therefore returns garbage and must not replace the exact
dense solve.  This module keeps the exact solve and only exposes safe
memory/dtype choices plus explicit high-dimensional approximations.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def _dense(X) -> np.ndarray:
    if sp.issparse(X):
        return np.asarray(X.toarray(), dtype=np.float64)
    return np.asarray(X, dtype=np.float64)


def affinity(X, dtype=np.float64) -> np.ndarray:
    """Absolute-correlation affinity with zero diagonal.

    Same formula as the legacy implementation, but never mutates the caller's
    X.  `dtype` can be float32 for an explicit memory/speed trade-off.
    """
    X = _dense(X).astype(dtype, copy=False)
    Xc = X - X.mean(axis=0, keepdims=True, dtype=dtype)
    C = Xc.T @ Xc
    d = np.sqrt(np.diag(C).copy())
    d[d == 0] = 1.0
    C /= d[:, None]
    C /= d[None, :]
    C = np.abs(C, out=C)
    np.fill_diagonal(C, 0.0)
    return C


def centrality(A, alpha: float = 0.9, dtype=np.float64) -> np.ndarray:
    """Exact | (I - alpha*A)^-1 1 - 1 |.

    The legacy implementation mutates A in place.  This function constructs
    M = I - alpha*A in a new array, so full-affinity caches stay reusable.
    """
    A = np.asarray(A, dtype=dtype)
    p = A.shape[0]
    M = -float(alpha) * A
    M[np.diag_indices(p)] += 1.0
    try:
        r = np.linalg.solve(M, np.ones(p, dtype=dtype))
    except np.linalg.LinAlgError:
        # Match the legacy perturbation fallback; float32 needs a larger nudge.
        M[np.diag_indices(p)] += (1e-6 if dtype == np.float32 else 1e-9)
        r = np.linalg.solve(M, np.ones(p, dtype=dtype))
    return np.abs(r - 1.0)


def subset_score(X, alpha: float = 0.9, dtype=np.float64) -> float:
    A = affinity(X, dtype=dtype)
    return float(np.sum(centrality(A, alpha, dtype=dtype)))


def scores_for_matrix(X, alpha: float = 0.9, dtype=np.float64,
                      feature_idx=None, p_full: int | None = None) -> np.ndarray:
    """Score all columns, or a feature subset with NaN for unassessed columns."""
    if feature_idx is None:
        return centrality(affinity(X, dtype=dtype), alpha, dtype=dtype)
    idx = np.asarray(feature_idx, dtype=int).ravel()
    Xs = _dense(X[:, idx])
    r = centrality(affinity(Xs, dtype=dtype), alpha, dtype=dtype)
    if p_full is None:
        p_full = int(idx.max()) + 1 if idx.size else 0
    full = np.full(int(p_full), np.nan, dtype=np.float64)
    full[idx] = r
    return full


def variance_prescreen(X, limit: int) -> np.ndarray:
    """Deterministic variance top-limit feature indices.

    This is an explicit approximation for p above the dense budget; it cannot
    reproduce a full-feature Inf-FS ranking because omitted columns are never
    scored.  Use only when `subsample` is enabled.
    """
    X = _dense(X)
    if X.shape[1] <= limit:
        return np.arange(X.shape[1], dtype=int)
    # Column variance, avoiding a second full copy of X.
    mean = X.mean(axis=0)
    var = np.einsum("ij,ij->j", X - mean, X - mean) / max(X.shape[0] - 1, 1)
    idx = np.argsort(var)[::-1][:limit]
    return np.sort(idx).astype(int)
