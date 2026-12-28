"""Laplacian Score fast path.

The legacy `laplacian_score(X)` uses skfeature's `construct_W` with its
default cosine metric.  That cosine branch row-normalizes X in place, but the
score loop then uses the caller's original X.  We reproduce that behavior
exactly while (a) never mutating the caller's matrix and (b) computing all
columns with one sparse matrix-matrix product instead of a Python column loop.

The legacy formula here is uncentered: f^T L f / (f^T D f + 1e-8).  The
textbook D-weighted centering is available as an option, but it changes the
ranking and is not the default.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from skfeature.utility.construct_W import construct_W


def _dense(X) -> np.ndarray:
    if hasattr(X, "toarray"):
        return np.asarray(X.toarray(), dtype=float)
    return np.asarray(X, dtype=float)


def cosine_graph(X, k: int = 5):
    """Cosine binary kNN graph; construct_W mutates its input, so copy first."""
    Xn = np.array(_dense(X), dtype=float, copy=True)
    return construct_W(Xn, metric="cosine", weight_mode="binary", k=int(k))


def vectorized_scores(F, W, centered: bool = False, chunk: int | None = None) -> np.ndarray:
    """Laplacian scores for every column of F, given one graph W."""
    F = _dense(F)
    n, p = F.shape
    d = np.asarray(W.sum(axis=1)).ravel().astype(float)
    if centered:
        f_mean = (F.T @ d) / max(float(d.sum()), 1e-12)
        F = F - f_mean[None, :]
    # Use L = D - W explicitly; D_f - W_f loses precision when the two
    # quadratic forms nearly cancel.
    L = sp.diags(d, format="csc") - (W.tocsc() if hasattr(W, "tocsc") else sp.csc_matrix(W))
    num = np.empty(p, dtype=float)
    den = np.empty(p, dtype=float)
    step = int(chunk) if chunk and chunk > 0 else p
    for start in range(0, p, step):
        end = min(p, start + step)
        Fb = F[:, start:end]
        num[start:end] = np.einsum("ij,ij->j", Fb, L @ Fb)
        den[start:end] = np.einsum("ij,i,ij->j", Fb, d, Fb)
    return num / (den + 1e-8)


def subset_score(X, W=None, centered: bool = False) -> float:
    """Criterion on a selected feature subset, preserving the legacy per-subset graph."""
    if W is None:
        W = cosine_graph(X)
    return float(np.sum(vectorized_scores(X, W, centered=centered)))


def extend_scores_nan(scores_sub: np.ndarray, idx: np.ndarray, p: int) -> np.ndarray:
    """Unassessed features become NaN (rank/criterion tail), not the best value."""
    out = np.full(p, np.nan, dtype=float)
    out[idx] = np.asarray(scores_sub, dtype=float)
    return out


def scores_for_matrix(X, row_idx=None, feature_idx=None, p_full=None,
                      centered: bool = False, chunk: int | None = None) -> np.ndarray:
    """Scores for X (optionally row/feature subsampled); unassessed features get NaN."""
    Xg = _dense(X if row_idx is None else X[row_idx])
    if feature_idx is not None:
        Xg = Xg[:, feature_idx]
    W = cosine_graph(Xg)
    scores = vectorized_scores(Xg, W, centered=centered, chunk=chunk)
    if feature_idx is not None:
        return extend_scores_nan(scores, feature_idx, int(p_full))
    return scores
