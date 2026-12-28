"""Exact leave-one-out SVD entropy with O(k^3) instead of O(k^4) cost.

The legacy criterion builds the covariance C_S of the selected columns and then
recomputes the spectral entropy of every principal submatrix obtained by
deleting one column, i.e.

    value(S) = sum_j [ H(C_S) - H(C_{S \\ j}) ]

with H the normalised entropy of the absolute eigenvalues.  The legacy path
calls eigh once per deleted column (k eigendecompositions of k x k matrices),
which is the O(k^4) hotspot of the CAC criterion column.

For C_S = U diag(lam) U^T the eigenvalues mu of C_{-j} (row/column j deleted)
are the roots of the secular equation

    sum_p u_{jp}^2 / (lam_p - mu) = 0,

one root per bracket (lam_i, lam_{i+1}).  Solving this equation is O(k) per
root, so all k(k-1) roots cost O(k^3) - a full order of magnitude cheaper than
the legacy path, and an order cheaper asymptotically.

Every root is solved in the logit coordinate y of t = (mu - lam_i)/(lam_{i+1} -
lam_i), which removes the pole-hugging that makes plain Newton diverge; the
two bracket-adjacent denominators are evaluated analytically so that the
machine precision limit of |lam_p - mu| is never hit.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import eigh

N_ITER = 8
Y_CLIP = 40.0
POLE_TOL = 1e-9


def entropy_from_eigvals(ev) -> float:
    """Legacy-compatible spectral entropy of the absolute eigenvalues."""
    ev = np.abs(np.asarray(ev, dtype=float))
    s = ev.sum()
    if s <= 0 or not np.isfinite(s):
        return 0.0
    p = ev / s + 1e-10
    return float(-(p * np.log2(p)).sum())


def _roots_all(lam: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Eigenvalues of every C_{-j}; returns array (j, i) of shape (m, m - 1).

    ``W`` holds the squared eigenvector components, W[j, p] = u_{jp}^2.
    """
    m = lam.size
    mu = np.empty((m, m - 1), dtype=float)
    for i in range(m - 1):
        lo = float(lam[i])
        gap = float(lam[i + 1]) - lo
        if gap <= 0.0:
            mu[:, i] = lo
            continue
        y = np.zeros(m)
        for _ in range(N_ITER):
            t = 1.0 / (1.0 + np.exp(-y))
            x = lo + gap * t
            D = lam[None, :] - x[:, None]
            D[:, i] = -gap * t
            D[:, i + 1] = gap * (1.0 - t)
            inv = 1.0 / D
            inv[~np.isfinite(inv)] = 0.0
            G = (W * inv).sum(axis=1)
            dG = (W * inv * inv).sum(axis=1)
            dy = gap * t * (1.0 - t) * dG
            with np.errstate(divide="ignore", invalid="ignore"):
                step = np.where(dy > 0.0, G / dy, 0.0)
            y = np.clip(y - step, -Y_CLIP, Y_CLIP)
        t = 1.0 / (1.0 + np.exp(-y))
        # Pole-hugging roots: the eigenvalue of C_{-j} is the pole itself.
        t[t < POLE_TOL] = 0.0
        t[t > 1.0 - POLE_TOL] = 1.0
        mu[:, i] = lo + gap * t
    return mu


def loo_entropy_values(lam: np.ndarray, U: np.ndarray) -> np.ndarray:
    """H(C_{-j}) for every deleted column j."""
    mu = _roots_all(lam, U ** 2)
    mu = np.abs(mu)
    s = mu.sum(axis=1)
    p = mu / s[:, None] + 1e-10
    return -(p * np.log2(p)).sum(axis=1)


def loo_entropy_sum(X_sel) -> float:
    """sum_j [H(C) - H(C_{-j})] for a dense matrix of selected columns."""
    X = np.asarray(X_sel, dtype=float)
    m = X.shape[1]
    if m < 2:
        return 0.0
    C = np.cov(X, rowvar=False)
    lam, U = eigh(C)
    se_full = entropy_from_eigvals(lam)
    H = loo_entropy_values(lam, U)
    # A zero-variance column is absent from the spectrum: deleting it is a no-op
    # (the legacy eigh path returns H(C) for these rows, up to rounding).
    var = np.diag(C)
    H[var <= 1e-12 * max(float(var.max()), 1e-30)] = se_full
    return float((se_full - H).sum())


def loo_entropy_sum_sparse(X_metric, sel) -> float:
    """Same value, computed from a sparse column slice."""
    Xs = X_metric[:, np.asarray(sel, dtype=int).ravel()]
    if hasattr(Xs, "toarray"):
        Xs = Xs.toarray()
    return loo_entropy_sum(Xs)
