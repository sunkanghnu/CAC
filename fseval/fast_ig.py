"""Fast binary information gain for classification.

For binary features Xb = (X > 0) and class labels y, the only sufficient
statistics are the class/feature co-occurrence counts

    N1[c, j] = #{i : y_i = c and Xb[i, j] = 1}

which are obtained in one sparse product Y^T Xb (Y is the n x C one-hot label
matrix).  The mutual information is then evaluated for all features at once:

    MI_j = sum_c sum_{x in {0,1}} P(c, x) log(P(c, x) / (P(c) P(x)))

No per-feature Python loop and no n x C contingency table per feature.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

_EPS = 1e-12


def binary_matrix(X):
    """Return the 0/1 indicator of X, preserving sparsity."""
    if sp.issparse(X):
        Xb = X.tocsr(copy=True)
        Xb.data = (Xb.data > 0).astype(np.float64)
        Xb.eliminate_zeros()
        return Xb
    return (np.asarray(X) > 0).astype(np.float64)


def binary_ig_scores(X, y, n_classes: int | None = None) -> np.ndarray:
    """Exact information gain on binarized features, vectorized over all columns.

    Parameters
    ----------
    X : (n, p) sparse or dense
        Raw features; values > 0 are treated as present.
    y : (n,)
        Class labels (arbitrary integer/string labels).
    n_classes : int, optional
        Kept for API compatibility; the actual classes are inferred from y.

    Returns
    -------
    ndarray, shape (p,), natural-log information gain, clipped at zero.
    """
    X = X.tocsr() if sp.issparse(X) else np.asarray(X)
    n, p = X.shape
    if n == 0:
        return np.zeros(p, dtype=np.float64)

    y = np.asarray(y).ravel()
    if y.size != n:
        raise ValueError("y length %d != X rows %d" % (y.size, n))

    # Map arbitrary labels to 0..C-1, so y.max()+1 is not assumed to be dense.
    _, y_idx = np.unique(y, return_inverse=True)
    C = int(y_idx.max()) + 1 if y_idx.size else 0
    if n_classes is not None:
        C = max(C, int(n_classes))
    if C == 0:
        return np.zeros(p, dtype=np.float64)

    Xb = binary_matrix(X)
    Y = sp.csr_matrix(
        (np.ones(n, dtype=np.float64),
         (np.arange(n), y_idx.astype(np.int64))),
        shape=(n, C))
    N1 = Y.T @ Xb
    N1 = np.asarray(N1.todense(), dtype=np.float64) if sp.issparse(N1) else np.asarray(N1)
    N1 = np.maximum(N1, 0.0)
    if N1.shape != (C, p):
        N1 = N1.reshape(C, p)

    n_c = np.bincount(y_idx, minlength=C).astype(np.float64)
    n_j1 = N1.sum(axis=0)
    N0 = n_c[:, None] - N1
    n_j0 = float(n) - n_j1

    pc = (n_c / n)[:, None]
    pj1 = (n_j1 / n)[None, :]
    pj0 = (n_j0 / n)[None, :]

    def _terms(N, pj):
        prob = N / n
        ratio = np.maximum(prob / np.maximum(pc * pj, _EPS), _EPS)
        return np.where(N > 0.0, prob * np.log(ratio), 0.0)

    term1 = _terms(N1, pj1)
    term0 = _terms(N0, pj0)
    mi = term1.sum(axis=0) + term0.sum(axis=0)
    return np.maximum(mi, 0.0)
