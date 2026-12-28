"""MICI exact search and criterion.

The selection path deliberately never materializes a p x p similarity matrix:
it keeps one p-length MICI column per selected/accepted feature.  Sparse input
is normalized and multiplied in sparse form; only the resulting column is dense.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from sklearn.metrics.pairwise import cosine_similarity


def _variance_1d(X: np.ndarray | sp.spmatrix) -> np.ndarray:
    """Population variance, matching np.var(X, axis=0), without densifying sparse X."""
    if sp.issparse(X):
        X = X.tocsr().astype(np.float64, copy=False)
        n = X.shape[0]
        if n == 0:
            return np.zeros(X.shape[1], dtype=np.float64)
        mean = np.asarray(X.mean(axis=0)).ravel()
        mean_sq = np.asarray(X.multiply(X).mean(axis=0)).ravel()
        return np.maximum(mean_sq - mean * mean, 0.0).astype(np.float64)
    Xd = np.asarray(X, dtype=np.float64)
    return np.var(Xd, axis=0).astype(np.float64)


def _l2_normalize(X: np.ndarray | sp.spmatrix):
    """Column-wise L2 normalization without centering (cosine, not Pearson)."""
    if sp.issparse(X):
        X = X.tocsr().astype(np.float64, copy=False)
        nrm = np.sqrt(np.asarray(X.multiply(X).sum(axis=0)).ravel()).astype(np.float64)
        nrm[nrm == 0] = 1.0
        return X @ sp.diags(1.0 / nrm)
    Xd = np.asarray(X, dtype=np.float64)
    nrm = np.linalg.norm(Xd, axis=0).astype(np.float64)
    nrm[nrm == 0] = 1.0
    return Xd / nrm


def _column_similarity(Xn, j: int) -> np.ndarray:
    """Return cosine column j as a dense 1-D array, sparse-safe."""
    col = Xn.T @ Xn[:, j]
    if sp.issparse(col):
        col = col.toarray()
    return np.asarray(col, dtype=np.float64).ravel()


def _init_selection(p: int, k: int, seed: int = 42) -> np.ndarray:
    np.random.seed(seed)
    return np.sort(np.random.choice(p, size=k, replace=False))


def _swap_loop(p, k, R, col_of, col_cache, diag_of, select, iters=10, tol=1e-6):
    """Incremental first-improvement swap, identical objective update to large_scale."""
    in_set = np.zeros(p, dtype=bool)
    in_set[select] = True
    for _ in range(iters):
        err_old = float(R[select].sum())
        for i in range(k):
            si = select[i]
            col_si = col_cache[si]
            for j in range(p):
                if in_set[j]:
                    continue
                delta = 2.0 * ((R[j] - col_si[j]) - (R[si] - diag_of(si)))
                if delta > 0:
                    col_j = col_of(j)
                    R += col_j - col_si
                    in_set[si] = False
                    in_set[j] = True
                    col_cache[j] = col_j
                    select[i] = j
                    si = j
                    col_si = col_j
        err_new = float(R[select].sum())
        if abs(err_new - err_old) / abs(err_old + 1e-10) < tol:
            break
    return np.sort(select)


def mici_large(X_var, X_sim, k: int, seed: int = 42, iters: int = 10):
    """Maximize sum of pairwise MICI (2*lambda2) by incremental swap.

    X_var supplies uncentered variance; X_sim supplies uncentered cosine.
    No p x p table is built.  For sparse X, X_var and X_sim may both be sparse.
    """
    var = _variance_1d(X_var)
    Xn = _l2_normalize(X_sim)
    p = Xn.shape[1]
    k = int(min(k, p - 1))

    def lam_from_sim(sim, j):
        tmp = (var + var[j]) ** 2 - 4.0 * var * var[j] * (1.0 - sim)
        out = var + var[j] - np.sqrt(np.maximum(tmp, 0.0) + 1e-8)
        out[j] = 0.0
        return out

    def col_of(j):
        sim = np.minimum(np.abs(_column_similarity(Xn, j)), 1.0) ** 2
        return lam_from_sim(sim, j)

    select = _init_selection(p, k, seed).tolist()
    cache = {j: col_of(j) for j in select}
    R = np.zeros(p, dtype=np.float64)
    for j in select:
        R += cache[j]
    return _swap_loop(p, k, R, col_of, cache, lambda j: 0.0, select, iters)


def mici_criterion(X, selected_cols, similarity_matrix=None) -> float:
    """Vectorized max_info_compress_index; identical upper-triangle objective.

    If similarity_matrix is provided it must be the full (p, p) cosine matrix;
    only the selected k x k block is sliced.  Otherwise cosine is computed on
    the selected k columns only, so no p x p allocation is made.
    """
    sel = np.asarray(selected_cols)
    if sel.size == 0:
        return 0.0
    Xs = X[:, sel]
    if sp.issparse(Xs):
        Xs = np.asarray(Xs.toarray(), dtype=np.float64)
    else:
        Xs = np.asarray(Xs, dtype=np.float64)

    if similarity_matrix is None:
        S = cosine_similarity(Xs.T).astype(np.float64)
        S[S > 1.0] = 1.0
    else:
        S = np.asarray(similarity_matrix, dtype=np.float64)[np.ix_(sel, sel)]

    S2 = S * S
    var = np.var(Xs, axis=0).astype(np.float64)
    total = var[:, None] + var[None, :]
    tmp = total * total - 4.0 * (var[:, None] * var[None, :]) * (1.0 - S2)
    lam = np.triu(total - np.sqrt(np.maximum(tmp, 0.0) + 1e-8), k=1)
    return float(lam.sum())
