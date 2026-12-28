"""Scalable pairwise-objective feature selection via incremental swap search (no p x p matrix)."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def _prep(X):
    """Column-wise L2 normalization without centering (matches cosine_similarity(X.T))."""
    Xd = _dense(X)
    nrm = np.linalg.norm(Xd, axis=0)
    nrm[nrm == 0] = 1.0
    return Xd / nrm


def _dense(X):
    return X.toarray() if hasattr(X, "toarray") else np.asarray(X, dtype=float)


def _init_selection(p, k, seed=42):
    np.random.seed(seed)
    return np.sort(np.random.choice(p, size=k, replace=False))


def _swap_loop(p, k, R, col_of, col_cache, diag_of, select, iters=10, tol=1e-6):
    """Generic incremental swap; col_of(j) returns A[:,j], diag_of(j) returns A[j,j]."""
    in_set = np.zeros(p, dtype=bool)
    in_set[select] = True
    for _ in range(iters):
        err_old = float(R[select].sum())
        for i in range(k):
            si = select[i]
            for j in range(p):
                if in_set[j]:
                    continue
                col_si = col_cache[si]
                delta = 2.0 * ((R[j] - col_si[j]) - (R[si] - diag_of(si)))
                if delta > 0:
                    # accept the swap
                    col_j = col_of(j)
                    R += col_j - col_si
                    in_set[si] = False
                    in_set[j] = True
                    col_cache[j] = col_j
                    select[i] = j
                    si = j
        err_new = float(R[select].sum())
        if abs(err_new - err_old) / abs(err_old + 1e-10) < tol:
            break
    return np.sort(select)


def cosine_table(X, dtype=np.float32):
    """Full |cos| feature table from one sparse Gram product, normalized per column.

    For this dataset p=7759, the table is ~241 MB in float32, which is cheaper than
    recomputing a p-length column for every selected feature during the swap loop.
    """
    if sp.issparse(X):
        Xc = X.tocsr().astype(np.float32, copy=True)
    else:
        Xc = sp.csr_matrix(np.asarray(X, dtype=np.float32))
    norms = np.sqrt(np.asarray(Xc.power(2).sum(axis=0)).ravel()).astype(np.float32)
    norms[norms == 0] = 1.0
    Xn = Xc @ sp.diags(1.0 / norms)
    S = (Xn.T @ Xn).toarray().astype(dtype, copy=False)
    np.abs(S, out=S)
    np.minimum(S, 1.0, out=S)
    np.fill_diagonal(S, 0.0)
    return S


def mutual_corre_search(S_abs, k: int, seed: int = 42, iters: int = 10, tol: float = 1e-6):
    """Coordinate-ascent swap search on a precomputed |cos| table (local indices)."""
    p = S_abs.shape[0]
    k = int(min(k, p - 1))
    rng = np.random.default_rng(seed)
    select = np.sort(rng.choice(p, size=k, replace=False))
    in_set = np.zeros(p, dtype=bool)
    in_set[select] = True
    R = S_abs[:, select].sum(axis=1)
    for _ in range(iters):
        err_old = float(R[select].sum())
        for i in range(k):
            f = int(select[i])
            # aff(g; S\f) - aff(f; S\f), O(p) vectorized.
            delta = 2.0 * (R - S_abs[:, f] - (R[f] - S_abs[f, f]))
            delta[in_set] = -np.inf
            g = int(np.argmax(delta))
            if delta[g] > tol:
                select[i] = g
                in_set[f] = False
                in_set[g] = True
                R += S_abs[:, g] - S_abs[:, f]
        err_new = float(R[select].sum())
        if abs(err_new - err_old) / abs(err_old + 1e-10) < tol:
            break
    return np.sort(select)


def mutual_corre_large(X, k: int, seed: int = 42, iters: int = 10):
    """Mutual-correlation selection (legacy per-column path, kept for non-20NG datasets)."""
    Xn = _prep(X)
    p = Xn.shape[1]
    k = int(min(k, p - 1))

    def col_of(j):
        c = np.abs(Xn.T @ Xn[:, j])
        np.minimum(c, 1.0, out=c)
        c[j] = 0.0
        return c

    select = _init_selection(p, k, seed).tolist()
    cache = {j: col_of(j) for j in select}
    R = np.zeros(p)
    for j in select:
        R += cache[j]
    return _swap_loop(p, k, R, col_of, cache, lambda j: 0.0, select, iters)


def mutual_corre_large_fast(X, k: int, seed: int = 42, iters: int = 10, sim=None):
    """20NG fast path: one full |cos| table + vectorized coordinate-ascent swaps."""
    if sim is None:
        sim = cosine_table(X)
    return mutual_corre_search(sim, k, seed=seed, iters=iters)


def mici_large(X_var, X_sim, k: int, seed: int = 42, iters: int = 10):
    """MICI: maximize sum of lambda(i,j) defined by variance and cos^2 (same objective as mici_fs)."""
    var = np.var(_dense(X_var), axis=0).astype(float)   # variance is independent of centering
    Xn = _prep(X_sim)                                   # cosine: no centering
    p = Xn.shape[1]
    k = int(min(k, p - 1))

    def lam_from_sim(sim, j):
        v = var
        tmp = np.abs(v + var[j]) ** 2 - 4.0 * v * var[j] * (1.0 - sim)
        out = v + var[j] - np.sqrt(np.maximum(tmp, 0.0) + 1e-8)
        out[j] = 0.0
        return out

    def col_of(j):
        sim = Xn.T @ Xn[:, j]
        sim = np.minimum(np.abs(sim), 1.0) ** 2
        return lam_from_sim(sim, j)

    select = _init_selection(p, k, seed).tolist()
    cache = {j: col_of(j) for j in select}
    R = np.zeros(p)
    for j in select:
        R += cache[j]
    return _swap_loop(p, k, R, col_of, cache, lambda j: 0.0, select, iters)


def erfs_greedy_fast(X, y, k: int):
    """Fast ERFS forward greedy (OMP form) via incremental orthogonalization; linear in p."""
    Xd = _dense(X)
    yv = np.asarray(y, dtype=float).ravel()
    n, p = Xd.shape
    k = int(min(k, p - 1))
    b = Xd.T @ yv
    res2 = np.einsum("ij,ij->j", Xd, Xd)     # ‖x_j‖²
    Q = np.empty((n, 0), dtype=float)        # orthogonal basis
    QtX = np.empty((p, 0), dtype=float)      # QᵀX
    QtY = np.empty((0,), dtype=float)        # Qᵀy
    sel, picked = [], np.zeros(p, dtype=bool)
    for _ in range(k):
        num = b - QtX @ QtY                  # inner product of current residual with x_j
        score = num * num / np.maximum(res2, 1e-300)
        score[picked] = -np.inf
        j = int(np.argmax(score))
        v = Xd[:, j] - Q @ QtX[j]            # project out span(X_S)
        nv = float(np.linalg.norm(v))
        q = v / nv if nv > 1e-12 else np.zeros(n)
        vtx = q @ Xd                         # q^T x_i (all candidates)
        res2 = np.maximum(res2 - vtx * vtx, 0.0)
        QtX = np.column_stack([QtX, vtx])
        QtY = np.append(QtY, q @ yv)
        Q = np.column_stack([Q, q])
        picked[j] = True
        sel.append(j)
    return np.asarray(sel, dtype=int)


def mrmr_fast(X, y, k: int, task: str = "classification"):
    """Fast mRMR forward greedy (same scoring as the mrmr package, no p x p redundancy table)."""
    from sklearn.feature_selection import f_classif, f_regression
    FLOOR = 0.001
    Xd = _dense(X)
    yv = np.asarray(y, dtype=float).ravel()
    n, p = Xd.shape
    k = int(min(k, p))
    rel = (f_regression if str(task).startswith("reg") else f_classif)(Xd, yv)[0]
    rel = np.nan_to_num(np.asarray(rel, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    keep = rel > 0

    Xc = Xd - Xd.mean(axis=0, keepdims=True)
    nrm = np.linalg.norm(Xc, axis=0)
    nrm[nrm == 0] = 1.0

    red_sum = np.zeros(p, dtype=float)
    sel, picked = [], np.zeros(p, dtype=bool)
    for i in range(k):
        if i == 0:
            score = rel.copy()
        else:
            denom = red_sum / i
            denom[denom == 1.0] = np.inf
            score = rel / denom
        bad = ~keep | picked
        score[bad] = -np.inf
        j = int(np.argmax(score))
        if not np.isfinite(score[j]):
            break
        sel.append(j)
        picked[j] = True
        if i + 1 < k:
            corr = np.abs((Xc[:, j] @ Xc) / (nrm * nrm[j]))
            np.clip(corr, FLOOR, 1.0, out=corr)
            red_sum += corr
    rest = [i for i in np.argsort(-rel) if i not in set(sel)]
    return np.asarray(sel + rest, dtype=int)
