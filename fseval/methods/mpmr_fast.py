"""Exact full-feature MPMR with incremental criterion evaluation."""
from __future__ import annotations

import numpy as np


def objective(X, S):
    """Compute err(S) directly, for validation."""
    X = X.toarray() if hasattr(X, "toarray") else np.asarray(X, dtype=float)
    S = np.asarray(S, dtype=int)
    C = X.T @ X
    M = C[np.ix_(S, S)]
    B = np.linalg.pinv(M) @ C[S, :]
    R = X - X[:, S] @ B
    return float(np.linalg.norm(R) ** 2)


def mpmr_full(X, num_selected_feature, iters: int = 10, seed: int = 42,
              tol: float = 1e-6, verbose: bool = False):
    """Return sorted selected feature indices (length num_selected_feature)."""
    X = X.toarray() if hasattr(X, "toarray") else np.asarray(X, dtype=float)
    n, p = X.shape
    k = int(min(num_selected_feature, p - 1))
    C = X.T @ X                      # p×p
    trC = float(np.trace(C))
    G = C @ C                        # p×p, O(p³)

    rng = np.random.default_rng(seed)
    S = np.sort(rng.choice(p, size=k, replace=False))
    inS = np.zeros(p, dtype=bool)
    inS[S] = True

    prev = None
    for it in range(iters):
        for i in range(k):
            M = C[np.ix_(S, S)]
            A = G[np.ix_(S, S)]
            Minv = np.linalg.pinv(M)
            cur = float(trC - np.einsum("ab,ba->", Minv, A))
            e_i = np.zeros(k)
            e_i[i] = 1.0
            rowM = M[i, :].copy()
            best, bj = cur, -1
            for j in range(p):
                if inS[j]:
                    continue
                d = C[j, S] - rowM              # new i-th row increment (M side)
                d[i] = C[j, j] - M[i, i]
                # rank-3 update of M-prime
                U = np.column_stack((e_i, d, e_i))
                V = np.column_stack((d, e_i, -d[i] * e_i))
                W = np.eye(3) + V.T @ Minv @ U
                dM = -((Minv @ U) @ np.linalg.pinv(W) @ (V.T @ Minv))
                Mp = Minv + dM
                Ap = A.copy()
                Ap[i, :] = G[j, S]
                Ap[:, i] = Ap[i, :]
                Ap[i, i] = G[j, j]
                cand = float(trC - np.einsum("ab,ba->", Mp, Ap))
                if cand < best - 1e-12:
                    best, bj = cand, j
            if bj >= 0:
                inS[S[i]] = False
                S[i] = bj
                inS[bj] = True
        M = C[np.ix_(S, S)]
        A = G[np.ix_(S, S)]
        err = float(trC - np.einsum("ab,ba->", np.linalg.pinv(M), A))
        if verbose:
            print("    iter %d err %.10f" % (it, err), flush=True)
        if prev is not None and abs(err - prev) / (abs(prev) + 1e-10) < tol:
            break
        prev = err
    return np.sort(S)


def mpmr_search(X, num_selected_feature, iters: int = 10, tol: float = 1e-6,
                seed: int = 42, G=None, C=None, verbose: bool = False):
    """Batch MPMR: one base factorization per position, candidates evaluated as p-vectors."""
    X = X.toarray() if hasattr(X, "toarray") else np.asarray(X, dtype=float)
    n, p = X.shape
    k = int(min(num_selected_feature, p - 1))
    if C is None:
        C = X.T @ X
    trC = float(np.trace(C))
    if G is None:
        G = C @ C          # O(p^3); cache across k (see mpmr.py)
    diagC = np.diag(C).copy()
    diagG = np.diag(G).copy()
    tiny = np.finfo(float).tiny

    np.random.seed(seed)
    S = np.sort(np.random.choice(p, size=k, replace=False))
    inS = np.zeros(p, dtype=bool)
    inS[S] = True

    def value(sel):
        M = C[np.ix_(sel, sel)]
        A = G[np.ix_(sel, sel)]
        return trC - float(np.trace(np.linalg.pinv(M) @ A))

    prev = None
    for it in range(iters):
        e_old = value(S)
        e_cur = e_old
        # Rebuild M, A, M^{-1} only when S changes; use the delete-one inverse
        # identity in O(k^2) instead of an SVD per position.
        M = A = Minv = None
        idx_all = np.arange(k)
        for i in range(k):
            if Minv is None:
                M = C[np.ix_(S, S)]
                A = G[np.ix_(S, S)]
                Minv = np.linalg.pinv(M)
            idx = idx_all != i
            z = Minv[i, i]
            if abs(z) > 1e-14:
                P = Minv[np.ix_(idx, idx)] - np.outer(Minv[idx, i], Minv[i, idx]) / z
            else:
                P = np.linalg.pinv(M[np.ix_(idx, idx)])
            Ab = A[np.ix_(idx, idx)]
            base = S[idx]
            T0 = float(np.einsum("ab,ba->", P, Ab))
            Cb = C[base, :]                     # (m, p)
            Gb = G[base, :]                     # (m, p)
            Y2 = P @ Cb                         # u_j = P c_j
            Y1 = (P @ Ab) @ Y2                  # (P A_b P) c_j
            q = np.einsum("ip,ip->p", Y1, Cb)   # c_jᵀ(P A_b P)c_j
            s = np.einsum("ip,ip->p", Y2, Gb)   # (P c_j)ᵀ g_j
            d = diagC - np.einsum("ip,ip->p", Y2, Cb)
            err = trC - T0 - (q - 2.0 * s + diagG) / np.maximum(d, tiny)
            err[base] = np.inf
            j = int(np.argmin(err))
            if err[j] < e_cur:
                e_cur = float(err[j])
                inS[S[i]] = False
                S[i] = j
                inS[j] = True
                Minv = None                     # S changed; rebuild M / A / M^{-1} next round
        e_new = value(S)
        if verbose:
            print("    iter %d  err %.10f" % (it, e_new), flush=True)
        if abs(e_new - e_old) / (abs(e_old) + 1e-10) < tol:
            break
        prev = e_new
    return np.sort(S)


def estimate_seconds(p: int, k: int, iters: int = 10) -> float:
    """Rough runtime estimate in seconds."""
    return p ** 3 / 2.0e10 + iters * k * (k * k * p) / 2.0e10


def mpmr_greedy(X, num_selected_feature):
    """Greedy forward selection via column-pivoted QR (single pass, no outer iterations)."""
    import scipy.linalg as sla
    X = X.toarray() if hasattr(X, "toarray") else np.asarray(X, dtype=float)
    p = X.shape[1]
    k = int(min(num_selected_feature, p))
    if k <= 0:
        return np.zeros(0, dtype=int)
    _, _, piv = sla.qr(X, mode="economic", pivoting=True, check_finite=False)
    return np.sort(np.asarray(piv[:k], dtype=int))
