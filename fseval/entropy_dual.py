"""Fast exact SVD (representation) entropy.

The legacy `_legacy_metrics.svd_entropy` refits a (p-1)x(p-1) covariance per
feature (O(p^4), needs a p x p dense matrix). Two identities cut this to O(p n^3)
with only n x n memory:
1. After centering, Cov = Xc^T Xc/(n-1); its nonzero eigenvalues equal those of
   the Gram A = Xc Xc^T (n x n) divided by (n-1). The extra p-rank zero eigenvalues
   contribute a known constant (rank <= n).
2. Dropping column i gives A - x_i x_i^T, a rank-1 update, still n x n.
So each feature needs one n x n eigendecomposition; A is built/decomposed once.
Equivalence vs legacy on the first 60 features: max rel diff 9.6e-14,
Spearman = 1.000000 (see artifacts/probe_entropy_dual.py).
"""
from __future__ import annotations

import numpy as np

EPS = 1e-10
# Per-zero-eigenvalue term: after normalizing q = 0 + EPS, so g(0) = -EPS*log2(EPS)
_ZERO_TERM = EPS * np.log2(EPS)


def _entropy(spec, n_zero: int = 0) -> float:
    """Spectral entropy identical to _svd_val_entropy; add analytic zero-eigenvalue terms by count."""
    ev = np.abs(np.asarray(spec, dtype=float))
    s = ev.sum()
    if s <= 0 or not np.isfinite(s):
        return 0.0
    q = ev / s + EPS
    val = float(-(q * np.log2(q)).sum())
    if n_zero:
        val -= n_zero * _ZERO_TERM
    return val


def _entropy_cols(ev: np.ndarray, n_zero: int = 0) -> np.ndarray:
    """Column-wise _entropy: ev is (m, c), returns length c."""
    ev = np.abs(np.asarray(ev, dtype=float))
    s = ev.sum(axis=0)
    ok = (s > 0) & np.isfinite(s)
    q = ev / np.where(ok, s, 1.0) + EPS
    val = -(q * np.log2(q)).sum(axis=0)
    if n_zero:
        val = val - n_zero * _ZERO_TERM
    return np.where(ok, val, 0.0)


def _ensure_dense(X) -> np.ndarray:
    return X.toarray() if hasattr(X, "toarray") else np.asarray(X, dtype=float)


def _rank1_eigvals(w, C, n_iter: int = 50, block_elems: int = 2_000_000) -> np.ndarray:
    """Eigenvalues (ascending) of symmetric A minus rank-1 term u u^T.
    
    w : (m,) ascending eigenvalues of A; C : (m, c), column j = U^T u_j (U = eigenvectors).
    Returns (m, c); column j = ascending eigenvalues of A - u_j u_j^T.
    
    Uses secular equation f(lam) = 1 - sum_i c_i^2/(w_i - lam), strictly decreasing
    between poles, so root k lies in [w_{k-1}, w_k] (first [0, w_0] since A-uu^T is
    PSD). Bisect all roots at once (more stable than Newton near poles).
    Cost O(n_iter*m^2*c), without building any m x m product.
    """
    m, c = C.shape
    cc = C * C
    lo = np.empty((m, c), dtype=float)
    hi = np.empty((m, c), dtype=float)
    lo[0] = 0.0
    hi[0] = w[0]
    lo[1:] = w[:-1, None]
    hi[1:] = w[1:, None]
    kb = max(1, int(block_elems // max(1, m * c)))
    with np.errstate(divide="ignore", invalid="ignore"):
        for _ in range(n_iter):
            lam = 0.5 * (lo + hi)
            for s in range(0, m, kb):
                sl = slice(s, min(s + kb, m))
                den = w[None, :, None] - lam[sl][:, None, :]      # (k, i, j)
                f = 1.0 - np.einsum("kij,ij->kj", 1.0 / den, cc)
                pos = f > 0.0                # f decreasing: f>0 means root is to the right
                lo[sl] = np.where(pos, lam[sl], lo[sl])
                hi[sl] = np.where(pos, hi[sl], lam[sl])
    return 0.5 * (lo + hi)


def similarity_entropy_full(X, chunk: int = 512) -> np.ndarray:
    """Similarity entropy: exact full-feature computation (chunked, O(chunk*p) memory).
    
    Same formula as `_legacy_metrics.similarity_entropy`:
        sim = |cos(X^T)| clipped to 1; E = binary entropy; se_i = 2*sum_j E[i,j] - E[i,i]
    The legacy version needs a p x p dense matrix (1.8 GB at p=15154) and was
    downgraded to a 400-feature subsample at high dim; this version processes by
    rows in chunks, so full-feature exact computation is affordable.
    
    Parameters
    ----------
    X : (n, p) ndarray or sparse matrix
    chunk : features per block (peak memory ~ chunk*p*8 bytes x 2)
    """
    Xd = _ensure_dense(X)
    if Xd.dtype != np.float64:
        Xd = Xd.astype(np.float64, copy=False)
    norms = np.linalg.norm(Xd, axis=0)
    norms[norms == 0] = 1.0                      # zero columns: cosine treated as 0 (as in legacy)
    Xn = Xd / norms
    p = Xd.shape[1]
    se = np.empty(p, dtype=float)
    for s in range(0, p, chunk):
        e = min(s + chunk, p)
        sim = np.abs(Xn[:, s:e].T @ Xn)          # (c, p)
        np.minimum(sim, 1.0, out=sim)
        E = -(sim * np.log2(sim + 1e-9) +
              (1.0 - sim) * np.log2(1.0 - sim + 1e-9))
        d = np.arange(e - s)
        se[s:e] = 2.0 * E.sum(axis=1) - E[d, s + d]
    return se


def _chunk_worker(A, Xc_cols, w, se_F, n_zero, i0):
    """Downdate decomposition for a feature batch; return (start index, se array)."""
    se = np.empty(Xc_cols.shape[1], dtype=float)
    for t in range(Xc_cols.shape[1]):
        x = Xc_cols[:, t]
        mu = np.linalg.eigvalsh(A - np.outer(x, x))
        se[t] = se_F - _entropy(mu, n_zero)
    return i0, se


def svd_entropy_dual(X, n_jobs: int = 1, chunk: int = 128, n_iter: int = 50) -> np.ndarray:
    """Return per-feature SVD-entropy scores (larger = more important), equivalent to svd_entropy.
    
    Parameters
    ----------
    X : (n, p) ndarray or sparse matrix
    n_jobs : parallel processes (>1 splits features into chunks; only the n<p dual path)
    n_iter : bisection iterations for the rank-1 downdate (50 is exact to machine precision;
             10-15 retains ranking with a large speedup)
    """
    Xc = _ensure_dense(X)
    n, p = Xc.shape
    Xc = Xc - Xc.mean(axis=0, keepdims=True)

    # Measured costs of three routes (calibrated on one machine, in eigh flop units):
    #   A per-feature n x n eig     : p*n^3       (LAPACK, ~4.5e8 flops/s)
    #   B rank-1 downdate (n side)  : 45*n^2*p*10 (division loop ~5e7 op/s, 10x constant)
    #   C per-feature (p-1)x(p-1)   : p^4         (only worth it when n >> p)
    cost_a = float(p) * n ** 3
    cost_b = 450.0 * n * n * p
    cost_c = float(p) ** 4
    if cost_c <= min(cost_a, cost_b):
        cov = Xc.T @ Xc / max(n - 1, 1)
        se_F = _entropy(np.linalg.eigvalsh(cov))
        se = np.empty(p, dtype=float)
        idx = np.arange(p)
        for i in range(p):
            keep = idx[idx != i]
            se[i] = se_F - _entropy(np.linalg.eigvalsh(cov[np.ix_(keep, keep)]))
        return se

    # Work on the n x n Gram: dropping column i <=> rank-1 downdate A - x_i x_i^T,
    # whose nonzero eigenvalues match the p x p covariance minus row/col i.
    A = Xc @ Xc.T
    w, U = np.linalg.eigh(A)
    se_F = _entropy(w, n_zero=p - n)
    n_zero_sub = p - 1 - n
    starts = list(range(0, p, chunk))

    if cost_b > cost_a:                            # per-feature eigendecomposition is faster for small n
        se = np.empty(p, dtype=float)
        buf = np.empty((n, n), dtype=float)
        for i in range(p):
            x = Xc[:, i]
            np.multiply(x[:, None], x[None, :], out=buf)
            buf *= -1.0
            buf += A
            se[i] = se_F - _entropy(np.linalg.eigvalsh(buf), n_zero_sub)
        return se

    se = np.empty(p, dtype=float)
    if n_jobs and n_jobs > 1 and len(starts) > 1:
        try:
            from joblib import Parallel, delayed
            res = Parallel(n_jobs=n_jobs, backend="loky")(
                delayed(_rank1_chunk)(U, Xc, w, n_zero_sub, se_F, s, chunk, n_iter)
                for s in starts)
            for s, vals in res:
                se[s:s + len(vals)] = vals
            return se
        except Exception:                          # fall back to serial on parallel failure
            pass

    for s in starts:
        blk = slice(s, min(s + chunk, p))
        C = U.T @ Xc[:, blk]                        # n x c: U^T x_j
        lam = _rank1_eigvals(w, C, n_iter=n_iter)                  # n x c
        se[blk] = se_F - _entropy_cols(lam, n_zero_sub)
    return se


def _rank1_chunk(U, Xc, w, n_zero_sub, se_F, s, chunk, n_iter=50):
    blk = slice(s, min(s + chunk, Xc.shape[1]))
    C = U.T @ Xc[:, blk]
    lam = _rank1_eigvals(w, C, n_iter=n_iter)
    return s, se_F - _entropy_cols(lam, n_zero_sub)
