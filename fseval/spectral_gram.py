"""Shared n x n Gram utilities for Representation Entropy and SPECtrum.

Both methods only need an n x n Gram of the (row-sampled) data:

* Representation Entropy: centered Gram Gc, then rank-1 downdates per feature.
* SPECtrum: cosine-normalized Gram, kNN graph, then spectral projection scores.

Building G = X X^T once and caching it lets the two selectors share the O(n^2 p)
work on the same side.  The SPEC graph is reconstructed exactly from the cosine
Gram (including self-loops, matching skfeature's construct_W), and the score
formula is vectorized across all p features instead of a Python loop.
"""
from __future__ import annotations

import weakref

import numpy as np
import scipy.sparse as sp

from .entropy_dual import _entropy, _entropy_cols, _rank1_eigvals

_GRAM_CACHE = {}


def _as_sparse_or_ndarray(X):
    return X


def build_gram(X, max_rows: int | None = 3000, seed: int = 42, dtype=np.float64):
    """Return (Xs, G, diag, row_sums, total) for the cached Gram of X.

    Xs is the row-sampled matrix used for all downstream feature statistics;
    G = Xs Xs^T is dense float64, diag = diag(G), row_sums = G 1, total = 1^T G 1.
    The cache is per object identity and keeps a weak reference to X, so RE and
    SPEC on the same side share one multiplication.
    """
    n = int(X.shape[0])
    if max_rows is not None and n > int(max_rows):
        rng = np.random.default_rng(int(seed))
        ridx = np.sort(rng.choice(n, int(max_rows), replace=False))
        Xs = X[ridx]
    else:
        Xs = X
    key = (id(X), tuple(X.shape), max_rows, int(seed), np.dtype(dtype).str)
    entry = _GRAM_CACHE.get(key)
    if entry is not None and entry[0]() is X:
        return entry[1]
    if sp.issparse(Xs):
        G = np.asarray((Xs @ Xs.T).toarray(), dtype=dtype)
    else:
        G = np.asarray(Xs @ Xs.T, dtype=dtype)
    G = np.ascontiguousarray(G)
    diag = np.diag(G).copy()
    row_sums = G.sum(axis=1, dtype=np.float64)
    total = float(row_sums.sum())
    data = (Xs, G, diag, row_sums, total)
    try:
        ref = weakref.ref(X)
    except TypeError:
        ref = lambda: X
    _GRAM_CACHE[key] = (ref, data)
    return data


def _subset_gram(G, diag, row_sums, total, ridx):
    """Gram of a row subset, obtained by slicing the shared Gram (no new X X^T)."""
    Gs = G[np.ix_(ridx, ridx)]
    ds = np.diag(Gs).copy()
    ss = Gs.sum(axis=1, dtype=np.float64)
    return Gs, ds, ss, float(ss.sum())


def cosine_graph(G, diag, k: int = 5):
    """Exact reproduction of skfeature construct_W(metric='cosine', kNN, binary).

    construct_W includes self as the first neighbor, then symmetrizes by taking
    the union of directed kNN edges.  Keeping the self-loop matters: without it
    the degree matrix and, consequently, every SPEC score change.
    """
    n = G.shape[0]
    dn = np.sqrt(np.maximum(np.asarray(diag, dtype=np.float64), 1e-12))
    Gn = G / dn[:, None] / dn[None, :]
    np.clip(Gn, -1.0, 1.0, out=Gn)
    kk = min(int(k) + 1, n)
    idx = np.argsort(-Gn, axis=1)[:, :kk]
    rows = np.repeat(np.arange(n), kk)
    W = sp.csr_matrix((np.ones(n * kk, dtype=np.float64),
                       (rows, idx.ravel())), shape=(n, n))
    bigger = W.T > W
    W = (W - W.multiply(bigger) + W.T.multiply(bigger)).tocsr()
    return W


def spec_scores_from_gram(Xs, G, diag, k: int = 5, chunk: int = 512):
    """Vectorized SPECtrum style=0 raw scores for all features.

    Matches skfeature SPEC.spec(..., style=0, mode='raw') exactly when W is the
    same: score_i = sum_{j<n-1} s_j * (u_j^T f_i)^2 / (1 - (v^T f_i)^2),
    with f_i = D^{1/2} x_i / ||D^{1/2} x_i||.
    """
    W = cosine_graph(G, diag, k=k)
    d = np.asarray(W.sum(axis=1)).ravel()
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = np.power(d, -0.5)
    d1[~np.isfinite(d1)] = 0.0
    d2 = np.sqrt(d)
    L = sp.diags(d) - W
    Lh = sp.diags(d1) @ L @ sp.diags(d1)
    w_s, U = np.linalg.eigh(Lh.toarray())
    w_s = w_s[::-1]
    U = U[:, ::-1]
    v = d2 / (np.linalg.norm(d2) + 1e-30)

    n, p = Xs.shape
    scores = np.empty(p, dtype=np.float64)
    for a in range(0, p, int(chunk)):
        b = min(a + int(chunk), p)
        Xb = Xs[:, a:b]
        Xb = Xb.toarray() if sp.issparse(Xb) else np.asarray(Xb, dtype=np.float64)
        F = Xb * d2[:, None]
        nrm = np.linalg.norm(F, axis=0)
        ok = nrm > 100.0 * np.spacing(1)
        Fn = F.copy()
        Fn[:, ok] /= nrm[ok]
        A = U.T @ Fn
        A2 = A * A
        num = w_s[:-1] @ A2[:-1]
        den = 1.0 - (v @ Fn) ** 2
        with np.errstate(divide="ignore", invalid="ignore"):
            val = num / den
        scores[a:b] = np.where(ok, val, 1000.0)
    return scores


def rep_scores_for_rows(X, max_rows: int = 3000,
                        seed: int = 42, n_iter: int = 6, chunk: int = 128):
    """Convenience: build the shared Gram once, then score every feature from it."""
    Xs, G, diag, row_sums, total = build_gram(X, max_rows=max_rows, seed=seed)
    return rep_scores_from_gram(Xs, G, diag, row_sums, total,
                                n_iter=n_iter, chunk=chunk)


def rep_scores_exact_columns(Xs, G, row_sums, total, cols, n_iter: int = 50):
    """Exact leave-one-feature-out scores for a column subset, from the shared Gram."""
    n, p = Xs.shape
    mu = np.asarray(Xs.mean(axis=0)).ravel()
    Gc = G - (row_sums[:, None] + row_sums[None, :]) / n + (total / (n * n))
    Gc = (Gc + Gc.T) * 0.5
    w, U = np.linalg.eigh(Gc)
    se_F = _entropy(w, n_zero=max(p - n, 0))
    cols = np.asarray(cols, dtype=int)
    Xb = Xs[:, cols]
    Xb = Xb.toarray() if sp.issparse(Xb) else np.array(Xb, copy=True)
    Xb -= mu[cols]
    C = U.T @ Xb
    lam = _rank1_eigvals(w, C, n_iter=int(n_iter))
    return se_F - _entropy_cols(lam, n_zero=max(p - 1 - n, 0))


def spec_scores_for_X(X, max_rows: int = 3000, seed: int = 42, k: int = 5,
                      chunk: int = 512):
    """Convenience: shared Gram, then vectorized SPEC scores for all p."""
    Xs, G, diag, _row_sums, _total = build_gram(X, max_rows=max_rows, seed=seed)
    return spec_scores_from_gram(Xs, G, diag, k=k, chunk=chunk)


def rep_scores_from_gram(Xs, G, diag, row_sums, total, n_iter: int = 6,
                         chunk: int = 128):
    """Per-feature SVD entropy from the centered Gram, with rank-1 downdates.

    Same leave-one-feature-out definition as entropy_dual.svd_entropy_dual.  The
    centered Gram is obtained from G by the standard rank-1 correction, and the
    downdated eigenvalues are solved by the existing secular-equation routine.
    """
    n, p = Xs.shape
    mu = Xs.mean(axis=0)
    mu = np.asarray(mu).ravel()
    Gc = G - (row_sums[:, None] + row_sums[None, :]) / n + (total / (n * n))
    Gc = (Gc + Gc.T) * 0.5
    w, U = np.linalg.eigh(Gc)
    se_F = _entropy(w, n_zero=max(p - n, 0))
    n_zero_sub = max(p - 1 - n, 0)
    scores = np.empty(p, dtype=np.float64)
    for a in range(0, p, int(chunk)):
        b = min(a + int(chunk), p)
        Xb = Xs[:, a:b]
        Xb = Xb.toarray() if sp.issparse(Xb) else np.array(Xb, copy=True)
        Xb -= mu[a:b]
        C = U.T @ Xb
        lam = _rank1_eigvals(w, C, n_iter=int(n_iter))
        scores[a:b] = se_F - _entropy_cols(lam, n_zero=n_zero_sub)
    return scores
