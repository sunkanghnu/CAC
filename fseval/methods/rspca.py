"""RSPCA (sparse PCA) feature selection (search); scored by rspca_value."""
from __future__ import annotations

import numpy as np

from .base import BaseSelector
from ._legacy_metrics import rspca_value
from ._legacy_selectors import rs_pca


def _rs_pca_value(Xs: np.ndarray, sigma: float = 0.1, max_iter: int = 100,
                  m_cap: int | None = None) -> float:
    """RSPCA objective equivalent to _legacy_metrics._rs_pca_evaluate, without repeated matrix_rank."""
    from scipy.linalg import eigh
    from scipy.sparse.linalg import eigsh

    X = np.ascontiguousarray(Xs.T, dtype=float)      # (|S|, n_rows)
    ns, nf = X.shape
    m = max(1, int(round(0.1 * ns)))                 # projection dimension m = 0.1 * k
    if m_cap is not None:
        m = min(m, max(1, int(m_cap)))
    rng = np.random.default_rng(42)
    P, _ = np.linalg.qr(rng.random((ns, m)))
    d = np.ones((nf, 1))
    obj_new = 0.0
    rank_bound = min(ns, nf)
    for _ in range(int(max_iter)):
        obj_old = obj_new
        b = (X @ d) / np.sum(d)
        A = X - b
        B = A - P @ (P.T @ A)
        Bi = np.sqrt((B ** 2).sum(axis=0)) + np.finfo(float).eps
        d = (1.0 + sigma) * ((Bi + 2.0 * sigma) / (2.0 * (Bi + sigma) ** 2))
        d = d.reshape(-1, 1)
        df = d.ravel()
        xd = X @ df[:, None]
        Q = (X * df) @ X.T - (xd @ xd.T) / df.sum()
        if rank_bound > m:
            # Top-m eigenpairs of the PSD matrix Q.  Bern-SVD wins for small ns
            # (ARPACK setup dominates); ARPACK wins ~2x for ns >= 300 and is
            # machine-precision exact, so no dataset gate is needed.
            if ns >= 300:
                try:
                    w, V = eigsh(Q, k=m, which="LA")
                    P = V[:, np.argsort(w)]
                except Exception:
                    _, V = eigh(Q, subset_by_index=(ns - m, ns - 1), driver="evr")
                    P = V
            else:
                _, V = eigh(Q, subset_by_index=(ns - m, ns - 1), driver="evr")
                P = V                              # eigh returns these m columns (ascending)
        Oi = ((1.0 + sigma) * (Bi ** 2)) / (Bi + sigma)
        obj_new = float(np.sum(Oi))
        if abs(obj_new - obj_old) / (obj_old + 1e-10) < 0.001:
            break
    return obj_new


def _ipu_fast(Xt, rd, v, se, m, ks, W0, max_iter: int = 100):
    """Factorized _IPU that never builds the p x p matrix Q."""
    from scipy.linalg import eigh, pinv
    W = W0.copy()

    def _diag_p(Wc):
        a = rd[:, None] * (Xt.T @ Wc)             # YᵀW (n×k)
        c = v @ Wc                                 # vᵀW (k)
        QW = Xt @ (rd[:, None] * a) - np.outer(v, c) / se
        WtQW = a.T @ a - np.outer(c, c) / se
        G = QW @ pinv(WtQW)
        return np.einsum("ij,ij->i", G, QW)        # diag(P) without building p x p P

    S = None
    for _ in range(int(max_iter)):
        diagP = _diag_p(W)
        S_new = np.argsort(-diagP)[:ks]
        if S is not None and np.array_equal(np.sort(S), np.sort(S_new)):
            break                                  # fixed point once the selected set stops changing
        Z = Xt[S_new] * rd                         # Y_S (k×n)
        z = Z @ rd
        QSS = Z @ Z.T - np.outer(z, z) / se
        _, V = eigh(QSS, subset_by_index=(ks - m, ks - 1))
        S = S_new
        W = np.zeros_like(W)
        W[S] = V[:, -m:]
    return W, S


def _rank_degenerate_select(Xt, sigma, ks):
    """Rank-degenerate branch (k >= n-1): select by diag(Q) without a random basis."""
    p, n = Xt.shape
    d = np.ones(n)
    A = Xt - ((Xt @ d) / d.sum())[:, None]
    Bi = np.sqrt(np.einsum("ij,ij->j", A, A)) + np.finfo(float).eps
    del A
    d = (1 + sigma) * ((Bi + 2 * sigma) / (2 * (Bi + sigma) ** 2))
    se = d.sum()
    diagQ = np.empty(p)
    step = max(1, 4_000_000 // max(n, 1))          # block to avoid p x n temporaries
    for s in range(0, p, step):
        blk = Xt[s:s + step]
        diagQ[s:s + step] = (blk * blk) @ d - (blk @ d) ** 2 / se
    return np.argsort(-diagQ)[:ks]


def rs_pca_select(Xt, sigma, ks, max_iter: int = 100, ipu_max_iter: int = 100):
    """Factorized rs_pca for selection only; Xt is p x n (features x samples)."""
    p, n = Xt.shape
    ks = int(ks)
    m = ks
    if ks >= n - 1:                                # rank-degenerate branch; no p x k random basis
        return _rank_degenerate_select(Xt, sigma, ks)
    np.random.seed(42)
    W, _ = np.linalg.qr(np.random.rand(p, ks))
    d = np.ones(n)
    obj_new = 0.0
    S = np.argsort(-np.diag(W))[:ks]              # placeholder, overwritten in the first round
    for _ in range(int(max_iter)):
        obj_old = obj_new
        b = (Xt @ d) / d.sum()
        A = Xt - b[:, None]                        # X − b·eᵀ
        B = A - W @ (W.T @ A)                      # A − P(PᵀA)
        Bi = np.sqrt(np.einsum("ij,ij->j", B, B)) + np.finfo(float).eps
        del A, B
        d = (1 + sigma) * ((Bi + 2 * sigma) / (2 * (Bi + sigma) ** 2))
        W, S = _ipu_fast(Xt, np.sqrt(d), Xt @ d, d.sum(), m, ks, W,
                         max_iter=ipu_max_iter)
        obj_new = float(((1 + sigma) * Bi ** 2 / (Bi + sigma)).sum())
        if abs(obj_new - obj_old) / (abs(obj_old) + 1e-10) < 1e-3:
            break
    return np.asarray(S, dtype=int)


class RspcaSelector(BaseSelector):
    name = "rspca"
    display_name = "RSPCA"
    mode = "search"
    input = "raw"
    descending = False       # lower weighted-residual objective is better

    # Large-scale policy.  m_cap and row sampling are criterion approximations;
    # they are enabled only for genuinely large selected subsets / high p.
    auto_min_features = 1000
    auto_criterion_min_dim = 1000
    auto_criterion_max_iter = 30
    auto_m_cap = 50
    auto_criterion_rows = 1000
    auto_criterion_min_dim_jobs = 400

    def _subsample(self, X: np.ndarray) -> np.ndarray:
        n = X.shape[0]
        max_n = self._highdim.get("max_samples_for_graph")
        if max_n is None or n <= max_n:
            return X
        rng = np.random.default_rng(int((self._highdim or {}).get("sample_seed", 42)))
        return X[np.sort(rng.choice(n, max_n, replace=False))]

    def _search(self, n_features: int) -> np.ndarray:
        """Full-feature RSPCA solved directly for all k via the factorized rs_pca_select."""
        X = self._subsample(self._X)          # subsample rows only
        Xd = X.toarray() if hasattr(X, "toarray") else np.asarray(X, dtype=float)
        sigma = float(self.params.get("sigma", 0.1))
        p = Xd.shape[1]
        k = int(min(n_features, p))
        max_iter = int(self.params.get("ranking_max_iter", 100))
        ipu_max_iter = int(self.params.get("ipu_max_iter", 100))
        return rs_pca_select(np.ascontiguousarray(Xd.T, dtype=float), sigma, k,
                             max_iter=max_iter, ipu_max_iter=ipu_max_iter)

    def criterion(self, stats, X_metric, y_metric, X_org, selected) -> float:
        from .. import highdim
        sel = np.asarray(selected, dtype=int).ravel()
        if sel.size < 2:
            return 0.0
        X = self._criterion_rows(X_metric)
        Xs = highdim.dense_cols(X, sel)   # densify sparse input
        key = tuple(np.sort(sel).tolist())
        if not hasattr(self, "_crit_cache"):
            self._crit_cache = {}
        if key in self._crit_cache:
            return self._crit_cache[key]
        max_iter = self.params.get("criterion_max_iter")
        if max_iter is None:
            max_iter = (self.auto_criterion_max_iter
                        if sel.size >= self.auto_criterion_min_dim else 100)
        m_cap = self.params.get("criterion_m_cap")
        if m_cap is None and sel.size >= self.auto_criterion_min_dim:
            m_cap = self.auto_m_cap
        res = float(_rs_pca_value(Xs, float(self.params.get("sigma", 0.1)),
                                  max_iter=int(max_iter),
                                  m_cap=m_cap))
        self._crit_cache[key] = res
        return res

    def _criterion_rows(self, X_metric):
        max_n_cfg = self.params.get("max_samples_criterion")
        if max_n_cfg is None:
            p = int(X_metric.shape[1])
            max_n = (self.auto_criterion_rows
                     if p >= self.auto_min_features
                     and X_metric.shape[0] > self.auto_criterion_rows
                     else X_metric.shape[0])
        else:
            max_n = int(max_n_cfg)
        if X_metric.shape[0] <= max_n:
            return X_metric
        key = (X_metric.shape, max_n)
        if getattr(self, "_crit_row_key", None) == key:
            return self._crit_rows
        rng = np.random.default_rng(int((self._highdim or {}).get("sample_seed", 42)))
        ridx = np.sort(rng.choice(X_metric.shape[0], max_n, replace=False))
        self._crit_rows = X_metric[ridx]
        self._crit_row_key = key
        return self._crit_rows

    def criterion_column(self, stats, X_metric, y_metric, X_org, subsets) -> np.ndarray:
        subsets = np.asarray(subsets)
        if subsets.ndim == 1:
            subsets = subsets[None, :]
        q = subsets.shape[0]
        if q == 0:
            return np.zeros(0, dtype=float)
        jobs_cfg = self.params.get("criterion_jobs")
        if jobs_cfg is None:
            p = int(X_metric.shape[1])
            dmax = int(subsets.shape[1]) if subsets.ndim > 1 else 0
            jobs = (2 if q >= 4 and dmax >= self.auto_criterion_min_dim_jobs
                    and p >= self.auto_min_features else 1)
        else:
            jobs = int(jobs_cfg or 1)
        jobs = max(1, min(jobs, 4))

        def _one(i):
            return self.criterion(stats, X_metric, y_metric, X_org, subsets[i])

        if jobs > 1 and q > 1:
            from joblib import Parallel, delayed
            vals = Parallel(n_jobs=jobs, prefer="threads")(
                delayed(_one)(i) for i in range(q))
        else:
            vals = [_one(i) for i in range(q)]
        return np.asarray(vals, dtype=float)
