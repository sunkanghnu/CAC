"""BAHSIC (HSIC backward elimination, Song et al., 2007)."""
from __future__ import annotations

import numpy as np

from .base import BaseSelector
from .. import highdim
from ..logging_utils import get_logger

log = get_logger()


_TRI_CACHE = {}


def _tri_indices(n: int, k: int = 1):
    """Cached triu indices (avoid regenerating ~2e6 indices per feature)."""
    key = (n, k)
    if key not in _TRI_CACHE:
        _TRI_CACHE[key] = np.triu_indices(n, k=k)
    return _TRI_CACHE[key]


def _median_flat(flat: np.ndarray) -> float:
    """Exact median via quickselect (O(n)); matches np.median."""
    m = flat.size
    if m == 0:
        return 1.0
    if m % 2 == 1:
        return float(np.partition(flat, m // 2)[m // 2])
    hi = m // 2
    part = np.partition(flat, (hi - 1, hi))
    return float((part[hi - 1] + part[hi]) / 2.0)


def _rbf_gram(X: np.ndarray, width=None) -> np.ndarray:
    """RBF kernel Gram matrix; width defaults to median pairwise distance."""
    n = X.shape[0]
    s1 = (X ** 2).sum(axis=1, keepdims=True)
    d2 = s1 + s1.T - 2.0 * (X @ X.T)
    d2 = np.clip(d2, 0, None)
    if width is None:
        flat = d2[_tri_indices(n, k=1)]
        med = _median_flat(flat)
        width = np.sqrt(max(med, 1e-12))
    return np.exp(-d2 / (2.0 * width ** 2))


def _center_gram(K: np.ndarray) -> np.ndarray:
    """Double centering H K H via row/column means (O(n^2))."""
    return (K - K.mean(axis=0, keepdims=True) - K.mean(axis=1, keepdims=True)
            + K.mean())


def _hsic_from_centered(Kx: np.ndarray, A: np.ndarray, scale: float) -> float:
    """HSIC = sum(Kx*A)/(n-1)^2 with centered A = H Ky H."""
    return float(np.sum(Kx * A) * scale)


def _onehot_y(y, n_classes=None) -> np.ndarray:
    yv = np.asarray(y).astype(int).ravel()
    if n_classes is None:
        n_classes = int(yv.max()) + 1
    Y = np.zeros((yv.size, int(n_classes)), dtype=float)
    Y[np.arange(yv.size), yv] = 1.0
    return Y - Y.mean(axis=0, keepdims=True)


def _centered_y_cached(yr, n: int, mrow: int, seed: int, owner) -> np.ndarray:
    """Cache centered A = H Ky H per (y, n) on the selector instance."""
    import hashlib
    arr = np.ascontiguousarray(np.asarray(yr, dtype=float))
    dig = hashlib.blake2b(arr.tobytes(), digest_size=8).hexdigest()
    cache = getattr(owner, "_A_cache", None)
    if cache is None:
        cache = {}
        owner._A_cache = cache
    kernel = str(getattr(owner, "params", {}).get("label_kernel", "rbf"))
    key = (n, mrow, seed, dig, kernel)
    A = cache.get(key)
    if A is None:
        if kernel == "onehot_linear" and getattr(owner, "_task", "") == "classification":
            Y = _onehot_y(yr)
            A = Y @ Y.T
        else:
            A = _center_gram(_rbf_gram(arr.reshape(-1, 1)))
        cache.clear()
        cache[key] = A
    return A


def _hsic_from_A(Kx: np.ndarray, A: np.ndarray, scale: float) -> float:
    """HSIC(Kx;Ky) from precomputed centered A = H Ky H."""
    return float(np.sum(Kx * A) * scale)


def _sparse_hsic(A: np.ndarray, x: np.ndarray, w2: float = 1e-12) -> float:
    """Exact HSIC sum for a feature with df < n/4, in O(df^2).

    For df < n/4 more than half of all pairs are zero-zero, so the median
    pairwise squared distance is 0 and the RBF width squared is 1e-12.
    The zero-zero block of Kx is exactly ones; A has zero row/column sums,
    hence sum_{ZZ} A = sum_{NZ,NZ} A.  The nonzero block and the two
    zero-nonzero cross blocks are evaluated explicitly, so this is the
    same value as materializing the full n x n kernel (up to float noise).
    """
    nz = np.flatnonzero(x)
    if nz.size == 0:
        return 0.0
    xn = x[nz]
    sub = A[np.ix_(nz, nz)]
    # Zero-zero block (A has zero row/column sums).
    zz = float(sub.sum())
    # Nonzero-nonzero block with actual pairwise RBF weights.
    d2 = (xn[:, None] - xn[None, :]) ** 2
    nn = float(np.sum(np.exp(-d2 / (2.0 * w2)) * sub))
    # Zero-nonzero cross terms, both directions.
    col = sub.sum(axis=0)
    w = np.exp(-(xn ** 2) / (2.0 * w2))
    return float(zz + nn - 2.0 * np.dot(w, col))


class BahsicSelector(BaseSelector):
    name = "bahsic"
    display_name = "BAHSIC"
    mode = "ranking"
    requires_y = True
    # Builds a sample x sample RBF Gram: reads the unified row cap highdim.max_rows_nn.
    uses_nn_rows = True

    def __init__(self, params=None):
        super().__init__(params)
        self._sample_seed = int(self.params.get("sample_seed", 42))

    def _max_rows(self, *keys):
        """First explicit method parameter among keys, else the unified n x n row cap."""
        for key in keys:
            v = self.params.get(key)
            if v is not None:
                return int(v)
        return int((self._highdim or {}).get("max_rows_nn", 5000))

    def _feature_scores(self, X, y) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        p = X.shape[1]
        n = X.shape[0]
        mrow = self._max_rows("max_samples_ranking", "max_samples_criterion")
        if n > mrow:
            rng = np.random.default_rng(self._sample_seed)
            ridx = np.sort(rng.choice(n, mrow, replace=False))
            X, y = X[ridx], np.asarray(y)[ridx]
            n = X.shape[0]
        Ky = _rbf_gram(y.reshape(-1, 1))
        A = _center_gram(Ky)               # O(n^2), not H @ Ky @ H
        scale = 1.0 / ((n - 1.0) ** 2)
        scores = np.zeros(p)
        df = np.count_nonzero(X, axis=0)
        sparse_cut = int(n * 0.25)         # here median pairwise distance is exactly 0
        for j in range(p):
            x = X[:, j]
            if df[j] < sparse_cut:
                scores[j] = _sparse_hsic(A, x) * scale
            else:
                Kx = _rbf_gram(x[:, None])
                scores[j] = _hsic_from_A(Kx, A, scale)
        return scores

    def _compute_scores(self) -> np.ndarray:
        # Supervised: use the y-aligned training matrix (X_org is the full matrix)
        X = self._X
        return self._feature_scores(X, self._y)

    def _compute_ranking(self) -> np.ndarray:
        scores = np.asarray(self._compute_scores(), dtype=float)
        self._scores = scores
        return np.argsort(scores)[::-1]

    def _metric_dense(self, X_metric):
        """Cache the metric-side dense matrix once for all q subsets.

        Only used when the dense matrix is modest (20NG is 2000x7759, 124 MB).
        Large datasets keep the sparse path and densify one subset at a time.
        """
        import scipy.sparse as sp
        n, p = X_metric.shape
        limit_mb = float(self.params.get("criterion_dense_max_mb", 400.0))
        if n * p * 8 / 1e6 > limit_mb:
            return None
        obj = getattr(self, "_metric_dense_obj", None)
        if obj is X_metric and getattr(self, "_metric_dense_arr", None) is not None:
            return self._metric_dense_arr
        arr = X_metric.toarray() if sp.issparse(X_metric) else np.asarray(X_metric)
        arr = np.asarray(arr, dtype=float)
        self._metric_dense_obj = X_metric
        self._metric_dense_arr = arr
        return arr

    def _criterion_rows(self, nrow: int):
        """One shared row sample for every subset in a q column."""
        mrow = self._max_rows("max_samples_criterion")
        if nrow <= mrow:
            return None, np.arange(nrow)
        key = (nrow, mrow, self._sample_seed)
        cache = getattr(self, "_row_cache", None)
        if cache is None:
            cache = {}
            self._row_cache = cache
        if key not in cache:
            rng = np.random.default_rng(self._sample_seed)
            cache[key] = np.sort(rng.choice(nrow, mrow, replace=False))
        return cache[key], cache[key]

    def _criterion_matrix(self, Xr, sel, A, scale):
        """Criterion from an already row-sampled dense matrix."""
        dtype = np.float32 if self.params.get("criterion_float32", False) else np.float64
        Xs = np.ascontiguousarray(Xr[:, sel], dtype=dtype)
        if Xs.shape[1] < 2:
            return 0.0
        Kx = _rbf_gram(Xs)
        return _hsic_from_centered(Kx, A, scale)

    def criterion(self, stats, X_metric, y_metric, X_org, selected) -> float:
        sel = np.asarray(selected, dtype=int).ravel()
        if sel.size < 2 or X_metric.shape[0] < 3:
            return 0.0
        key = tuple(np.sort(sel).tolist())
        cache = getattr(self, "_crit_cache", None)
        if cache is None:
            cache = {}
            self._crit_cache = cache
        if key in cache:
            return float(cache[key])

        Xd = self._metric_dense(X_metric)
        if Xd is not None:
            Xs_all = Xd
        else:
            Xs_all = highdim.dense_cols(X_metric, sel)
        nrow = Xs_all.shape[0]
        ridx, _ = self._criterion_rows(nrow)
        if ridx is not None:
            Xs_all = Xs_all[ridx]
        yr = np.asarray(y_metric)[ridx] if ridx is not None else np.asarray(y_metric)
        A = _centered_y_cached(yr, Xs_all.shape[0],
                               self._max_rows("max_samples_criterion"),
                               self._sample_seed, self)
        if Xd is not None:
            val = self._criterion_matrix(Xs_all, sel, A, 1.0 / ((Xs_all.shape[0] - 1.0) ** 2))
        else:
            Kx = _rbf_gram(Xs_all)
            val = _hsic_from_centered(Kx, A, 1.0 / ((Kx.shape[0] - 1.0) ** 2))
        cache[key] = float(val)
        return float(val)

    def criterion_column(self, stats, X_metric, y_metric, X_org, subsets) -> np.ndarray:
        """Compute a whole q column with one dense conversion and one row sample."""
        subsets = np.asarray(subsets, dtype=int)
        n_q = subsets.shape[0]
        out = np.empty(n_q, dtype=float)
        Xd = self._metric_dense(X_metric)
        if Xd is None:
            return np.asarray([self.criterion(stats, X_metric, y_metric, X_org, subsets[i])
                               for i in range(n_q)], dtype=float)
        nrow = Xd.shape[0]
        ridx, _ = self._criterion_rows(nrow)
        Xr = Xd[ridx] if ridx is not None else Xd
        yr = np.asarray(y_metric)[ridx] if ridx is not None else np.asarray(y_metric)
        mrow = self._max_rows("max_samples_criterion")
        A = _centered_y_cached(yr, Xr.shape[0], mrow, self._sample_seed, self)
        scale = 1.0 / ((Xr.shape[0] - 1.0) ** 2)
        cache = getattr(self, "_crit_cache", None)
        if cache is None:
            cache = {}
            self._crit_cache = cache
        for i in range(n_q):
            sel = np.asarray(subsets[i], dtype=int).ravel()
            key = tuple(np.sort(sel).tolist())
            if key in cache:
                out[i] = cache[key]
            else:
                out[i] = self._criterion_matrix(Xr, sel, A, scale)
                cache[key] = float(out[i])
        return out
