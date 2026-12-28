"""dCor (Distance Correlation, Szekely et al. 2007) feature selection.

Default path (all datasets unless configured otherwise) is the legacy dense
ordinal-label implementation, byte-for-byte compatible with previous results.
For ``newsgroups20_tfidf`` the config enables:
  - ``label_metric: categorical``: class labels use 0/1 distance (equivalent to
    one-hot Euclidean distance up to a constant scale);
  - ``sparse: true``: TF-IDF CSC columns are scored with an O(s^2) support-set
    formula instead of constructing n x n distance matrices per feature.

The score returned by both paths is squared distance correlation:
``dcov2 / sqrt(dvarx * dvary)``.
"""
from __future__ import annotations

import numpy as np

from .base import BaseSelector
from .. import highdim
from ..logging_utils import get_logger

log = get_logger()


def distance_correlation_vec(x: np.ndarray, y: np.ndarray) -> float:
    """Legacy dense squared distance correlation with ordinal labels.

    dCov²(X,Y) = (1/n²)Σ A_ij·B_ij, A/B double-centered distance matrices.
    The returned value is dCor² = dCov² / sqrt(dVar(X)·dVar(Y)); it is not
    the square root dCor.  This behavior is kept for backward compatibility.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    a = np.abs(x[:, None] - x[None, :])
    b = np.abs(y[:, None] - y[None, :])
    A = a - a.mean(0, keepdims=True) - a.mean(1, keepdims=True) + a.mean()
    B = b - b.mean(0, keepdims=True) - b.mean(1, keepdims=True) + b.mean()
    dcov2 = float(np.mean(A * B))
    dvarx = float(np.mean(A * A))
    dvary = float(np.mean(B * B))
    denom = np.sqrt(dvarx * dvary)
    return dcov2 / denom if denom > 1e-12 else 0.0


def _label_distance(y: np.ndarray, label_metric: str) -> np.ndarray:
    """Distance matrix for the response.

    ``ordinal`` reproduces the legacy implementation; ``categorical`` uses
    0/1 distance for nominal class labels.
    """
    yy = np.asarray(y).ravel()
    if label_metric == "ordinal":
        if not np.issubdtype(yy.dtype, np.number):
            raise TypeError("ordinal label_metric requires numeric labels")
        return np.abs(yy[:, None] - yy[None, :]).astype(np.float64, copy=False)
    if label_metric in ("categorical", "onehot", "discrete"):
        return (yy[:, None] != yy[None, :]).astype(np.float64)
    raise ValueError("unknown label_metric: %r" % (label_metric,))


def _y_terms(y: np.ndarray, label_metric: str):
    """Precompute the double-centered y distance matrix and its variance."""
    b = _label_distance(y, label_metric)
    B = b - b.mean(0, keepdims=True) - b.mean(1, keepdims=True) + b.mean()
    dvary = float(np.mean(B * B))
    return B, dvary


def _dcor_sqr_dense_col(x: np.ndarray, B: np.ndarray, dvary: float) -> float:
    """Dense squared dCor for one column using precomputed y-side terms."""
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    if n < 3 or dvary <= 0.0:
        return 0.0
    a = np.abs(x[:, None] - x[None, :])
    num = float(np.mean(a * B))
    r = a.mean(1)
    g = float(a.mean())
    dvarx = float(np.mean(a * a) - 2.0 * np.mean(r * r) + g * g)
    if dvarx <= 0.0:
        return 0.0
    den = np.sqrt(dvarx * dvary)
    return max(num, 0.0) / den if den > 1e-12 else 0.0


def _dcor_sqr_sparse_col(xs: np.ndarray, idx: np.ndarray, n: int,
                         B: np.ndarray, dvary: float) -> float:
    """Squared dCor for one sparse column using its nonzero support S.

    For i,j in S the distance is |x_i-x_j|; for one side in S and the other
    outside it is x_i or x_j; for both outside it is zero.  Since B has zero
    row and column sums, the full inner product reduces to
    sum_{i,j in S} (|x_i-x_j| - x_i - x_j) * B_ij.
    """
    s = int(idx.size)
    if s == 0 or n < 3 or dvary <= 0.0:
        return 0.0

    sub = B[np.ix_(idx, idx)]
    d = np.abs(xs[:, None] - xs[None, :])
    num = float(np.sum((d - xs[:, None] - xs[None, :]) * sub)) / (n * n)
    if num <= 0.0:
        return 0.0

    t1 = float(xs.sum())
    t2 = float(np.dot(xs, xs))
    mean_a2 = 2.0 / n * t2 - 2.0 / (n * n) * t1 * t1

    r_s = (d.sum(1) + (n - s) * xs) / n
    r_o = t1 / n
    mean_r2 = (float(np.dot(r_s, r_s)) + (n - s) * r_o * r_o) / n
    g = (float(r_s.sum()) + (n - s) * r_o) / n
    dvarx = mean_a2 - 2.0 * mean_r2 + g * g
    if dvarx <= 0.0:
        return 0.0

    den = np.sqrt(dvarx * dvary)
    return num / den if den > 1e-12 else 0.0


def _dense_scores_with_terms(X: np.ndarray, B: np.ndarray, dvary: float) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    p = X.shape[1]
    scores = np.empty(p, dtype=np.float64)
    for j in range(p):
        scores[j] = _dcor_sqr_dense_col(X[:, j], B, dvary)
    return scores


def _sparse_scores(X, B: np.ndarray, dvary: float,
                   dense_fraction: float) -> np.ndarray:
    """Score every CSC column with the support-set formula (20NG path)."""
    import scipy.sparse as sp

    if not sp.issparse(X):
        raise TypeError("_sparse_scores requires a scipy sparse matrix")
    Xc = X.tocsc()
    n, p = Xc.shape
    scores = np.zeros(p, dtype=np.float64)
    threshold = max(1, int(float(dense_fraction) * n))

    indptr, indices, data = Xc.indptr, Xc.indices, Xc.data
    for j in range(p):
        start, end = int(indptr[j]), int(indptr[j + 1])
        if start == end:
            continue
        idx = indices[start:end]
        xs = data[start:end].astype(np.float64, copy=False)
        s = int(idx.size)
        if s >= threshold:
            x = np.zeros(n, dtype=np.float64)
            x[idx] = xs
            scores[j] = _dcor_sqr_dense_col(x, B, dvary)
        else:
            scores[j] = _dcor_sqr_sparse_col(xs, idx, n, B, dvary)
    return scores


class DcorSelector(BaseSelector):
    name = "dcor"
    display_name = "dCor"
    mode = "ranking"
    requires_y = True
    accepts_sparse = True
    uses_org = False
    # Builds a sample x sample distance matrix per feature: reads the unified row cap
    # highdim.max_rows_nn.
    uses_nn_rows = True

    def _max_rows(self, *keys):
        """First explicit method parameter among keys, else the unified n x n row cap."""
        for key in keys:
            v = self.params.get(key)
            if v is not None:
                return int(v)
        return int((self._highdim or {}).get("max_rows_nn", 5000))

    def __init__(self, params=None):
        super().__init__(params)
        self._sample_seed = int(self.params.get("sample_seed", 42))
        self._label_metric = str(self.params.get("label_metric", "ordinal")).lower()
        if self._label_metric not in ("ordinal", "categorical", "onehot", "discrete"):
            raise ValueError("unknown label_metric: %r" % (self._label_metric,))
        self._use_sparse = bool(self.params.get("sparse", False))
        self._dense_fraction = float(self.params.get("sparse_dense_fraction", 1.0 / 3.0))

    def _sample(self, X, y, max_rows: int):
        n = X.shape[0]
        mrow = int(max_rows)
        if n > mrow:
            rng = np.random.default_rng(self._sample_seed)
            ridx = np.sort(rng.choice(n, mrow, replace=False))
            return X[ridx], np.asarray(y).ravel()[ridx], n
        return X, np.asarray(y).ravel(), n

    def _score_matrix(self, X, y, max_rows: int) -> np.ndarray:
        """Score all columns; sparse path only when explicitly enabled."""
        import scipy.sparse as sp

        Xs, ys, _ = self._sample(X, y, max_rows)
        if self._use_sparse:
            if sp.issparse(Xs):
                Xc = Xs.tocsc()
                B, dvary = _y_terms(ys, self._label_metric)
                return _sparse_scores(Xc, B, dvary, self._dense_fraction)
            Xd = np.asarray(Xs, dtype=np.float64)
            B, dvary = _y_terms(ys, self._label_metric)
            return _dense_scores_with_terms(Xd, B, dvary)

        # Legacy path: unchanged dense ordinal implementation.
        if sp.issparse(Xs):
            Xd = np.asarray(Xs.toarray(), dtype=np.float64)
        else:
            Xd = np.asarray(Xs, dtype=np.float64)
        scores = np.zeros(Xd.shape[1], dtype=np.float64)
        for j in range(Xd.shape[1]):
            scores[j] = distance_correlation_vec(Xd[:, j], ys)
        return scores

    def _feature_scores(self, X, y) -> np.ndarray:
        mrow = self._max_rows("max_samples_ranking", "max_samples_criterion")
        return self._score_matrix(X, y, mrow)

    def _compute_scores(self) -> np.ndarray:
        # Supervised: use the y-aligned training matrix (X_org is the full matrix)
        return self._feature_scores(self._X, self._y)

    def _compute_ranking(self) -> np.ndarray:
        scores = np.asarray(self._compute_scores(), dtype=float)
        self._scores = scores
        return np.argsort(scores)[::-1]

    def _phi_full(self, stats, X_metric, y_metric) -> np.ndarray:
        """Full-feature dCor scores phi_j (independent of subset S)."""
        cache = getattr(stats, "_phi_cache", None)
        if cache is None:
            cache = {}
            setattr(stats, "_phi_cache", cache)
        key = "dcor"
        if cache.get(key + "_failed"):
            raise RuntimeError("cached failure")
        if key in cache:
            return cache[key]

        n, p = X_metric.shape
        mrow = self._max_rows("max_samples_criterion")
        if n > mrow:
            rng = np.random.default_rng(self._sample_seed)
            ridx = np.sort(rng.choice(n, mrow, replace=False))
        else:
            ridx = None
        ys = y_metric[ridx] if ridx is not None else y_metric

        # 20NG path: sparse/categorical scoring, no per-feature n x n matrices.
        # The helper resamples with the same seed and row count as above.
        if self._use_sparse:
            phi = self._score_matrix(X_metric, y_metric, mrow)
            cache[key] = phi
            return phi

        # Legacy path: chunk-densify sparse input, then dense ordinal dCor.
        phi = np.zeros(p, dtype=float)
        chunk = 256
        for s in range(0, p, chunk):
            idx = np.arange(s, min(s + chunk, p))
            Xb = highdim.dense_cols(X_metric, idx)   # densify in chunks to avoid expanding all p=1e5 columns
            if ridx is not None:
                Xb = Xb[ridx]
            for t in range(Xb.shape[1]):
                phi[s + t] = distance_correlation_vec(Xb[:, t], ys)
        cache[key] = phi
        return phi

    def criterion(self, stats, X_metric, y_metric, X_org, selected) -> float:
        # Prefer: score all features once, then sum over the subset (exact)
        try:
            phi = self._phi_full(stats, X_metric, y_metric)
            return float(np.asarray(phi)[np.asarray(selected, dtype=int)].sum())
        except Exception as exc:  # noqa: BLE001
            cache = getattr(stats, "_phi_cache", None)
            if cache is not None:
                cache["dcor_failed"] = True
            log.warning("dCor full-feature scoring unavailable, falling back to per-subset: %s", exc)

        # Fallback: recompute per subset (legacy path)
        # dCor is O(|S|*n^2): subsample rows on the CAC side to bound cost
        sel = np.asarray(selected)
        Xs = highdim.dense_cols(X_metric, sel)   # densify sparse input
        if Xs.shape[1] < 1 or Xs.shape[0] < 3:
            return 0.0
        nrow = Xs.shape[0]
        mrow = self._max_rows("max_samples_criterion")
        if nrow > mrow:
            rng = np.random.default_rng(self._sample_seed)
            ridx = np.sort(rng.choice(nrow, mrow, replace=False))
            Xs, ys = Xs[ridx], y_metric[ridx]
        else:
            ys = y_metric
        if self._use_sparse:
            B, dvary = _y_terms(np.asarray(ys).ravel(), self._label_metric)
            return float(_dense_scores_with_terms(Xs, B, dvary).sum())
        total = 0.0
        for j in range(Xs.shape[1]):
            total += distance_correlation_vec(Xs[:, j], ys)
        return float(total)
