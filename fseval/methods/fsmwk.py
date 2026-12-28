"""FS-MWK++ (Zhang & de Amorim, Information Sciences 2026): k-means feature weights aggregated over Minkowski exponents."""
from __future__ import annotations

import numpy as np

from .base import BaseSelector
from ..logging_utils import get_logger

log = get_logger()


def _contrib_sparse(Xc, mu_c, n_c):
    """Exact sum_i |x_i - mu| for a CSR cluster block, O(nnz_c + d).

    Non-zero entries: |x - mu_j|. Zero entries: |0 - mu_j| for each row.
    The latter is (n_c - nnz_j) * |mu_j|; no dense (n_c, d) materialization.
    """
    d = mu_c.size
    cols = Xc.indices
    nnz_per_col = np.bincount(cols, minlength=d)
    diff = np.abs(Xc.data - mu_c[cols])
    contrib_nz = np.bincount(cols, weights=diff, minlength=d)
    return contrib_nz + (n_c - nnz_per_col) * np.abs(mu_c)


def _minkowski_weights(X, k: int, p_vals, n_runs: int = 3, seed: int = 42,
                       n_runs_total: int | None = None) -> np.ndarray:
    """k-means feature weights; sparse input stays sparse.

    ``pv`` never entered the distance computation in the legacy code, so the
    p-loop and the seed loop are equivalent to ``n_runs*len(p_vals)`` runs with
    consecutive RNG seeds. ``n_runs_total`` overrides that product for the
    criterion path, where the legacy code used n_runs_criterion*len(p_vals).
    """
    import scipy.sparse as sp
    from sklearn.cluster import KMeans

    Xs = sp.issparse(X)
    n, d = X.shape
    if not Xs:
        X = np.asarray(X, dtype=float)
    total = int(n_runs_total) if n_runs_total is not None else int(n_runs) * len(p_vals)
    total = max(1, total)
    rng = np.random.default_rng(seed)
    W = np.zeros(d, dtype=float)
    for _ in range(total):
        km = KMeans(n_clusters=k, random_state=int(rng.integers(0, 2**31)),
                    max_iter=100, n_init=1).fit(X)
        labels = km.labels_
        centers = np.asarray(km.cluster_centers_, dtype=float)
        for c in range(k):
            mask = labels == c
            n_c = int(mask.sum())
            if n_c == 0:
                continue
            ctr = centers[c]
            if Xs:
                contrib = _contrib_sparse(X[mask], ctr, n_c)
            else:
                contrib = np.abs(X[mask] - ctr).sum(axis=0)
            W += contrib / (n_c * k)
    return W / total


class FsmwkSelector(BaseSelector):
    name = "fsmwk"
    display_name = "FS-MWK++"
    mode = "ranking"
    requires_y = False

    # Criterion-side parallelism is a pure throughput knob; enable it only when
    # the subsets are large enough to amortise thread startup.
    auto_min_features = 1000
    auto_criterion_min_dim = 400

    def __init__(self, params=None):
        super().__init__(params)
        self._p_vals = list(self.params.get("p_values", [1.0, 2.0, 3.0, 4.0, 5.0]))
        self._n_runs = int(self.params.get("n_runs", 3))
        self._seed = int(self.params.get("seed", 42))
        self._sample_seed = int(self.params.get("sample_seed", 42))

    def _compute_scores(self) -> np.ndarray:
        X = self._X
        k = max(int(self._num_clusters), 2)
        return _minkowski_weights(X, k, self._p_vals, self._n_runs, self._seed)

    def _compute_ranking(self) -> np.ndarray:
        scores = np.asarray(self._compute_scores(), dtype=float)
        self._scores = scores
        return np.argsort(scores)[::-1]

    def _criterion_rows(self, X_metric):
        cfg = self.params.get("max_samples_criterion")
        if cfg is None:
            max_n = (3000 if X_metric.shape[1] >= self.auto_min_features
                     else X_metric.shape[0])
        else:
            max_n = int(cfg)
        if X_metric.shape[0] <= max_n:
            return X_metric
        key = (X_metric.shape, max_n)
        if getattr(self, "_crit_row_key", None) == key:
            return self._crit_rows
        rng = np.random.default_rng(self._sample_seed)
        ridx = np.sort(rng.choice(X_metric.shape[0], max_n, replace=False))
        self._crit_rows = X_metric[ridx]
        self._crit_row_key = key
        return self._crit_rows

    def criterion(self, stats, X_metric, y_metric, X_org, selected) -> float:
        sel = np.asarray(selected, dtype=int).ravel()
        if sel.size < 2:
            return 0.0
        key = tuple(np.sort(sel).tolist())
        if not hasattr(self, "_crit_cache"):
            self._crit_cache = {}
        if key in self._crit_cache:
            return self._crit_cache[key]
        X = self._criterion_rows(X_metric)
        Xs = X[:, sel]
        k = max(int(self._num_clusters), 2)
        n_runs = int(self.params.get("n_runs_criterion", 1))
        w = _minkowski_weights(Xs, k, self._p_vals, n_runs, self._seed,
                              n_runs_total=n_runs * len(self._p_vals))
        res = float(np.sum(w))
        self._crit_cache[key] = res
        return res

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
            jobs = (2 if q >= 4 and dmax >= self.auto_criterion_min_dim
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
