"""CMIM (Conditional Mutual Information Maximization, Fleuret 2004)."""
from __future__ import annotations

import numpy as np

from .base import BaseSelector
from ._itb_utils import discretize, discretize_X, discretize_y, DEFAULT_BINS
from ._itb_greedy import (cmim_greedy_tab, cmim_greedy_lazy, univariate_terms)
from ._itb_tables import full_tables
from .. import highdim
from ..logging_utils import get_logger

log = get_logger()


class CmimSelector(BaseSelector):
    name = "cmim"
    display_name = "CMIM"
    mode = "ranking"
    requires_y = True

    def __init__(self, params=None):
        super().__init__(params)
        self._n_bins = int(self.params.get("n_bins", DEFAULT_BINS))
        # Greedy selection is O(K*p); fit runs on a seeded feature subsample at high p
        self._sample_seed = int(self.params.get("sample_seed", 42))
        # CAC: fixed greedy steps keep the criterion comparable across subsets
        self._crit_steps = int(self.params.get("criterion_steps", 16))

    def _crit_bins(self, n: int) -> int:
        """Adaptive bin count for the criterion side (nb ~ (0.2*n)^(1/3))."""
        v = self.params.get("crit_n_bins", "auto")
        if isinstance(v, str) and v.lower() == "auto":
            return int(np.clip(round((0.20 * n) ** (1.0 / 3.0)), 2, 10))
        return max(int(v), 2)

    def _binary(self) -> bool:
        """Presence/absence binarisation, for sparse count features only."""
        return bool(self.params.get("binary_features", False))

    def _discretize_pair(self, X, y):
        """Return (Xd, yd, nb) honouring the presence/absence switch; binary -> nb = 2."""
        import scipy.sparse as sp

        if self._binary():
            from ..fast_ig import binary_matrix
            Xb = binary_matrix(X)
            Xd = Xb.toarray() if sp.issparse(Xb) else np.asarray(Xb)
            Xd = np.asarray(Xd, dtype=np.int16)
            yd = np.asarray(discretize_y(y, self._task == "regression", 2), dtype=np.int16)
            return Xd, yd, 2
        nb = self._crit_bins(np.shape(X)[0])
        Xd, yd = discretize(X, y, regression=(self._task == "regression"), n_bins=nb)
        return np.asarray(Xd, dtype=np.int16), \
            np.asarray(yd, dtype=np.int16), nb

    def _compute_ranking(self) -> np.ndarray:
        X = self._X
        p = X.shape[1]
        n_sel = max(min(int(self._max_k) if self._max_k else p - 1, p - 1), 1)
        # Selection side uses the criterion-side bin rule; n_metric is the row
        # count used by the criterion side, injected by the pipeline.
        # Presence/absence (binary) or quantile binning; binary is nb = 2.
        Xd, yd, nb = self._discretize_pair(X, self._y)
        order, _ = cmim_greedy_lazy(Xd, yd, min(n_sel, p), nb=nb)
        rest = [i for i in range(p) if i not in set(order.tolist())]
        return np.asarray(list(order) + rest, dtype=int)

    def _cached_tables(self, stats, X_metric, y_metric):
        """Full pairwise entropy table (built once per dataset); None if p too large."""
        if self._binary():
            self._tab, self._tab_key = None, None
            return None
        nb = self._crit_bins(X_metric.shape[0])
        key = (X_metric.shape, nb)
        if getattr(self, "_tab_key", None) == key:
            return getattr(self, "_tab", None)
        tabs = full_tables(X_metric, y_metric, self._task == "regression", nb,
                           cache=getattr(stats, "_cache", None),
                           ns=getattr(stats, "_ns", ""), tag=self.name)
        self._tab, self._tab_key = tabs, key
        return tabs

    def _metric_discretized(self, X_metric, y_metric):
        """Cache test-side discretization + univariate terms once per dataset.

        Each column is discretized independently by ``discretize_X``, so slicing
        this matrix is value-equivalent to discretizing a subset from scratch.
        """
        import scipy.sparse as sp

        key = (X_metric.shape, 2 if self._binary() else self._crit_bins(X_metric.shape[0]),
               id(X_metric))
        if getattr(self, "_metric_key", None) == key:
            return getattr(self, "_metric_val", None)
        X = (X_metric.toarray() if sp.issparse(X_metric)
             else np.asarray(X_metric, dtype=float))
        if X.shape[0] * X.shape[1] > 40_000_000:
            self._metric_key, self._metric_val = key, None
            return None
        Xd, yd, nb = self._discretize_pair(X, y_metric)
        uni = univariate_terms(Xd, yd, nb)
        self._metric_key, self._metric_val = key, (Xd, yd, uni, nb)
        return self._metric_val

    def _criterion_from_discretized(self, Xd, yd, uni, nb, selected) -> float:
        sel = np.asarray(selected, dtype=int).ravel()
        if sel.size < 2:
            return 0.0
        Xs = Xd[:, sel]
        n_sel = max(min(int(self._crit_steps), Xs.shape[1] - 1), 1)
        _, J = cmim_greedy_lazy(Xs, yd, n_sel, nb=nb,
                                uni=(uni[0], uni[1][sel], uni[2][sel]))
        return float(np.sum(J)) if J.size else 0.0

    def criterion_column(self, stats, X_metric, y_metric, X_org, subsets) -> np.ndarray:
        """Batch criterion: discretize the full test set once, then q lazy subsets."""
        subsets = np.asarray(subsets)
        if subsets.ndim == 1:
            subsets = subsets[None, :]
        q = subsets.shape[0]
        if q == 0:
            return np.zeros(0, dtype=float)
        cached = self._metric_discretized(X_metric, y_metric)
        if cached is None:
            return np.asarray([self.criterion(stats, X_metric, y_metric, X_org, subsets[i])
                               for i in range(q)], dtype=float)
        Xd, yd, uni, nb = cached
        jobs = int((self._highdim or {}).get("cmim_criterion_jobs", 1) or 1)
        jobs = max(1, min(jobs, 4))

        def _one(i):
            return self._criterion_from_discretized(Xd, yd, uni, nb, subsets[i])

        if jobs > 1 and q > 1:
            from joblib import Parallel, delayed
            vals = Parallel(n_jobs=jobs, prefer="threads")(
                delayed(_one)(i) for i in range(q))
        else:
            vals = [_one(i) for i in range(q)]
        return np.asarray(vals, dtype=float)

    def criterion(self, stats, X_metric, y_metric, X_org, selected) -> float:
        """CAC: rerun greedy on the subset and sum selected-feature scores."""
        sel = np.asarray(selected)
        if sel.size < 2:
            return 0.0
        tabs = self._cached_tables(stats, X_metric, y_metric)
        nb = 2 if self._binary() else self._crit_bins(X_metric.shape[0])
        if tabs is not None:
            Xd = tabs["Xd"][:, sel]
            yd = tabs["yd"]
            pair = tabs["pairH"][np.ix_(sel, sel)]
            trip = tabs["tripleH"][np.ix_(sel, sel)]
            uni = (tabs["h_y"], tabs["hx"][sel], tabs["hxy"][sel])
            nb = tabs["nb"]
        else:
            Xs = highdim.dense_cols(X_metric, sel)
            Xd, yd, nb = self._discretize_pair(Xs, y_metric)
            pair = trip = uni = None
        n_sel = max(min(int(self._crit_steps), Xd.shape[1] - 1), 1)
        if pair is not None:
            _, J = cmim_greedy_tab(Xd, yd, n_sel, pair, trip, nb, uni)
        else:
            _, J = cmim_greedy_lazy(Xd, yd, n_sel, nb=nb)
        return float(np.sum(J)) if J.size else 0.0
