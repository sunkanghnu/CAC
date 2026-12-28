"""Inf-FS (Roffo et al., ICCV 2015): power-series centrality on a feature-affinity graph."""
from __future__ import annotations

import numpy as np

from .base import BaseSelector
from . import inffs_fast
from .. import highdim
from ..logging_utils import get_logger

log = get_logger()


def _affinity(X: np.ndarray) -> np.ndarray:
    """Legacy-compatible dense absolute-correlation affinity."""
    return inffs_fast.affinity(X, dtype=np.float64)


def _infinite_centrality(A: np.ndarray, alpha: float = 0.9) -> np.ndarray:
    """Legacy-compatible exact centrality (does not mutate A)."""
    return inffs_fast.centrality(A, alpha, dtype=np.float64)


class InfFsSelector(BaseSelector):
    name = "inf_fs"
    display_name = "Inf-FS"
    mode = "ranking"
    requires_y = False

    def __init__(self, params=None):
        super().__init__(params)
        self._alpha = float(self.params.get("alpha", 0.9))
        self._sample_seed = int(self.params.get("sample_seed", 42))
        self._dtype = np.float32 if str(self.params.get("affinity_dtype", "float64")) == "float32" else np.float64
        self._criterion_mode = str(self.params.get("criterion_mode", "auto"))
        self._global_min_ratio = float(self.params.get("global_min_ratio", 0.15))
        self._full_affinity_mode = str(self.params.get("full_affinity", "auto"))
        self._full_affinity_max = int(self.params.get("full_affinity_max_features", 6000))
        self._subsample = bool(self.params.get("subsample", False))
        self._subsample_max = int(self.params.get("max_features", 4000))
        self._metric_aff = None
        self._metric_src = None
        self._global_scores = None
        self._global_src = None
        self._crit_cache = {}
        self._crit_src = None

    # ------------------------------------------------------------------
    def _compute_scores(self) -> np.ndarray:
        X = self._X
        p = int(X.shape[1])
        if self._subsample and p > self._subsample_max:
            keep = inffs_fast.variance_prescreen(X, self._subsample_max)
            return inffs_fast.scores_for_matrix(
                X, self._alpha, dtype=self._dtype, feature_idx=keep, p_full=p)
        return inffs_fast.scores_for_matrix(X, self._alpha, dtype=self._dtype)

    def _compute_ranking(self) -> np.ndarray:
        scores = np.asarray(self._compute_scores(), dtype=float)
        self._scores = scores
        # NaN marks columns not assessed by the high-dimensional subsample; rank last.
        safe = np.where(np.isnan(scores), -np.inf, scores)
        return np.argsort(safe)[::-1]

    # ------------------------------------------------------------------
    def _full_affinity_for(self, src) -> np.ndarray | None:
        """Build/cache the full metric-side affinity when the memory budget allows."""
        p = int(src.shape[1])
        if self._full_affinity_mode == "never":
            return None
        if self._full_affinity_mode == "auto" and p > self._full_affinity_max:
            return None
        if self._metric_aff is None or self._metric_src is not src:
            self._metric_aff = inffs_fast.affinity(src, dtype=self._dtype)
            self._metric_src = src
        return self._metric_aff

    def _global_scores_for(self, src) -> np.ndarray:
        if self._global_scores is None or self._global_src is not src:
            self._global_scores = inffs_fast.scores_for_matrix(
                src, self._alpha, dtype=self._dtype)
            self._global_src = src
        return self._global_scores

    def _use_global(self, n_selected: int, p: int) -> bool:
        if self._criterion_mode == "global":
            return True
        if self._criterion_mode == "auto":
            # Full-p solve is O(p^3); per-subset solves are O(k^3).  Use the
            # global-score semantics only when a subset is large relative to p.
            return p > 1 and n_selected >= max(2, int(round(self._global_min_ratio * p)))
        return False

    def criterion(self, stats, X_metric, y_metric, X_org, selected) -> float:
        sel = np.sort(np.asarray(selected, dtype=int).ravel())
        if sel.size < 2:
            return 0.0
        src = X_metric
        p = int(src.shape[1])
        use_global = self._use_global(sel.size, p)
        if self._crit_src is not src:
            self._crit_cache = {}
            self._crit_src = src
        key = ("global" if use_global else "subset", tuple(sel.tolist()))
        if key in self._crit_cache:
            return self._crit_cache[key]

        if use_global:
            scores = self._global_scores_for(src)
            val = float(np.nansum(scores[sel]))
        else:
            A_full = self._full_affinity_for(src)
            if A_full is not None:
                # Correlation of a column subset is exactly the corresponding
                # principal submatrix of the full correlation matrix.
                r = inffs_fast.centrality(A_full[np.ix_(sel, sel)], self._alpha,
                                          dtype=self._dtype)
                val = float(np.sum(r))
            else:
                Xs = highdim.dense_cols(src, sel)   # same input view as selection
                val = inffs_fast.subset_score(Xs, self._alpha, dtype=self._dtype)
        self._crit_cache[key] = val
        return val

    def criterion_column(self, stats, X_metric, y_metric, X_org, subsets) -> np.ndarray:
        src = X_metric
        p = int(src.shape[1])
        sizes = [int(np.asarray(s).size) for s in subsets]
        if self._criterion_mode == "global" or (
                self._criterion_mode == "auto"
                and sizes and all(self._use_global(n, p) for n in sizes)):
            scores = self._global_scores_for(src)
            return np.asarray([float(np.nansum(scores[np.asarray(s, dtype=int)]))
                               for s in subsets], dtype=float)
        return np.asarray([self.criterion(stats, X_metric, y_metric, X_org, s)
                           for s in subsets], dtype=float)
