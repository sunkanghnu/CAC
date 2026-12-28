"""ERFS feature selection minimizing representation error (search, local/greedy forward); criterion: erfs_error."""
from __future__ import annotations

import numpy as np

from .base import BaseSelector
from ._legacy_metrics import erfs_error
from ._legacy_selectors import min_representation_err_fs
from .large_scale import erfs_greedy_fast


class ErfsSelector(BaseSelector):
    name = "erfs"
    display_name = "ERFS"
    mode = "search"
    descending = False       # criterion = ERFS regression error; lower is better (d_f=-1)
    requires_y = True

    def _use_intercept(self) -> bool:
        # 2026-12-01: default changed to True.  The un-centered residual was
        # shown to decouple from test accuracy on most datasets (criterion-side
        # variants reproduce the cached values bit-exactly); `intercept: false`
        # remains available for reproducing the pre-2026-12-01 numbers.
        return bool(self.params.get("intercept", True))

    def _use_onehot(self) -> bool:
        return bool(self.params.get("onehot_y", False)) and self._task == "classification"

    @staticmethod
    def _erfs_error_onehot(X, y):
        """Multiclass ERFS: centered one-hot least-squares residual."""
        Xd = np.asarray(X.toarray() if hasattr(X, "toarray") else X, dtype=float)
        Xd = Xd - Xd.mean(axis=0, keepdims=True)
        yv = np.asarray(y).astype(int).ravel()
        Y = np.zeros((yv.size, int(yv.max()) + 1), dtype=float)
        Y[np.arange(yv.size), yv] = 1.0
        Y = Y - Y.mean(axis=0, keepdims=True)
        w = np.linalg.pinv(Xd.T @ Xd) @ (Xd.T @ Y)
        return float(np.linalg.norm(Y - Xd @ w))

    @staticmethod
    def _center(X, y):
        """Center columns and target; equivalent to fitting an unpenalized intercept."""
        Xd = np.asarray(X.toarray() if hasattr(X, "toarray") else X, dtype=float)
        yd = np.asarray(y, dtype=float).ravel()
        return Xd - Xd.mean(axis=0, keepdims=True), yd - yd.mean()

    def _search(self, n_features: int) -> np.ndarray:
        X = self._X
        y = self._y
        if self._use_intercept():
            X, y = self._center(X, y)
        p = X.shape[1]
        k = int(min(n_features, max(1, (self._max_k or p - 1)), p - 1))
        limit = int(self._highdim.get("max_features_full_stats", 4000))
        mode = int(self.params.get("searchmode", 0))
        if p <= limit:
            # Small p: use the original implementation (matches historical results)
            sel, _ = min_representation_err_fs(
                X, y, k, correlation_matrix=X.T @ X, searchmode=mode)
            return np.asarray(sel)
        # Large p: all-feature OMP-style forward greedy (identical to the original greedy), no k cap.
        # The original does p least-squares solves per step (O(k*p*k^3) infeasible);
        # incremental orthogonalization reduces it to O(k*n*p + p*k^2).
        return erfs_greedy_fast(X, y, k)

    def criterion(self, stats, X_metric, y_metric, X_org, selected) -> float:
        sel = np.asarray(selected)
        if self._use_onehot():
            Xs = X_metric[:, sel]
            return self._erfs_error_onehot(Xs, y_metric)
        if self._use_intercept():
            from .. import highdim
            Xs = highdim.dense_cols(X_metric, sel)
            Xs, ys = self._center(Xs, y_metric)
            return float(erfs_error(Xs, ys, np.arange(Xs.shape[1])))
        return float(erfs_error(X_metric, y_metric, sel,
                                correlation_matrix=stats.matrices.get("autocorrelation")))
