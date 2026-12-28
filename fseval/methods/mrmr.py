"""Supervised mRMR feature selection (ranking); scored by mrmr_value."""
from __future__ import annotations

import numpy as np
import pandas as pd
from mrmr import mrmr_classif, mrmr_regression

from .base import BaseSelector
from ._legacy_metrics import mrmr_value


class MrMrSelector(BaseSelector):
    name = "mrmr"
    display_name = "mRMR"
    mode = "ranking"
    requires_y = True

    def _compute_ranking(self) -> np.ndarray:
        p = self._X.shape[1]
        k = min(int(self._max_k) if self._max_k else (p - 1), p - 1)
        k = max(k, 1)
        # Large p: use the incremental mrmr_fast (O(n*p) per step, identical scores).
        if p > int(self._highdim.get("max_features_full_stats", 4000)):
            # Local import: keep large_scale out of module-level deps (criterion cache unchanged).
            from .large_scale import mrmr_fast
            return mrmr_fast(self._X, self._y, k, task=self._task)
        X_df = pd.DataFrame(self._X)
        y_df = pd.DataFrame(self._y)
        if self._task == "regression":
            sel, _, _ = mrmr_regression(X=X_df, y=y_df, K=k, return_scores=True)
        else:
            sel, _, _ = mrmr_classif(X=X_df, y=y_df, K=k, return_scores=True)
        sel = np.asarray(sel, dtype=int)
        # Complete the ranking: append remaining features by univariate F value.
        if len(sel) < p:
            from sklearn.feature_selection import f_classif
            F, _ = f_classif(X_df, np.ravel(np.asarray(self._y)))
            rest = [i for i in range(p) if i not in set(sel.tolist())]
            rest = sorted(rest, key=lambda i: F[i], reverse=True)
            sel = np.asarray(list(sel) + rest, dtype=int)
        return sel

    def criterion(self, stats, X_metric, y_metric, X_org, selected) -> float:
        from .. import highdim
        corr = stats.mrmr.get("corr_matrix")
        if corr is None:  # high-p path: compute the correlation on S
            sel = np.asarray(selected)
            Xs = highdim.dense_cols(X_metric, sel)   # densify sparse input
            corr = np.abs(np.corrcoef(Xs.T))
            corr = np.nan_to_num(corr, nan=0.0)      # constant features: undefined correlation -> 0
            corr = np.interp(corr, (0, 1), (0.3, 1))
            return float(mrmr_value(np.arange(len(sel)), stats.mrmr["F_values"][sel], corr))
        return float(mrmr_value(selected, stats.mrmr["F_values"], corr))
