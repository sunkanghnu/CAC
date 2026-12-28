"""Information Gain (mutual information) feature selection (ranking, supervised): larger is better."""
from __future__ import annotations

import numpy as np
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression

from .base import RankingScoreSumSelector


class InformationGainSelector(RankingScoreSumSelector):
    name = "information_gain"
    display_name = "Info Gain"
    score_key = "information_gain"
    descending = True
    requires_y = True
    accepts_sparse = True
    uses_org = False
    reuse_ranking_across_k = True

    def __init__(self, params=None):
        super().__init__(params)
        # Binary IG needs the sparse matrix; continuous sklearn MI keeps the
        # legacy dense path.
        self.accepts_sparse = bool(self.params.get("binary", False))

    def _compute_scores(self) -> np.ndarray:
        if (self._task == "classification"
                and bool(self.params.get("binary", False))):
            from ..fast_ig import binary_ig_scores
            return binary_ig_scores(self._X, self._y)
        return self._mi(self._X, self._y, self._task)

    @staticmethod
    def _mi(X, y, task=None) -> np.ndarray:
        from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
        if task is None:
            task = "regression" if (y.dtype.kind in "fi" and len(np.unique(y)) > 8) else "classification"
        if task == "regression":
            return np.asarray(mutual_info_regression(X, y, random_state=42))
        return np.asarray(mutual_info_classif(X, y, random_state=42))
