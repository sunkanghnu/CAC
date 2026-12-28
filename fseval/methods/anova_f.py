"""ANOVA F feature selection (ranking, supervised); larger F is better."""
from __future__ import annotations

import numpy as np
from sklearn.feature_selection import f_classif, f_regression

from .base import RankingScoreSumSelector


class AnovaFSelector(RankingScoreSumSelector):
    name = "anova_f"
    display_name = "ANOVA F"
    score_key = "anova_f"
    descending = True
    requires_y = True

    def _compute_scores(self) -> np.ndarray:
        if self._task == "regression":
            scores, _ = f_regression(self._X, self._y)
        else:
            scores, _ = f_classif(self._X, self._y)
        return np.asarray(scores)

    def _compute_ranking(self) -> np.ndarray:
        # f_classif/f_regression return NaN for constant columns; keep them out of the head
        from ._rank import rank_by_scores, zero_variance_mask
        scores = np.asarray(self._compute_scores(), dtype=float)
        self._scores = scores
        return rank_by_scores(scores, self.descending, invalid=zero_variance_mask(self._X))
