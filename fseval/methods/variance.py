"""Variance feature selection (ranking); higher variance is better."""
from __future__ import annotations

import numpy as np

from .base import RankingScoreSumSelector
from ._legacy_metrics import variance_score


class VarianceSelector(RankingScoreSumSelector):
    name = "variance"
    display_name = "Variance"
    score_key = "variance"
    descending = True
    input = "raw"            # variance is defined on the original feature scale

    def _compute_scores(self) -> np.ndarray:
        # Scores are computed on the full original matrix X_org, as in the legacy script.
        X = self._X_org if self._X_org is not None else self._X
        return variance_score(X)
