"""Similarity Entropy feature selection (ranking); higher entropy is better."""
from __future__ import annotations

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from .base import RankingScoreSumSelector
from .. import highdim
from ..entropy_dual import similarity_entropy_full
from ._legacy_metrics import similarity_entropy


class SimilarityEntropySelector(RankingScoreSumSelector):
    name = "sim_entropy"
    display_name = "Sim Entropy"
    score_key = "sim_entropy"
    descending = True

    def _compute_scores(self) -> np.ndarray:
        p = self._X.shape[1]
        # Small p: legacy implementation; large p: exact blocked computation.
        if p <= 400:
            sm = np.abs(cosine_similarity(self._X.T))
            sm[sm > 1] = 1
            return similarity_entropy(self._X, similarity_matrix=sm)
        return similarity_entropy_full(self._X)
