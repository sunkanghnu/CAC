"""MICI feature selection (search, greedy iteration)."""
from __future__ import annotations

import numpy as np

from .base import BaseSelector
from .. import highdim
from .mici_fast import mici_criterion, mici_large


class MiciSelector(BaseSelector):
    name = "mici"
    display_name = "MICI"
    mode = "search"

    def _search(self, n_features: int) -> np.ndarray:
        # Full-feature incremental swap (objective: sum of lambda(i,j) within S, from variance and cos^2).
        # Bit-identical to mici_fs; uncentered variance from X_org, cosine from task matrix X.
        X_org = self._X_org if self._X_org is not None else self._X
        X = self._X
        p = X.shape[1]
        k = int(min(n_features, max(1, (self._max_k or p - 1)), p - 1))
        return mici_large(X_org, X, k)

    def criterion(self, stats, X_metric, y_metric, X_org, selected) -> float:
        sel = np.asarray(selected)
        # Use cosine similarity of the original matrix (as in mici_fs selection); pass None if missing,
        # and max_info_compress_index computes it on the |S| columns with the same definition.
        sm = stats.matrices.get("similarity_org")
        return float(mici_criterion(X_org, sel, similarity_matrix=sm))
