"""Mutual Correlation feature selection (search); scored by mutual_corre."""
from __future__ import annotations

import numpy as np

from .base import BaseSelector
from ._legacy_metrics import mutual_corre
from .large_scale import cosine_table, mutual_corre_large, mutual_corre_search


class MutualCorrelationSelector(BaseSelector):
    name = "mutual_correlation"
    display_name = "Mutual Corre"
    mode = "search"

    def _search(self, n_features: int) -> np.ndarray:
        # One full |cos| table, then O(p) vectorized coordinate-ascent swaps.
        # The table is reused across all k levels of the same fitted selector.
        p = self._X.shape[1]
        k = int(min(n_features, max(1, (self._max_k or p - 1)), p - 1))
        if not bool(self.params.get("fast_table", False)):
            return mutual_corre_large(self._X, k,
                                      seed=int(self.params.get("sample_seed", 42)))
        table = getattr(self, "_cos_table", None)
        if table is None or table.shape[0] != p:
            table = cosine_table(self._X)
            self._cos_table = table
        return mutual_corre_search(table, k, seed=int(self.params.get("sample_seed", 42)))

    def criterion(self, stats, X_metric, y_metric, X_org, selected) -> float:
        sel = np.asarray(selected, dtype=int).ravel()
        if sel.size < 2:
            return 0.0
        if not hasattr(self, "_crit_cache"):
            self._crit_cache = {}
        key = tuple(np.sort(sel).tolist())
        if key in self._crit_cache:
            return self._crit_cache[key]
        sim = stats.matrices.get("similarity") if stats is not None else None
        res = float(mutual_corre(X_metric, sel, similarity_matrix=sim))
        self._crit_cache[key] = res
        return res

    def criterion_column(self, stats, X_metric, y_metric, X_org, subsets) -> np.ndarray:
        subsets = np.asarray(subsets)
        if subsets.ndim == 1:
            subsets = subsets[None, :]
        sim = stats.matrices.get("similarity") if stats is not None else None
        if sim is not None:
            out = []
            for s in subsets:
                sub = sim[np.ix_(s, s)]
                out.append(float((sub.sum() - np.trace(sub)) / 2.0))
            return np.asarray(out, dtype=float)
        return np.asarray([self.criterion(stats, X_metric, y_metric, X_org, s)
                           for s in subsets], dtype=float)
