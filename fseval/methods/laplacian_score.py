"""Laplacian Score feature selection (ranking): lower is better.

Selection and per-subset criterion use `laplacian_fast`, which is algorithmically
identical to the legacy loop (cosine kNN graph, uncentered Laplacian score) but
computes all columns with one sparse matrix-matrix product and never mutates
the input matrix.
"""
from __future__ import annotations

import numpy as np

from .base import RankingScoreSumSelector
from .. import highdim
from .laplacian_fast import scores_for_matrix, subset_score


class LaplacianScoreSelector(RankingScoreSumSelector):
    name = "laplacian_score"
    display_name = "Lap Score"
    score_key = "laplacian_score"
    descending = False
    # Builds a sample x sample kNN graph: reads the unified row cap highdim.max_rows_nn.
    uses_nn_rows = True

    def _row_sample(self, X):
        """Row indices of the unified n x n cap, or None when every row is kept."""
        hd = self._highdim or {}
        return highdim.subsample_rows(X.shape[0], int(hd.get("max_rows_nn", 5000)),
                                      int(hd.get("sample_seed", 42)))

    def _scores_for(self, X):
        n = X.shape[0]
        limit = int((self._highdim or {}).get("max_rows_nn", 5000))   # unified n x n row cap
        seed = int(self._highdim.get("sample_seed", 42))
        chunk = self._highdim.get("lap_chunk")
        centered = bool(self.params.get("centered", False))
        rows = (highdim.subsample_rows(n, limit, seed)
                if limit is not None and n > limit else None)
        return scores_for_matrix(X, row_idx=rows, centered=centered, chunk=chunk)

    def criterion(self, stats, X_metric, y_metric, X_org, selected) -> float:
        """Laplacian-score sum on the selected columns, using one graph per subset."""
        sel = np.asarray(selected, dtype=int).ravel()
        if sel.size < 2:
            return 0.0
        # Optional full-feature-graph lookup.  It is much cheaper for many
        # subsets, but it changes the criterion semantics (one graph for all
        # subsets instead of one graph per selected subset), so keep it opt-in.
        if bool(self._highdim.get("lap_criterion_full_graph", False)):
            key = (id(X_metric), X_metric.shape)
            cache = getattr(self, "_lap_metric_scores", None)
            if cache is None or getattr(self, "_lap_metric_key", None) != key:
                self._lap_metric_scores = self._scores_for(X_metric)
                self._lap_metric_key = key
            return float(np.nansum(self._lap_metric_scores[sel]))
        X = highdim.dense_cols(X_metric, sel)
        ridx = self._row_sample(X)          # unified n x n row cap
        if ridx is not None:
            X = X[ridx]
        return subset_score(X, centered=bool(self.params.get("centered", False)))

    def _compute_scores(self) -> np.ndarray:
        return np.asarray(self._scores_for(self._X), dtype=float)

    def _compute_ranking(self) -> np.ndarray:
        # Constant columns are excluded; NaN (unassessed ultra-high-dim features)
        # sinks to the tail via rank_by_scores.
        from ._rank import rank_by_scores, zero_variance_mask
        scores = np.asarray(self._compute_scores(), dtype=float)
        self._scores = scores
        return rank_by_scores(scores, self.descending, invalid=zero_variance_mask(self._X))
