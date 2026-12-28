"""Unified selector interface: fit, ranking, select, criterion."""
from __future__ import annotations

import numpy as np

from ..cache import param_hash


class BaseSelector:
    name = None              # config id
    display_name = None      # name in paper tables
    mode = "ranking"         # 'ranking' | 'search'
    input = "standardized"   # 'standardized' | 'raw' (selection-side matrix contract)
    descending = True        # criterion direction (True: maximize; False: minimize)
    requires_y = False       # whether fit needs labels
    task_types = {"classification", "regression", "clustering"}

    def __init__(self, params=None):
        self.params = dict(params or {})
        self._fitted = False
        self._scores = None
        self._ranking = None
        self._X = None
        self._y = None
        self._num_clusters = 2
        self._max_k = None
        self._highdim = None
        self._task = None
        self._X_org = None

    # ------------------------------------------------------------------
    def fit(self, X, y=None, num_clusters=2, max_k=None, highdim=None,
            task=None, X_org=None):
        self._X = X
        self._y = y
        self._num_clusters = int(num_clusters) if num_clusters else 2
        self._max_k = max_k
        self._highdim = highdim or {}
        self._task = task
        self._X_org = X_org
        self._fitted = True
        return self

    def with_highdim(self, highdim: dict, task=None, num_clusters=2):
        """Criterion side: inject highdim params and task without fitting."""
        self._highdim = dict(highdim or {})
        if task:
            self._task = task
        self._num_clusters = int(num_clusters) if num_clusters else 2
        return self

    @property
    def ranking(self) -> np.ndarray:
        """Full ranking (best->worst); ranking mode only."""
        if self._ranking is None:
            self._ranking = self._compute_ranking()
        return self._ranking

    def _compute_ranking(self) -> np.ndarray:
        raise NotImplementedError

    def select(self, n_features: int) -> np.ndarray:
        """Selected feature indices for a given count."""
        if self.mode == "ranking":
            return np.asarray(self.ranking[:n_features])
        return np.asarray(self._search(n_features))

    def _search(self, n_features: int) -> np.ndarray:
        raise NotImplementedError

    def criterion(self, stats, X_metric, y_metric, X_org, selected) -> float:
        """Criterion l(S) on subset; stats are shared metric-side values."""
        raise NotImplementedError

    def param_hash(self, length: int = 10) -> str:
        return param_hash(self.params, length)


class RankingScoreSumSelector(BaseSelector):
    """Generic ranking selector: per-feature scores, direction, subset-sum criterion."""

    mode = "ranking"
    score_key = None         # key into stats.scores
    descending = True        # sort direction (True: larger better; False: smaller better)

    def _compute_scores(self) -> np.ndarray:
        raise NotImplementedError

    def _compute_ranking(self) -> np.ndarray:
        scores = np.asarray(self._compute_scores(), dtype=float)
        self._scores = scores
        if self.descending:
            return np.argsort(scores)[::-1]
        return np.argsort(scores)

    def criterion(self, stats, X_metric, y_metric, X_org, selected) -> float:
        return float(np.sum(stats.scores[self.score_key][selected]))
