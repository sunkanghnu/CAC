"""Supervised ReliefF ranking (higher importance is better; rows subsampled for large n)."""
from __future__ import annotations

import numpy as np

from .base import RankingScoreSumSelector
from . import relieff_vec
from ..skrebate_compat import make_relieff


def _fit_scores(X: np.ndarray, y: np.ndarray, n_neighbors: int, seed: int) -> np.ndarray:
    """ReliefF importance scores.

    The vectorised scorer keeps skrebate's attribute typing, distance array and
    neighbour selection and only replaces its per-instance Python double loop
    (see ``relieff_vec``).  It raises ``NotImplementedError`` whenever the data
    falls outside its contract, in which case skrebate's own loop runs.
    """
    p = X.shape[1]
    rlf = make_relieff(n_neighbors=n_neighbors, n_features_to_select=p, n_jobs=1)
    rlf._run_algorithm = lambda: relieff_vec.scores_from_instance(rlf)
    try:
        np.random.seed(seed)
        rlf.fit(X, y)
        return np.asarray(rlf.feature_importances_, dtype=float)
    except NotImplementedError:
        rlf = make_relieff(n_neighbors=n_neighbors, n_features_to_select=p, n_jobs=1)
        np.random.seed(seed)
        rlf.fit(X, y)
        return np.asarray(rlf.feature_importances_, dtype=float)


class ReliefFSelector(RankingScoreSumSelector):
    name = "relieff"
    display_name = "ReliefF"
    score_key = "relieff"
    descending = True
    requires_y = True

    def _compute_scores(self) -> np.ndarray:
        X = self._X
        n, p = X.shape
        seed = int(self._highdim.get("sample_seed", 42))
        rows = self._highdim.get("max_samples_for_graph")
        n_neighbors = min(100, int(np.ceil(0.3 * n)))
        if rows is not None and n > rows:
            rng = np.random.default_rng(seed)
            sub = rng.choice(n, rows, replace=False)
            return _fit_scores(X[sub], self._y[sub], n_neighbors, seed)
        return _fit_scores(X, self._y, n_neighbors, seed)
