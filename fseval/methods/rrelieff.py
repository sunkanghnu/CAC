"""RReliefF (regression ReliefF) ranking via skrebate.ReliefF; higher importance is better."""
from __future__ import annotations

import numpy as np

from .base import RankingScoreSumSelector
from ..skrebate_compat import make_relieff


def rrelieff_scores(X: np.ndarray, y: np.ndarray, n_neighbors: int | None = None,
                    sample: int = 8000, seed: int = 42) -> np.ndarray:
    """Return per-feature RReliefF scores (higher is better); subsample rows if n > sample."""
    import scipy.sparse as sp
    X = X.toarray() if sp.issparse(X) else np.asarray(X, dtype=float)
    n, p = X.shape
    if n_neighbors is None:
        n_neighbors = min(100, int(np.ceil(0.3 * n)))
    Xs, ys = X, y
    if n > sample:
        rng = np.random.default_rng(seed)
        sub = rng.choice(n, sample, replace=False)
        Xs, ys = X[sub], y[sub]
    rlf = make_relieff(n_neighbors=n_neighbors,
                       n_features_to_select=p, n_jobs=1)
    np.random.seed(seed)
    rlf.fit(Xs, ys)
    return np.asarray(rlf.feature_importances_, dtype=float)


class RReliefFSelector(RankingScoreSumSelector):
    name = "rrelieff"
    display_name = "RReliefF"
    score_key = "rrelieff"
    mode = "ranking"
    descending = True
    requires_y = True
    task_types = {"regression"}

    def _compute_scores(self) -> np.ndarray:
        seed = int(self._highdim.get("sample_seed", 42))
        return rrelieff_scores(self._X, self._y, seed=seed)
