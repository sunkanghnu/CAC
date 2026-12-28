"""skrebate compat: ReliefF discrete-threshold kwarg renamed to categorical_threshold in 0.8+."""
from __future__ import annotations


def make_relieff(n_neighbors: int, n_features_to_select: int,
                 n_jobs: int = 1, threshold: int = 20):
    from skrebate import ReliefF
    kw = dict(n_neighbors=n_neighbors,
              n_features_to_select=n_features_to_select,
              n_jobs=n_jobs)
    try:
        return ReliefF(discrete_threshold=threshold, **kw)
    except TypeError:
        return ReliefF(categorical_threshold=threshold, **kw)
