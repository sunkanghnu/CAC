"""SIS (Sure Independence Screening, Fan & Lv, JRSS-B 2008): rank by |Pearson corr(X_i, Y)|."""
from __future__ import annotations

import numpy as np

from .base import BaseSelector


def _marginal_corr(X, y) -> np.ndarray:
    """Vectorized per-feature Pearson marginal correlation (O(p*n)); keeps sparse ops for sparse input."""
    import scipy.sparse as sp
    yc = y - y.mean()
    if sp.issparse(X):
        # CSR column centering: subtract each column mean from its nonzeros (no row broadcast)
        mean = np.asarray(X.mean(axis=0)).ravel()
        Xc = X.copy()
        Xc.data = Xc.data - mean[Xc.indices]
        yc2 = yc.reshape(-1, 1)                  # sparse right-multiplication needs 2D; result is dense
        num = np.asarray(Xc.T @ yc2).ravel()
        den = np.sqrt(np.asarray(Xc.power(2).sum(axis=0)).ravel() * (yc ** 2).sum() + 1e-12)
        return np.abs(num / den)
    Xc = X - X.mean(axis=0)
    num = Xc.T @ yc
    den = np.sqrt((Xc ** 2).sum(axis=0) * (yc ** 2).sum() + 1e-12)
    return np.abs(num / den)


class SisSelector(BaseSelector):
    name = "sis"
    display_name = "SIS"
    mode = "ranking"
    requires_y = True

    def _compute_scores(self) -> np.ndarray:
        return _marginal_corr(self._X, self._y)

    def _compute_ranking(self) -> np.ndarray:
        scores = np.asarray(self._compute_scores(), dtype=float)
        self._scores = scores
        return np.argsort(scores)[::-1]

    def criterion(self, stats, X_metric, y_metric, X_org, selected) -> float:
        return float(np.sum(_marginal_corr(X_metric[:, selected], y_metric)))
