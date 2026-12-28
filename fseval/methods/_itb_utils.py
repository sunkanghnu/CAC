"""Discretization helpers shared by information-theoretic selectors."""
from __future__ import annotations

import numpy as np

from ..logging_utils import get_logger

log = get_logger()

DEFAULT_BINS = 10


def _bin_column(x: np.ndarray, n_bins: int) -> np.ndarray:
    """Quantile-bin a single column into 0..n_bins-1."""
    x = np.asarray(x, dtype=float)
    # Constant column: all in bin 0
    if np.ptp(x) < 1e-12:
        return np.zeros(x.shape[0], dtype=int)
    qs = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
    edges = np.quantile(x, qs)
    edges = np.unique(edges)          # drop duplicate quantiles (repeated values)
    return np.digitize(x, edges).astype(int)


def discretize_X(X: np.ndarray, n_bins: int = DEFAULT_BINS) -> np.ndarray:
    """Quantile-bin every column."""
    X = np.asarray(X, dtype=float)
    out = np.zeros(X.shape, dtype=int)
    for j in range(X.shape[1]):
        out[:, j] = _bin_column(X[:, j], n_bins)
    return out


def discretize_y(y: np.ndarray, regression: bool, n_bins: int = DEFAULT_BINS) -> np.ndarray:
    """Discretize labels: integer-encode classification, bin regression."""
    y = np.asarray(y)
    if not regression:
        if y.dtype.kind in "OUS":
            codes, _ = np.unique(y, return_inverse=True)
            return codes.astype(int)
        return y.astype(int)
    return _bin_column(y.astype(float), n_bins)


def discretize(X: np.ndarray, y: np.ndarray, regression: bool,
               n_bins: int = DEFAULT_BINS):
    """Discretize X and y together."""
    return discretize_X(X, n_bins), discretize_y(y, regression, n_bins)


def su_between(fx: np.ndarray, fy: np.ndarray) -> float:
    """Symmetric uncertainty SU=2I(X;Y)/(H(X)+H(Y)) on integer columns."""
    from skfeature.utility.entropy_estimators import midd, entropyd
    mi = midd(fx, fy)
    hx = entropyd(fx)
    hy = entropyd(fy)
    denom = hx + hy
    if denom < 1e-12:
        return 0.0
    return 2.0 * mi / denom
