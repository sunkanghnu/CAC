"""Guards for very high-dimensional datasets.

Only two guards remain active in the final runs:
  * p > max_features_full_stats  -> skip dense p x p shared matrices;
  * p > ultra_features           -> compute scores on a seeded feature subsample.
A dataset may also set max_samples_for_graph (creditcard only) to cap the rows
used by graph-based methods. No feature or criterion-side subset subsampling
is applied.
"""
from __future__ import annotations

import numpy as np

from .logging_utils import get_logger

log = get_logger()

_warned = set()


def _warn_once(key: str, msg: str):
    if key not in _warned:
        _warned.add(key)
        log.warning(msg)


def subsample_rows(n: int, limit: int, seed: int):
    """Return sorted row indices, or None when no subsampling is needed."""
    if n <= limit:
        return None
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(n, size=limit, replace=False))
    _warn_once(f"rows:{n}:{limit}:{seed}",
               f"high-dim guard: rows subsampled {n} -> {limit} (seed={seed})")
    return idx


def subsample_features(p: int, limit: int, seed: int):
    """Return sorted feature indices, or None when no subsampling is needed."""
    if p <= limit:
        return None
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(p, size=limit, replace=False))
    _warn_once(f"feats:{p}:{limit}:{seed}",
               f"high-dim guard: features subsampled {p} -> {limit} (seed={seed}); "
               "un-sampled features get the subsample minimum score (rank last)")
    return idx


def extend_scores_to_full(scores_sub: np.ndarray, idx: np.ndarray, p: int) -> np.ndarray:
    """Expand subsample scores to p features; un-sampled features get the minimum."""
    full = np.full(p, float(scores_sub.min()))
    full[idx] = scores_sub
    return full


def dense_cols(X, cols):
    """Select columns of X and return a dense float64 array (sparse-safe)."""
    import scipy.sparse as sp
    Xs = X[:, cols]
    if sp.issparse(Xs):
        return np.asarray(Xs.toarray(), dtype=float)
    return np.asarray(Xs, dtype=float)
