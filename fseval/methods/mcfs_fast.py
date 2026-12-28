"""MCFS fast path.

This module is a method-local copy of the legacy unsupervised `multi_cluster_fs`:
the kNN graph, median distance, Laplacian eigenmap and LARS target path are
kept identical.  The only change is that the independent LARS fits (one per
spectral dimension) can run in a thread pool instead of serially.

Keeping the implementation here (rather than editing `_legacy_selectors.py`)
means only MCFS cache keys change; see `codehash._EXTRA_DEPS`.
"""
from __future__ import annotations

import numpy as np
from joblib import Parallel, delayed
from scipy.linalg import qr
from sklearn.linear_model import Lars
from sklearn.neighbors import kneighbors_graph

from ._legacy_selectors import _Eigenmap


def _lars_one(X: np.ndarray, y: np.ndarray, cap: int) -> Lars:
    model = Lars(n_nonzero_coefs=cap, fit_intercept=False)
    model.fit(X, y)
    return model


def _lars_models(X: np.ndarray, Y: np.ndarray, cap: int, jobs: int):
    if jobs <= 1 or Y.shape[1] <= 1:
        return [_lars_one(X, Y[:, j], cap) for j in range(Y.shape[1])]
    return Parallel(n_jobs=jobs, prefer="threads")(
        delayed(_lars_one)(X, Y[:, j], cap) for j in range(Y.shape[1]))


def multi_cluster_fs(X, num_selected_features=-1, y=None,
                     laplacian_reduction_dim=5, W=None, lars_cap=None,
                     lars_jobs=1):
    """MCFS ranking; identical math to the legacy implementation."""
    n_samples, n_features = X.shape
    if num_selected_features > n_features or num_selected_features < 0:
        num_selected_features = n_features
    if laplacian_reduction_dim > n_features:
        laplacian_reduction_dim = min(n_features, 50)

    if y is not None:  # supervised (currently unused by McfsSelector)
        class_labels = np.unique(y)
        n_classes = len(class_labels)
        np.random.seed(42)
        Y_rand = np.random.rand(n_classes, n_classes)
        Z = np.zeros((n_samples, n_classes))
        for i, label in enumerate(class_labels):
            idx = np.where(y == label)[0]
            Z[idx] = np.tile(Y_rand[i], (len(idx), 1))
        Q, _ = qr(Z, mode="economic")
        Y = Q[:, 1:]
    else:
        if W is None:
            if n_samples > 3000:
                subset = np.random.choice(n_samples, 3000, replace=False)
                fea_subset = X[subset]
            else:
                fea_subset = X
            dists = (np.sum(fea_subset ** 2, axis=1)[:, np.newaxis]
                     + np.sum(fea_subset ** 2, axis=1)
                     - 2 * fea_subset.dot(fea_subset.T))
            median_dist = np.median(dists)
            W = kneighbors_graph(X, n_neighbors=5, mode="distance",
                                 metric="euclidean")
            W.data = np.exp(-W.data ** 2 / median_dist)
            W = 0.5 * (W + W.T)
        Y, _ = _Eigenmap(W, laplacian_reduction_dim)
        Y = np.array(Y)

    if lars_cap is None:
        lars_cap = 256
    lars_cap = int(min(n_features, max(2, lars_cap)))
    models = _lars_models(X, Y, lars_cap, max(1, int(lars_jobs)))

    feature_scores = np.zeros(n_features)
    for model in models:
        feature_scores += np.abs(model.coef_)
    sorted_idx = np.argsort(feature_scores)[::-1]
    return sorted_idx[0:num_selected_features]


def mcfs_residual(Xs: np.ndarray, yks: np.ndarray) -> float:
    """Centered spectral-regression residual, identical to the legacy criterion.

    We deliberately keep numpy's SVD `lstsq`.  `gelsy`/QR variants are faster
    but use a different rank cutoff on degenerate Gisette subsets and change
    the residual by ~1-2%, so they are not a drop-in criterion replacement.
    """
    Xc = Xs - Xs.mean(axis=0, keepdims=True)
    yc = yks - yks.mean(axis=0, keepdims=True)
    keep = Xc.std(axis=0) > 1e-12
    if keep.sum() < 2:
        return 0.0
    Xc = Xc[:, keep]
    a = np.linalg.lstsq(Xc, yc, rcond=None)[0]
    return float(np.linalg.norm(yc - Xc @ a, "fro"))
