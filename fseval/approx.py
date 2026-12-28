"""High-dimensional approximations on the selection side (very large datasets only).

Accuracy and CAC still use all features/samples; only how a method picks
features is approximated, for specified datasets (e.g. ng20). Two approximations:
1. Feature screening: chi2 (classification) or |Pearson| (regression) reduces p
   to target_features (default 3000); unselected features trail the ranking by
   original index.
2. Sample projection (neighbor/distance methods): Gaussian random projection to
   proj_dim (default 512) dims, used only to find neighbors; scoring stays on the
   original features.
All approximations are logged and saved to cache/<ds>/selection_approx.json.
"""
from __future__ import annotations

import json
import os

import numpy as np


def screen_features(X, y, task: str, target: int, seed: int = 42,
                    statistic: str = "chi2") -> np.ndarray:
    """Screen p features to target by statistic; return sorted original indices.

    statistic="chi2"          supervised: chi2 (classification) or |Pearson| (regression) against y.
    statistic="raw_variance"  unsupervised: variance of X.  Pass the raw training matrix:
                              standardized training columns all have variance 1, so the
                              statistic is degenerate on the standardized view.
    """
    if hasattr(X, "toarray"):
        X = X.toarray()
    X = np.asarray(X, dtype=float)
    n, p = X.shape
    target = int(min(target, p))
    if target >= p:
        return np.arange(p)
    if statistic == "raw_variance":
        xc = X - X.mean(axis=0, keepdims=True)
        stat = np.einsum("ij,ij->j", xc, xc)
    elif statistic == "chi2":
        y = np.asarray(y).ravel()
        if task == "classification":
            from sklearn.feature_selection import chi2
            Xn = X - X.min(axis=0, keepdims=True)          # chi2 requires non-negative features
            stat, _ = chi2(Xn, y)
        else:
            # regression: |Pearson correlation|
            xc = X - X.mean(axis=0, keepdims=True)
            yc = y - y.mean()
            denom = np.sqrt((xc ** 2).sum(axis=0) * (yc ** 2).sum()) + 1e-30
            stat = np.abs(xc.T @ yc / denom)
    else:
        raise ValueError(f"unknown screening statistic: {statistic!r}")
    stat = np.nan_to_num(stat, nan=-np.inf, posinf=np.inf, neginf=-np.inf)
    # stable sort: ties by index for reproducibility
    order = np.lexsort((np.arange(p), -stat))
    return np.sort(order[:target])


def project_samples(X, proj_dim: int, seed: int = 42) -> np.ndarray:
    """Gaussian random projection (Johnson-Lindenstrauss): neighbor search only, not scoring."""
    X = np.asarray(X, dtype=float)
    n, p = X.shape
    if p <= proj_dim:
        return X
    rng = np.random.default_rng(seed)
    omega = rng.normal(size=(p, int(proj_dim))) / np.sqrt(float(proj_dim))
    return X @ omega



def _diff_row(X, Xn, nbr, i, continuous, ramp_cols, sd, rng_):
    """Feature diffs between sample i and each neighbor (skrebate convention)."""
    raw = np.abs(X[nbr] - X[i])                       # (m, p) raw diffs
    d = raw / rng_                                    # normalized
    if ramp_cols.any():                               # mixed data: > std scores 1
        big = raw[:, ramp_cols] > sd[ramp_cols]
        d[:, ramp_cols] = np.where(big, 1.0, d[:, ramp_cols])
    d[:, ~continuous] = (X[nbr][:, ~continuous] != X[i, ~continuous])
    return d

def relieff_scores(X, y, n_neighbors: int = 10, proj_dim: int | None = None,
                   seed: int = 42) -> np.ndarray:
    """Vectorized ReliefF: find neighbors in projected space, score on original features.
    
    Differs from skrebate only in neighbor search (512-dim random projection vs
    full Euclidean distance); scoring is identical. Continuous/discrete split
    follows skrebate (>20 unique values => continuous).
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y).ravel()
    n, p = X.shape
    lo = X.min(axis=0)
    hi = X.max(axis=0)
    rng_ = np.where(hi - lo < 1e-12, 1.0, hi - lo)
    Xn = (X - lo) / rng_
    sd = X.std(axis=0)
    continuous = np.array([np.unique(X[:, j]).size > 20 for j in range(p)])
    # skrebate mixed-type rule: on mixed data use a ramp function; a diff
    # above the feature std scores 1, else the normalized diff (scoring_utils.ramp_function).
    mixed = bool(continuous.any() and (~continuous).any())
    ramp_cols = continuous & mixed

    P = Xn if (proj_dim is None or p <= proj_dim) else project_samples(Xn, proj_dim, seed)
    d2 = ((P ** 2).sum(1)[:, None] + (P ** 2).sum(1)[None, :] - 2.0 * (P @ P.T))
    np.fill_diagonal(d2, np.inf)

    classes = np.unique(y)
    idx_by_class = {c: np.flatnonzero(y == c) for c in classes}
    prior = {c: idx_by_class[c].size / n for c in classes}
    k = int(min(n_neighbors, n - 1))

    score = np.zeros(p, dtype=np.float64)
    for i in range(n):
        ci = y[i]
        # hits: k nearest same-class (excluding self)
        same = idx_by_class[ci][idx_by_class[ci] != i]
        hits = same[np.argsort(d2[i, same])[:min(k, same.size)]]
        # misses: prior-weighted from other classes (round(k * P(c)/(1-P(y_i))) each)
        miss_list = []
        for c in classes:
            if c == ci:
                continue
            cand = idx_by_class[c]
            take = int(min(k, cand.size))     # skrebate: take k from each non-own class
            miss_list.append(cand[np.argsort(d2[i, cand])[:take]])
        misses = np.concatenate(miss_list) if miss_list else np.empty(0, dtype=int)
        if hits.size:
            score -= _diff_row(X, Xn, hits, i, continuous, ramp_cols, sd, rng_).mean(axis=0)
        if misses.size:
            score += _diff_row(X, Xn, misses, i, continuous, ramp_cols, sd, rng_).mean(axis=0)
    return score


def record(ds_name: str, cache_dir: str, payload: dict) -> None:
    """Record approximation params/feature count to the cache dir for reproducibility."""
    try:
        path = os.path.join(cache_dir, "selection_approx.json")
        old = {}
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                old = json.load(f)
        old.update(payload)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(old, f, ensure_ascii=False, indent=2)
    except Exception:                                    # noqa: BLE001
        pass
