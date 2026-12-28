"""Pairwise entropy tables for CMIM/DISR, built once per dataset."""
from __future__ import annotations

import hashlib
import os

import numpy as np

from ._itb_greedy import build_tables, univariate_terms, _n_bins_of
from ._itb_utils import discretize_X, discretize_y

P_MAX = 1500


def _digest(X, y) -> str:
    X = np.asarray(X, dtype=float)
    n, p = X.shape
    step_n = max(1, n // 200)
    step_p = max(1, p // 200)
    h = hashlib.sha1()
    h.update(np.ascontiguousarray(X[::step_n, ::step_p]).tobytes())
    h.update(np.ascontiguousarray(np.asarray(y)[::step_n]).tobytes())
    h.update(f"|{n}x{p}".encode())
    return h.hexdigest()[:10]


def full_tables(X_metric, y_metric, regression: bool, n_bins: int,
                cache=None, ns: str = "", tag: str = "itb", pmax: int = P_MAX):
    """Return {'Xd','yd','pairH','tripleH','h_y','hx','hxy','nb'} or None if p too large."""
    import scipy.sparse as sp
    X = X_metric.toarray() if sp.issparse(X_metric) else np.asarray(X_metric, dtype=float)
    y = np.asarray(y_metric).ravel()
    p = X.shape[1]
    if p > pmax or p < 2:
        return None
    key = _digest(X, y) + f"|b{n_bins}"
    path = None
    if cache is not None and ns:
        try:
            path = cache.shared_comp_path(ns, f"itb_{tag}", key)
            if os.path.exists(path):
                payload = cache.load_pkl(path)
                if payload.get("p") == p:
                    return payload
        except Exception:                        # noqa: BLE001
            path = None
    Xd = discretize_X(X, n_bins)
    yd = discretize_y(y, regression, n_bins)
    nb = _n_bins_of(Xd)
    pairH, tripleH = build_tables(Xd, yd, nb)
    h_y, hx, hxy = univariate_terms(Xd, yd, nb)
    payload = dict(Xd=Xd, yd=yd, pairH=pairH, tripleH=tripleH,
                   h_y=h_y, hx=hx, hxy=hxy, nb=nb, p=p)
    if path is not None:
        try:
            cache.save_pkl(path, payload)
        except Exception:                        # noqa: BLE001
            pass
    return payload


def subset_tables(Xs, y_metric, regression: bool, n_bins: int):
    """Fallback: build a d x d table for the current subset only."""
    Xd = discretize_X(Xs, n_bins)
    yd = discretize_y(y_metric, regression, n_bins)
    nb = _n_bins_of(Xd)
    pairH, tripleH = build_tables(Xd, yd, nb)
    h_y, hx, hxy = univariate_terms(Xd, yd, nb)
    return Xd, yd, nb, pairH, tripleH, (h_y, hx, hxy)
