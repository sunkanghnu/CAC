"""FCBF (Fast Correlation-Based Filter, Yu & Liu, ICML 2003): SU-based relevance/redundancy ranking after discretization."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .base import BaseSelector
from ._itb_utils import (discretize, discretize_X, discretize_y, su_between,
                         DEFAULT_BINS)
from ..fast_ig import binary_matrix
from ..logging_utils import get_logger

log = get_logger()


def _binary_su(Xb, y):
    """SU(X_j; y) for all binary columns from one class-count matrix."""
    n, p = Xb.shape
    yidx = np.unique(np.asarray(y).ravel(), return_inverse=True)[1]
    C = int(yidx.max()) + 1 if yidx.size else 0
    if C == 0:
        return np.zeros(p)
    Y = sp.csr_matrix((np.ones(n), (np.arange(n), yidx)), shape=(n, C))
    N1 = np.asarray((Y.T @ Xb).todense(), dtype=float)
    n_c = np.bincount(yidx, minlength=C).astype(float)
    nj = N1.sum(axis=0)
    pj = nj / n
    Hx = -(pj * np.log(pj + 1e-30) + (1.0 - pj) * np.log(1.0 - pj + 1e-30))
    Py = n_c / n
    Hy = -(Py * np.log(Py + 1e-30)).sum()
    Pxy = N1 / n
    Hxy = -(Pxy * np.log(Pxy + 1e-30)).sum(axis=0)
    Px0y = (n_c[:, None] - N1) / n
    Hxy += -(Px0y * np.log(Px0y + 1e-30)).sum(axis=0)
    I = Hx + Hy - Hxy
    return 2.0 * I / (Hx + Hy + 1e-30)


def _binary_su_pair(Xb, block=128):
    """Full binary pairwise SU matrix, exactly, in upper-triangular column blocks."""
    n, p = Xb.shape
    ni = np.asarray(Xb.sum(axis=0)).ravel().astype(float)
    pi = ni / n
    Hx = -(pi * np.log(pi + 1e-30) + (1.0 - pi) * np.log(1.0 - pi + 1e-30))
    SU = np.zeros((p, p), dtype=np.float32)
    Xt = Xb.T.tocsr()
    for j0 in range(0, p, block):
        j1 = min(j0 + block, p)
        # Pair (i, j) only needs computing once: rows i >= j0.
        P = np.asarray((Xt[j0:] @ Xb[:, j0:j1]).todense(), dtype=float)
        p11 = P / n
        p10 = (ni[j0:, None] - P) / n
        p01 = (ni[None, j0:j1] - P) / n
        p00 = (n - ni[j0:, None] - ni[None, j0:j1] + P) / n
        Hxy = (-(p11 * np.log(p11 + 1e-30)) - (p10 * np.log(p10 + 1e-30))
               - (p01 * np.log(p01 + 1e-30)) - (p00 * np.log(p00 + 1e-30)))
        Hx2 = Hx[j0:, None] + Hx[None, j0:j1]
        blk = 2.0 * (Hx2 - Hxy) / (Hx2 + 1e-30)
        SU[j0:, j0:j1] = blk
        SU[j0:j1, j0:] = blk.T
    np.fill_diagonal(SU, 0.0)
    return SU


def _fcbf_removal(su_y, su_pair):
    """Ordered kept features under FCBF's redundancy rule (SU pair >= SU_j removes j)."""
    p = su_y.size
    order = np.argsort(-su_y)
    order = order[su_y[order] > 0.0]
    removed = np.zeros(p, dtype=bool)
    kept = []
    for rank, i in enumerate(order):
        if removed[i]:
            continue
        kept.append(i)
        if rank + 1 >= order.size:
            continue
        later = order[rank + 1:]
        later = later[~removed[later]]
        if later.size:
            removed[later[su_pair[i, later] >= su_y[later]]] = True
    return np.asarray(kept, dtype=int)


class FcbfSelector(BaseSelector):
    name = "fcbf"
    display_name = "FCBF"
    mode = "ranking"
    requires_y = True

    def __init__(self, params=None):
        super().__init__(params)
        self._n_bins = int(self.params.get("n_bins", DEFAULT_BINS))
        self._sample_seed = int(self.params.get("sample_seed", 42))

    def _use_binary(self) -> bool:
        return bool(self.params.get("binary_features", False))

    def _fast_binary(self) -> bool:
        return bool(self.params.get("fast_binary", False)) and self._use_binary()

    def _compute_ranking(self) -> np.ndarray:
        p = self._X.shape[1]
        if self._fast_binary() and self._task == "classification":
            Xb = binary_matrix(self._X)
            Xb = Xb.tocsr() if sp.issparse(Xb) else sp.csr_matrix(Xb)
            su_y = _binary_su(Xb, self._y)
            su_pair = _binary_su_pair(Xb)
            head = _fcbf_removal(su_y, su_pair)
            rest = np.setdiff1d(np.arange(p), head, assume_unique=False)
            return np.concatenate([head, rest])

        from skfeature.function.information_theoretical_based import FCBF
        Xd, yd = discretize(self._X, self._y,
                            regression=(self._task == "regression"), n_bins=self._n_bins)
        try:
            F = FCBF.fcbf(Xd, yd, mode="index")
            F = np.asarray(F, dtype=int)
        except Exception:
            # fcbf stops at the paper's threshold when n_selected_features is unset; fall back to SU ranking on error
            su = np.array([su_between(Xd[:, i], yd) for i in range(Xd.shape[1])])
            order = np.argsort(su)[::-1]
            rest = [i for i in range(p) if i not in set(order.tolist())]
            return np.asarray(list(order) + rest, dtype=int)
        rest = [i for i in range(p) if i not in set(F.tolist())]
        return np.asarray(list(F) + rest, dtype=int)

    def _phi_full(self, stats, X_metric, y_metric) -> np.ndarray:
        """Per-feature SU on discretized columns; summing over S equals per-subset recompute."""
        cache = getattr(stats, "_phi_cache", None)
        if cache is None:
            cache = {}
            setattr(stats, "_phi_cache", cache)
        key = "fcbf_binary" if self._use_binary() else "fcbf"
        if self._fast_binary():
            key += "_fast"
        if cache.get(key + "_failed"):
            raise RuntimeError("cached failure")
        if key in cache:
            return cache[key]

        from .. import highdim
        reg = (self._task == "regression")
        n, p = X_metric.shape
        if self._fast_binary() and not reg:
            Xb = binary_matrix(X_metric).tocsr()
            phi = _binary_su(Xb, y_metric)
            cache[key] = phi
            return phi

        yd = discretize_y(y_metric, regression=reg, n_bins=self._n_bins)
        phi = np.zeros(p, dtype=float)
        chunk = 512
        for s in range(0, p, chunk):
            idx = np.arange(s, min(s + chunk, p))
            Xb = highdim.dense_cols(X_metric, idx)
            if self._use_binary():
                Xd = (Xb > 0).astype(np.int8)
            else:
                Xd = discretize_X(Xb, self._n_bins)     # per-column quantile binning, independent across columns
            for t in range(Xd.shape[1]):
                phi[s + t] = su_between(Xd[:, t], yd)
        cache[key] = phi
        return phi

    def criterion(self, stats, X_metric, y_metric, X_org, selected) -> float:
        # Preferred: score all features once and sum over the subset (exact).
        try:
            phi = self._phi_full(stats, X_metric, y_metric)
            sel = np.asarray(selected, dtype=int).ravel()
            if sel.size == 0:
                return 0.0
            if not hasattr(self, "_crit_cache"):
                self._crit_cache = {}
            key = tuple(np.sort(sel).tolist())
            if key in self._crit_cache:
                return self._crit_cache[key]
            res = float(np.asarray(phi)[sel].sum())
            self._crit_cache[key] = res
            return res
        except Exception as exc:  # noqa: BLE001
            cache = getattr(stats, "_phi_cache", None)
            if cache is not None:
                cache["fcbf_failed"] = True
            log.warning("FCBF full-feature scoring unavailable, falling back to per-subset: %s", exc)

        # Fallback: original implementation
        from .. import highdim
        sel = np.asarray(selected)
        Xs = highdim.dense_cols(X_metric, sel)   # convert sparse input to dense
        reg = (self._task == "regression")
        if self._use_binary():
            Xd, yd = (Xs > 0).astype(np.int8), discretize_y(y_metric, regression=reg, n_bins=self._n_bins)
        else:
            Xd, yd = discretize(Xs, y_metric, regression=reg, n_bins=self._n_bins)
        total = 0.0
        for j in range(Xd.shape[1]):
            total += su_between(Xd[:, j], yd)
        return float(total)

    def criterion_column(self, stats, X_metric, y_metric, X_org, subsets) -> np.ndarray:
        subsets = np.asarray(subsets)
        if subsets.ndim == 1:
            subsets = subsets[None, :]
        try:
            phi = self._phi_full(stats, X_metric, y_metric)
            return np.asarray(phi, dtype=float)[subsets].sum(axis=1)
        except Exception:  # noqa: BLE001
            return np.asarray([self.criterion(stats, X_metric, y_metric, X_org, s)
                               for s in subsets], dtype=float)
