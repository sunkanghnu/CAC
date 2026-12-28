"""HSIC-Lasso (Yamada et al., Neural Computation 2014): per-feature HSIC design columns + sparse Lasso regression."""
from __future__ import annotations

import ast
import hashlib
import inspect
import os
import textwrap

import numpy as np
from scipy.spatial.distance import pdist

from .base import BaseSelector
from .. import highdim
from ..logging_utils import get_logger

log = get_logger()

_MAX_PAIRS_MEDIAN = 500_000


def _rbf_gram_1d(x: np.ndarray, width=None) -> np.ndarray:
    n = x.shape[0]
    d2 = (x[:, None] - x[None, :]) ** 2
    if width is None:
        flat = d2[np.triu_indices(n, k=1)]
        med = np.median(flat) if flat.size else 1.0
        width = np.sqrt(max(med, 1e-12))
    return np.exp(-d2 / (2.0 * width ** 2))


def _hsic_1d(x: np.ndarray, y: np.ndarray) -> float:
    """Single-feature HSIC (reference, unchunked; for checks and small-n fallback)."""
    n = x.shape[0]
    Kx = _rbf_gram_1d(x)
    Ky = _rbf_gram_1d(y)
    Kx = Kx - Kx.mean(0, keepdims=True) - Kx.mean(1, keepdims=True) + Kx.mean()
    Ky = Ky - Ky.mean(0, keepdims=True) - Ky.mean(1, keepdims=True) + Ky.mean()
    return float(np.mean(Kx * Ky))


def _median_sq_dist(x: np.ndarray, seed: int) -> float:
    """Median of 1-D squared distances (bandwidth heuristic)."""
    n = x.size
    if n < 2:
        return 1.0
    total = n * (n - 1) // 2
    if total <= _MAX_PAIRS_MEDIAN:
        d = pdist(x.reshape(-1, 1), "sqeuclidean")
    else:
        rng = np.random.default_rng(seed)
        i = rng.integers(0, n, _MAX_PAIRS_MEDIAN)
        j = rng.integers(0, n, _MAX_PAIRS_MEDIAN)
        m = i != j
        d = (x[i[m]] - x[j[m]]) ** 2
    med = float(np.median(d)) if d.size else 1.0
    return max(med, 1e-12)


def _dense_marginal_hsic_vector(X, y, cap: int = 8000, seed: int = 42,
                                block: int = 512, dtype=np.float32) -> np.ndarray:
    """Per-feature HSIC(X_j;Y) vector h (length p), computed in row/feature blocks in place."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).ravel()
    n0, p = X.shape
    if cap is not None and n0 > cap:
        ridx = np.sort(np.random.default_rng(seed).choice(n0, cap, replace=False))
        X = X[ridx]
        y = y[ridx]
    n = X.shape[0]
    if n < 3 or p < 1:
        return np.zeros(p)

    Xf = np.ascontiguousarray(X, dtype=dtype)
    yf = np.ascontiguousarray(y, dtype=dtype)
    wy = dtype(1.0 / (2.0 * _median_sq_dist(y, seed)))
    wx = np.empty(p, dtype=dtype)
    for j in range(p):
        wx[j] = 1.0 / (2.0 * _median_sq_dist(X[:, j], seed))

    acc = np.zeros(p)      # Σ Kx∘Ky
    dot = np.zeros(p)      # s_x·s_y
    Sx = np.zeros(p)       # 1ᵀKx1
    Sy = 0.0

    for s in range(0, n, block):
        e = min(s + block, n)
        dy = yf[s:e, None] - yf[None, :]
        Ky = np.exp(-(dy * dy) * wy, dtype=dtype)      # (b, n)
        sy_blk = Ky.sum(axis=1, dtype=np.float64)      # (b,)
        Sy += float(sy_blk.sum())
        for j in range(p):
            col = Xf[:, j]
            dx = col[s:e, None] - col[None, :]         # (b, n)
            np.multiply(dx, dx, out=dx)
            np.multiply(dx, -wx[j], out=dx)
            Kx = np.exp(dx, out=dx)
            kx1 = Kx.sum(axis=1, dtype=np.float64)     # (b,)
            Kx *= Ky                                   # in-place: Kx *= Ky
            acc[j] += float(Kx.sum(dtype=np.float64))
            dot[j] += float(kx1 @ sy_blk)
            Sx[j] += float(kx1.sum())

    return (acc - (2.0 / n) * dot + Sx * Sy / (n * n)) / (n * n)


def _sparse_marginal_hsic_vector(X, y, cap: int = 8000, seed: int = 42,
                                  dtype=np.float32) -> np.ndarray:
    """Exact per-feature HSIC for CSC columns using the nonzero support S.

    For a column with support S (size s), all n x n kernel terms can be
    expressed with the s x s submatrix and the row sums of Ky; zero rows are
    handled in closed form.  Complexity is O(s^2) per column, not O(n^2).
    """
    import scipy.sparse as sp

    if not sp.issparse(X):
        return _dense_marginal_hsic_vector(X, y, cap=cap, seed=seed, dtype=dtype)

    Xc = X.tocsc()
    y = np.asarray(y, dtype=np.float64).ravel()
    n0, p = Xc.shape
    if cap is not None and n0 > cap:
        ridx = np.sort(np.random.default_rng(seed).choice(n0, cap, replace=False))
        Xc = Xc[ridx]
        y = y[ridx]
    n = Xc.shape[0]
    if n < 3 or p < 1:
        return np.zeros(p)

    yf = np.ascontiguousarray(y, dtype=dtype)
    wy = dtype(1.0 / (2.0 * _median_sq_dist(y, seed)))
    dy = yf[:, None] - yf[None, :]
    Ky = np.exp(-(dy * dy) * wy, dtype=dtype)
    sy = Ky.sum(axis=1, dtype=np.float64)
    Sy = float(sy.sum())
    total_pairs = n * (n - 1) // 2

    out = np.zeros(p, dtype=np.float64)
    indptr, indices, data = Xc.indptr, Xc.indices, Xc.data
    for j in range(p):
        a, b = int(indptr[j]), int(indptr[j + 1])
        if a == b:
            continue
        idx = indices[a:b]
        xs = data[a:b].astype(np.float64, copy=False)
        s = int(idx.size)

        # If the zero-zero pairs dominate, the pairwise-distance median is 0.
        if 2 * ((n - s) * (n - s - 1) // 2) > total_pairs:
            med = 0.0
        else:
            xd = np.zeros(n, dtype=np.float64)
            xd[idx] = xs
            med = _median_sq_dist(xd, seed)
        wx = 1.0 / (2.0 * max(med, 1e-12))

        z = np.exp(-xs * xs * wx)
        d = xs[:, None] - xs[None, :]
        d = d * d
        dmat = np.exp(-d * wx)
        dsum = dmat.sum(axis=1)
        tz = float(z.sum())
        kz = (n - s) + tz
        kS = (n - s) * z + dsum
        Sx = (n - s) * kz + float(kS.sum())

        syS = float(sy[idx].sum())
        syZ = Sy - syS
        dot = kz * syZ + float(kS @ sy[idx])

        sub = Ky[np.ix_(idx, idx)]
        rowS = sub.sum(axis=1, dtype=np.float64)
        sumS = float(rowS.sum())
        rowZ = sy[idx] - rowS
        acc = (Sy
               + 2.0 * float(np.sum((z - 1.0) * rowZ))
               + (float(np.sum(dmat * sub)) - sumS))
        out[j] = (acc - (2.0 / n) * dot + Sx * Sy / (n * n)) / (n * n)
    return out


def marginal_hsic_vector(X, y, cap: int = 8000, seed: int = 42,
                         block: int = 512, dtype=np.float32,
                         sparse: bool = False) -> np.ndarray:
    """Per-feature HSIC(X_j;Y); sparse=True uses the exact CSC support formula."""
    if sparse:
        return _sparse_marginal_hsic_vector(X, y, cap=cap, seed=seed, dtype=dtype)
    return _dense_marginal_hsic_vector(X, y, cap=cap, seed=seed,
                                       block=block, dtype=dtype)


def _code_hash(cap: int, seed: int, sparse: bool = False) -> str:
    funcs = ((_sparse_marginal_hsic_vector, _median_sq_dist) if sparse
             else (_dense_marginal_hsic_vector, _median_sq_dist))
    src = "".join(textwrap.dedent(inspect.getsource(f)) for f in funcs)
    if not sparse:
        # Preserve the legacy dense cache key: the old function was called
        # marginal_hsic_vector, with identical body/signature.
        src = src.replace("_dense_marginal_hsic_vector", "marginal_hsic_vector")
    tree = ast.parse(src)
    h = hashlib.sha1(ast.dump(tree, annotate_fields=True,
                              include_attributes=False).encode()).hexdigest()[:10]
    tag = "|sparse=true" if sparse else ""
    return hashlib.sha1(f"{h}|cap={cap}|seed={seed}{tag}".encode()).hexdigest()[:10]


class HsicLassoSelector(BaseSelector):
    name = "hsiclasso"
    display_name = "HSIC-Lasso"
    mode = "ranking"
    requires_y = True
    # Builds sample x sample kernel blocks: reads the unified row cap highdim.max_rows_nn
    # (was: no row cap on either side).
    uses_nn_rows = True

    def _nn_rows(self) -> int:
        return int((self._highdim or {}).get("max_rows_nn", 5000))

    def __init__(self, params=None):
        super().__init__(params)
        self._sample_seed = int(self.params.get("sample_seed", 42))
        self._use_sparse = bool(self.params.get("sparse", False))
        self._vectorized_design = bool(self.params.get("vectorized_design", False))
        # Do not init the criterion cache here: __init__ is in the source fingerprint; handle it lazily via getattr.

    # ---------------- selection side ----------------
    def _fast_design_ranking(self, X, y, n_sel: int, B: int, M: int) -> np.ndarray | None:
        """Batch Block-HSIC design matrix, equivalent to pyHSICLasso's per-feature path.

        Returns local feature indices, or None when the exact-divisor / shape
        guards are not met and the library path should be used.
        """
        import scipy.sparse as sp
        from pyHSICLasso.hsic_lasso import compute_kernel
        from pyHSICLasso.nlars import nlars

        if sp.issparse(X):
            X = np.asarray(X.toarray(), dtype=float)
        else:
            X = np.asarray(X, dtype=float)
        n, d = X.shape
        if n < 3 or d < 1 or B < 2 or n % B != 0:
            return None
        M_eff = 1 + bool(n // B - 1) * (M - 1)

        Xf = np.ascontiguousarray(X.T, dtype=np.float32)
        std = Xf.std(axis=1, keepdims=True) + 10e-20
        Xf = (Xf / std).astype(np.float32)
        H = (np.eye(B, dtype=np.float32)
             - 1 / B * np.ones((B, B), dtype=np.float32))

        state = np.random.get_state()
        try:
            index = np.arange(n)
            perms = []
            for m in range(M_eff):
                np.random.seed(m)
                index = np.random.permutation(index)
                perms.append(index.copy())
        finally:
            np.random.set_state(state)

        batch = max(1, int(self.params.get("vectorized_batch", 32)))
        K = np.empty((d, n * B * M_eff), dtype=np.float32)
        nblocks = n // B
        st = 0
        for m in range(M_eff):
            index = perms[m]
            for i in range(0, n, B):
                idx = index[i:i + B]
                Bb = int(idx.size)
                Hn = H[:Bb, :Bb]
                for f0 in range(0, d, batch):
                    f1 = min(f0 + batch, d)
                    block = Xf[f0:f1, idx]                 # F x Bb
                    sq = np.power(block, 2)
                    dist2 = (sq[:, None, :] + sq[:, :, None]
                             - 2.0 * block[:, :, None] * block[:, None, :])
                    Kb = np.exp(-dist2 / 2.0)
                    Kc = np.matmul(np.matmul(Hn, Kb), Hn)
                    norm = (np.linalg.norm(Kc, axis=(1, 2), keepdims=True)
                            + 10e-10)
                    K[f0:f1, st:st + Bb * Bb] = (Kc / norm).reshape(f1 - f0, Bb * Bb)
                st += Bb * Bb

        K *= np.float32(np.sqrt(1.0 / (nblocks * M_eff)))
        y = np.asarray(y).ravel()
        y_kernel = "Gaussian" if self._task == "regression" else "Delta"
        L = compute_kernel(y.reshape(1, n), y_kernel, B, M_eff, 0)
        L = np.reshape(L, (n * B * M_eff, 1))
        KtL = np.dot(K, L) * np.float32(1.0 / (nblocks * M_eff))
        # NLARS adds unseeded N(0, 1e-9) noise; seed it for reproducible rankings.
        state = np.random.get_state()
        try:
            np.random.seed(int(self._sample_seed))
            _, _, A_sorted, _, _, _ = nlars(K.T, KtL, n_sel, 10)
        finally:
            np.random.set_state(state)
        return np.asarray(A_sorted, dtype=int)

    def _compute_ranking(self) -> np.ndarray:
        from pyHSICLasso import HSICLasso
        X = self._X
        y = self._y
        # Unified n x n row cap (no-op when the training set already fits).
        rows = highdim.subsample_rows(int(X.shape[0]), self._nn_rows(), self._sample_seed)
        if rows is not None:
            X, y = X[rows], np.asarray(y)[rows]
        p = X.shape[1]
        n_sel = min(int(self._max_k) if self._max_k else p - 1, p - 1)
        n_sel = max(n_sel, 1)
        # Block HSIC block size / sampling / parallelism (pyHSICLasso defaults B=20, M=3, n_jobs=-1).
        # Overridable per dataset via the highdim section in configs/datasets.yaml.
        _hd = getattr(self, "_highdim", None) or {}
        _B = int(_hd.get("hsiclasso_block", 20))
        _M = int(_hd.get("hsiclasso_M", 3))
        _jobs = int(_hd.get("hsiclasso_jobs", -1))

        feat = None
        if self._vectorized_design:
            try:
                feat = self._fast_design_ranking(X, y, n_sel, _B, _M)
                if feat is not None:
                    log.info("HSIC-Lasso vectorized design: %d features, n=%d, B=%d, M=%d",
                             p, X.shape[0], _B, _M)
            except Exception as e:  # noqa: BLE001
                log.warning("HSIC-Lasso vectorized design failed (%s); using library path", e)
                feat = None

        if feat is None:
            hsic_lasso = HSICLasso()
            Xuse, yuse = np.asarray(X, dtype=float), y
            # pyHSICLasso's NLARS adds unseeded N(0, 1e-9) noise (nlars.py); seed the
            # global RNG for the whole fit so the ranking is reproducible.
            state = np.random.get_state()
            try:
                np.random.seed(int(self._sample_seed))
                hsic_lasso.input(Xuse, yuse)
                if self._task == "regression":
                    hsic_lasso.regression(n_sel, B=_B, M=_M, n_jobs=_jobs)
                else:
                    hsic_lasso.classification(n_sel, B=_B, M=_M, n_jobs=_jobs)
                feat = np.asarray(hsic_lasso.get_features(), dtype=int) - 1
                feat = feat[feat >= 0]
            except Exception as e:  # noqa: BLE001
                log.warning("HSIC-Lasso failed (%s); fallback to marginal-correlation ranking", e)
                from .sis import _marginal_corr
                sc = _marginal_corr(Xuse, y)
                order = np.argsort(sc)[::-1]
                seen, feat = set(), []
                for f in order.tolist():
                    if f not in seen:
                        seen.add(f)
                        feat.append(f)
                rest = [i for i in range(p) if i not in seen]
                return np.asarray(feat + rest, dtype=int)
            finally:
                np.random.set_state(state)
        order = feat
        seen, uniq = set(), []
        for f in np.asarray(order, dtype=int).tolist():
            if f not in seen:
                seen.add(f)
                uniq.append(f)
        rest = [i for i in range(p) if i not in seen]
        return np.asarray(uniq + rest, dtype=int)

    # ---------------- criterion side (rewritten) ----------------
    def _get_vector(self, stats, X_metric, y_metric, cap):
        key = (X_metric.shape, cap, self._sample_seed, self._use_sparse)
        if getattr(self, "_vec", None) is not None and getattr(self, "_vec_key", None) == key:
            return self._vec
        cache = getattr(stats, "_cache", None)
        ns = getattr(stats, "_ns", "")
        path = None
        vec = None
        if cache is not None and ns:
            try:
                path = cache.shared_comp_path(
                    ns, "hsic_marginal",
                    _code_hash(cap, self._sample_seed, self._use_sparse))
                if os.path.exists(path):
                    payload = cache.load_pkl(path)
                    if len(payload.get("vec", [])) == X_metric.shape[1]:
                        vec = np.asarray(payload["vec"], dtype=float)
            except Exception:                       # noqa: BLE001
                vec = None
        if vec is None:
            if self._use_sparse and hasattr(X_metric, "toarray"):
                vec = marginal_hsic_vector(X_metric, y_metric, cap=cap,
                                           seed=self._sample_seed, sparse=True)
            else:
                Xd = (highdim.dense_cols(X_metric, np.arange(X_metric.shape[1]))
                      if hasattr(X_metric, "toarray") else np.asarray(X_metric, dtype=float))
                vec = marginal_hsic_vector(Xd, y_metric, cap=cap,
                                           seed=self._sample_seed, sparse=False)
            if path is not None:
                try:
                    cache.save_pkl(path, {"vec": vec, "shape": X_metric.shape,
                                          "cap": cap, "seed": self._sample_seed,
                                          "sparse": self._use_sparse})
                except Exception:                   # noqa: BLE001
                    pass
        self._vec, self._vec_key = vec, key
        return vec

    def criterion(self, stats, X_metric, y_metric, X_org, selected) -> float:
        """Criterion for subset S = sum of HSIC(X_j;Y) (separable: one precompute + O(|S|) sum)."""
        sel = np.asarray(selected, dtype=int).ravel()
        if sel.size < 1 or X_metric.shape[0] < 3:
            return 0.0
        cap = self._nn_rows()                  # unified n x n row cap
        try:
            vec = self._get_vector(stats, X_metric, y_metric, cap)
        except Exception as e:                      # noqa: BLE001
            log.warning("hsiclasso precompute failed, falling back to per-subset: %s", e)
            vec = None
        if vec is not None and vec.size == X_metric.shape[1]:
            return float(vec[sel].sum())
        Xs = highdim.dense_cols(X_metric, sel)
        return float(sum(_hsic_1d(Xs[:, j], y_metric) for j in range(Xs.shape[1])))
