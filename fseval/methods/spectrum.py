"""SPECtrum feature selection (ranking); lower score is better."""
from __future__ import annotations

import numpy as np
from skfeature.function.similarity_based import SPEC

from .base import RankingScoreSumSelector
from .. import highdim


class SpectrumSelector(RankingScoreSumSelector):
    name = "spectrum"
    display_name = "SPECtrum"
    score_key = "spectrum"
    descending = False
    accepts_sparse = True
    uses_org = False
    reuse_ranking_across_k = True
    # Builds a sample x sample Gram / kNN graph: reads the unified row cap highdim.max_rows_nn.
    uses_nn_rows = True

    # Shared-Gram path is exact for SPEC; gate it by dimension, not by dataset.
    auto_min_features = 1000
    auto_max_features = 20000

    @staticmethod
    def _spec_scores(X, W) -> np.ndarray:
        """SPEC style-0 scores in closed form (no eigendecomposition).

        skfeature's ``SPEC.spec(style=0)`` evaluates

            sum_{i<n} lambda_i (u_i^T fhat)^2 / (1 - (fhat^T v)^2)

        where ``fhat = D^{1/2} f`` is unit-normalized, ``u_i`` are the
        eigenvectors of the normalized Laplacian ``Lhat = I - D^{-1/2} W
        D^{-1/2}``, and the last (trivial) eigenvector has eigenvalue 0.
        The sum is therefore exactly the quadratic form ``fhat^T Lhat fhat``:

            numerator   = f^T L f / ||fhat||^2
            denominator = 1 - (f^T D 1)^2 / (||fhat||^2 * 1^T D 1)

        with ``L = D - W``.  This keeps skfeature's conventions: features
        with ``||fhat|| < 100*eps`` get the 1000 sentinel, non-finite ratios
        become 0 (same as the previous ``_spec_scores``).
        """
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError("X must be 2-D")
        n, p = X.shape
        d = np.asarray(W.sum(axis=1)).ravel().astype(np.float64)
        if d.shape[0] != n:
            raise ValueError("W shape mismatch with X")
        d2 = np.sqrt(np.maximum(d, 0.0))

        fhat = d2[:, None] * X
        nf = np.linalg.norm(fhat, axis=0)
        tiny = nf < 100.0 * np.spacing(1)

        # f^T L f = f^T D f - f^T W f, per feature column.
        num = (np.einsum("ij,ij->j", X, d[:, None] * X)
               - np.einsum("ij,ij->j", X, W @ X))
        # (f^T D 1)^2 / (||fhat||^2 * (1^T D 1))
        proj = np.einsum("ij,ij->j", X, d[:, None])
        s1sq = float(d.sum())

        scores = np.full(p, 1000.0, dtype=np.float64)
        ok = ~tiny
        if np.any(ok):
            den = 1.0 - (proj[ok] ** 2) / (nf[ok] ** 2 * s1sq)
            with np.errstate(divide="ignore", invalid="ignore"):
                scores[ok] = (num[ok] / nf[ok] ** 2) / den
        return np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)

    def _row_idx(self, n: int):
        """Deterministic row subsample for graph methods on huge test sets.

        Uses the unified n x n row cap (``max_rows_nn``): the same fixed-seed
        rows are used for every candidate subset of a column.
        """
        limit = int((self._highdim or {}).get("max_rows_nn", 5000))
        if limit is None or n <= int(limit):
            return None
        seed = int(self._highdim.get("sample_seed", 42))
        key = (int(n), int(limit), seed)
        cache = getattr(self, "_row_idx_cache", None)
        if cache is None:
            cache = {}
            self._row_idx_cache = cache
        if key not in cache:
            cache[key] = highdim.subsample_rows(n, int(limit), seed)
        return cache[key]

    def criterion(self, stats, X_metric, y_metric, X_org, selected) -> float:
        """CAC criterion on the method input view (standardized by default; lower is better)."""
        sel = np.asarray(selected, dtype=int).ravel()
        if sel.size < 2:
            return 0.0
        key = tuple(np.sort(sel).tolist())
        if not hasattr(self, "_crit_cache"):
            self._crit_cache = {}
        if key in self._crit_cache:
            return self._crit_cache[key]
        X = X_metric[:, sel]
        if hasattr(X, "toarray"):
            X = X.toarray()
        X = np.asarray(X, dtype=float)
        ridx = self._row_idx(X.shape[0])
        if ridx is not None:
            X = X[ridx]
        from skfeature.utility.construct_W import construct_W
        W = construct_W(X.copy()).toarray()
        val = float(np.sum(self._spec_scores(X, W)))
        self._crit_cache[key] = val
        return val

    def criterion_column(self, stats, X_metric, y_metric, X_org, subsets) -> np.ndarray:
        """Exact batch entry: rebuild the same cosine kNN graph from the subset
        Gram, then call the closed-form SPEC score on the selected columns.

        The graph construction is still the legacy path (construct_W) so values
        match the per-subset ``criterion`` path; only the eigensolve is removed.
        """
        from .. import highdim
        from skfeature.utility.construct_W import construct_W

        subsets = np.asarray(subsets)
        n_q = subsets.shape[0]
        out = np.zeros(n_q, dtype=float)
        if n_q == 0:
            return out
        if not hasattr(self, "_crit_cache"):
            self._crit_cache = {}
        ridx = self._row_idx(int(X_metric.shape[0]))

        for i in range(n_q):
            sel = np.asarray(subsets[i], dtype=int).ravel()
            if sel.size < 2:
                out[i] = 0.0
                continue
            key = tuple(np.sort(sel).tolist())
            if key in self._crit_cache:
                out[i] = self._crit_cache[key]
                continue
            Xs = highdim.dense_cols(X_metric, sel)
            if ridx is not None:
                Xs = Xs[ridx]
            W = np.asarray(construct_W(Xs.copy()).toarray(), dtype=np.float64)
            val = float(np.sum(self._spec_scores(Xs, W)))
            self._crit_cache[key] = val
            out[i] = val
        return out

    @staticmethod
    def _clip(s):
        finite = s[np.isfinite(s)]
        lo, hi = (float(finite.min()), float(finite.max())) if finite.size else (0.0, 0.0)
        return np.clip(np.nan_to_num(s, nan=hi, posinf=hi, neginf=lo), lo, hi)

    def _compute_scores(self) -> np.ndarray:
        import scipy.sparse as sp
        p = self._X.shape[1]
        n = self._X.shape[0]
        gcfg = self._highdim.get("gram_shared") if isinstance(self._highdim, dict) else None
        if isinstance(gcfg, dict) and gcfg.get("enabled"):
            lo = int(gcfg.get("min_features", self.auto_min_features))
            hi = int(gcfg.get("max_features", self.auto_max_features))
            if lo <= p <= hi:
                from ..spectral_gram import spec_scores_for_X
                s = spec_scores_for_X(
                    self._X, max_rows=int((self._highdim or {}).get("max_rows_nn", 5000)),
                    seed=int(self._highdim.get("sample_seed", 42)),
                    k=int(gcfg.get("spec_k", 5)),
                    chunk=int(gcfg.get("spec_chunk", 512)))
                return self._clip(s)

        limit = int((self._highdim or {}).get("max_rows_nn", 5000))   # unified n x n row cap
        seed = int(self._highdim.get("sample_seed", 42))
        Xg = (self._X[highdim.subsample_rows(n, limit, seed)]
              if limit is not None and n > limit else self._X)
        if sp.issparse(Xg):
            Xg = Xg.toarray()
        # Use construct_W (cosine + kNN + 0/1) instead of the default RBF kernel,
        # which underflows to zero for large p; construct_W normalizes X in place, so pass a writable copy.
        from skfeature.utility.construct_W import construct_W
        W = construct_W(np.asarray(Xg).copy()).toarray()
        s = self._spec_scores(Xg, W)
        return self._clip(s)
