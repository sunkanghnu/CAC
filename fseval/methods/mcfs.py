"""MCFS (Multi-Cluster Feature Selection) (ranking): fast method-local path."""
from __future__ import annotations

import os

import numpy as np

from .base import BaseSelector
from .. import highdim
from .mcfs_fast import mcfs_residual, multi_cluster_fs


def _effective_lars_jobs(highdim_cfg: dict, params: dict, n: int, p: int,
                         n_dims: int) -> int:
    """Thread count for independent LARS fits, with nested-parallel protection.

    `parallel.jobs` runs methods in separate processes.  If it is >1, the
    per-method thread budget is divided by that count; the caller may override
    with `lars_jobs` or FSEVAL_MCFS_LARS_JOBS.
    """
    env = os.environ.get("FSEVAL_MCFS_LARS_JOBS")
    explicit = False
    if env not in (None, ""):
        requested = int(env)
        explicit = True
    elif "lars_jobs" in params:
        requested = int(params["lars_jobs"])
        explicit = True
    else:
        requested = int(highdim_cfg.get("mcfs_lars_jobs", 4))
    if not explicit:
        # Default budget is shared across method-level worker processes; explicit
        # method params/env are treated as the caller's final choice.
        pipeline_jobs = max(1, int(highdim_cfg.get("_pipeline_jobs", 1)))
        requested = max(1, requested // pipeline_jobs)
    if p < 1000 or n < 200:
        return 1
    return max(1, min(int(n_dims), requested))


def _centered_gram_residual(Xs, yks):
    """Residual ||yc - Xc a||_F through the normal equations.

    One GEMM for C = Xc^T Xc, one factorisation, one solve for the 5 spectral
    targets: the same least-squares functional as the SVD path in
    `mcfs_residual`, with a much smaller constant at large k.  Positive
    definite Gram matrices take the plain Cholesky route (value identical to
    the SVD path up to rounding).  Rank deficient ones - the common case for
    TF-IDF subsets - take a pivoted Cholesky whose pivots below the same
    relative scale the SVD `rcond` cutoff would discard are truncated, i.e. the
    residual is taken on the retained column space.  Returns None only when no
    safe factorisation exists, so the caller falls back to `mcfs_residual`.
    """
    Xc = Xs - Xs.mean(axis=0, keepdims=True)
    yc = yks - yks.mean(axis=0, keepdims=True)
    keep = Xc.std(axis=0) > 1e-12
    if keep.sum() < 2:
        return 0.0
    Xc = Xc[:, keep]
    C = Xc.T @ Xc
    b = Xc.T @ yc
    yy = float(np.sum(yc * yc))
    try:
        L = np.linalg.cholesky(C)
    except np.linalg.LinAlgError:
        L = None
    if L is not None:
        d = np.diag(L)
        if d.min() > 1e-10 * d.max():   # cond(C) better than ~1e20
            from scipy.linalg import cho_solve
            w = cho_solve((L, True), b)
            res2 = yy - float(np.sum(b * w))
            return float(np.sqrt(res2)) if res2 > 0.0 else None
    # Rank revealing route: pivot scale of 1e-12 * max variance keeps only
    # directions the SVD rcond cutoff (max(m, n) * eps) would not discard.
    from scipy.linalg.lapack import dpstrf
    from scipy.linalg import solve_triangular
    ref = float(np.max(np.diag(C)))
    if not ref > 0.0:
        return None
    c, piv, rank, info = dpstrf(C, tol=1e-12 * ref)
    if info < 0 or rank < 2:
        return None
    r = int(rank)
    U = np.triu(c[:r, :r])
    p = np.asarray(piv[:r], dtype=np.int64) - 1
    z = solve_triangular(U.T, b[p], lower=True, check_finite=False)
    res2 = yy - float(np.sum(z * z))
    return float(np.sqrt(res2)) if res2 > 0.0 else None


class McfsSelector(BaseSelector):
    name = "mcfs"
    display_name = "MCFS"
    mode = "ranking"
    # The criterion below is the spectral-regression RESIDUAL ||Y - X a||:
    # smaller is better.  The ranking itself comes from multi_cluster_fs and
    # does not use this flag, so setting it only fixes the CAC sign (d_f = -1).
    descending = False
    # Builds a sample x sample kNN graph: reads the unified row cap highdim.max_rows_nn.
    uses_nn_rows = True

    def _compute_ranking(self) -> np.ndarray:
        X = self._X
        n, p = X.shape
        limit = int((self._highdim or {}).get("max_rows_nn", 5000))   # unified n x n row cap
        seed = int(self._highdim.get("sample_seed", 42))
        Xg = (X[highdim.subsample_rows(n, limit, seed)]
              if limit is not None and n > limit else X)
        # multi_cluster_fs graph/LARS expect dense input; sparse matrices raise
        # "sparse matrix is not square" in kneighbors_graph/_Eigenmap.
        Xg = Xg.toarray() if hasattr(Xg, "toarray") else np.asarray(Xg, dtype=float)
        # The LARS path must cover the largest k; otherwise features beyond it get zero
        # scores and rank arbitrarily.
        cap = int(min(p, max(256, int(self._max_k or 0))))
        dims = (self._num_clusters if self._task == "clustering" else 5)
        lars_jobs = _effective_lars_jobs(self._highdim, self.params, n, p, dims)
        if self._task == "clustering":
            return np.asarray(multi_cluster_fs(
                Xg, laplacian_reduction_dim=self._num_clusters, lars_cap=cap,
                lars_jobs=lars_jobs))
        return np.asarray(multi_cluster_fs(Xg, lars_cap=cap, lars_jobs=lars_jobs))

    def criterion(self, stats, X_metric, y_metric, X_org, selected) -> float:
        """MCFS spectral-regression residual ||Y - X a|| on the selected subset."""
        sel = np.asarray(selected)
        Xs = highdim.dense_cols(X_metric, sel)
        fast = _centered_gram_residual(Xs, stats.mcfs["yks"])
        if fast is not None:
            return fast
        return mcfs_residual(Xs, stats.mcfs["yks"])
