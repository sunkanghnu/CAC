"""NDFS (Nonnegative Discriminative Feature Selection, Li et al., AAAI 2012): unsupervised spectral ranking."""
from __future__ import annotations

import numpy as np

from .base import BaseSelector
from .. import highdim
from ..logging_utils import get_logger

log = get_logger()


def _cosine_knn_graph(X: np.ndarray, k: int = 5, block: int = 1024):
    """Equivalent of skfeature construct_W (cosine kNN, k=5, binary weights); normalizes X in place."""
    import scipy.sparse as sp

    n = X.shape[0]
    nrm = np.sqrt((X * X).sum(axis=1, keepdims=True))
    X /= np.maximum(nrm, 1e-12)                  # in-place L2 normalization, as in construct_W
    rows, cols = [], []
    for s in range(0, n, block):
        e = min(s + block, n)
        S = X[s:e] @ X.T
        idx = np.argsort(-S, axis=1)[:, :k + 1]
        rows.append(np.repeat(np.arange(s, e), k + 1))
        cols.append(idx.ravel())
    r = np.concatenate(rows)
    c = np.concatenate(cols)
    W = sp.coo_matrix((np.ones(r.size, dtype=float), (r, c)), shape=(n, n)).tocsr()
    W.data[:] = 1.0
    return W.maximum(W.T)


def _ndfs_fast(X: np.ndarray, n_clusters: int, alpha: float, beta: float,
               gamma: float, max_iter: int = 60, seed: int = 42,
               tol: float = 1e-5) -> np.ndarray:
    """Core NDFS joint-optimization loop (L = D - W); returns the weight matrix."""
    from scipy.linalg import cho_factor, cho_solve
    from sklearn.cluster import KMeans

    # Copy explicitly: graph construction normalizes X in place and would corrupt shared inputs.
    X = np.array(X, dtype=float, copy=True)
    n_samples, n_features = X.shape

    # sparse cosine-kNN affinity (k=5, binary); L@F needs only SpMV
    W = _cosine_knn_graph(X)
    deg = np.asarray(W.sum(axis=1)).ravel()          # diagonal of D; L = D - W

    def lap_mul(F: np.ndarray) -> np.ndarray:
        """Compute L F as D*F - W@F without forming dense n x n matrices."""
        return deg[:, None] * F - W @ F

    # pseudo-label init: k-means one-hot -> F = Y*sqrt(inv(Y^T Y))
    km = KMeans(n_clusters=n_clusters, init="k-means++", n_init=1,
                max_iter=100, random_state=int(seed)).fit(X)
    Y = np.zeros((n_samples, n_clusters))
    Y[np.arange(n_samples), km.labels_] = 1.0
    F = Y @ np.sqrt(np.linalg.inv(Y.T @ Y))
    eye_c = np.identity(n_clusters)

    # A = X^T X + diag(beta*0.5/||w_i||_2 + eps): direct p x p inverse if p <= n, else Woodbury
    woodbury = n_features > n_samples
    XtX = None if woodbury else X.T @ X        # Gram computed once; only the diagonal changes per round
    dvec = np.ones(n_features)
    obj_prev = None
    for _ in range(max_iter):
        diag = beta * dvec + 1e-6                      # diagonal increment of A
        dinv = 1.0 / diag                              # D⁻¹
        G = X.T @ F                                    # p×c
        if not woodbury:
            # A is SPD: solve Wm = A^{-1}G via Cholesky (no explicit inverse)
            cf = cho_factor(XtX + np.diag(diag), lower=True, check_finite=False)
            Wm = cho_solve(cf, G, check_finite=False)  # A⁻¹XᵀF
        else:
            # A⁻¹ = D⁻¹ − D⁻¹Xᵀ(I+Z)⁻¹XD⁻¹, Z = XD⁻¹Xᵀ
            Yd = X * dinv                              # X D⁻¹, (n,p)
            Z = Yd @ X.T                               # (n,n)
            cf = cho_factor(np.identity(n_samples) + Z, lower=True, check_finite=False)
            P1 = dinv[:, None] * G                     # D⁻¹G
            Y2 = cho_solve(cf, X @ P1, check_finite=False)
            Wm = P1 - Yd.T @ Y2                        # A⁻¹G
        quad = float(np.sum(G * Wm))                   # Tr(GᵀA⁻¹G)
        LF = lap_mul(F)                                # single SpMV shared by MF and the objective
        # objective uses the trace identity for Tr(F^T M F) with this round's (F, A)
        obj = (float(np.sum(F * LF)) + alpha * (float(np.sum(F * F)) - quad)
               + gamma / 4 * np.linalg.norm(F.T @ F - eye_c, "fro") ** 2)
        if obj_prev is not None and abs(obj - obj_prev) <= tol * max(abs(obj), 1.0):
            break
        obj_prev = obj
        MF = LF + alpha * F - alpha * (X @ Wm)          # = M F
        denominator = MF + gamma * (F @ (F.T @ F))
        den = denominator.copy()
        small = np.abs(den) < 1e-12
        den[small] = 1e-12
        F = F * np.divide(gamma * F, den)
        F = F @ np.diag(np.sqrt(np.diag(1.0 / (F.T @ F + 1e-16))))
        row_norm = np.sqrt((Wm * Wm).sum(1))
        row_norm[row_norm < 1e-16] = 1e-16
        dvec = 0.5 / row_norm
    return Wm


class NdfsSelector(BaseSelector):
    name = "ndfs"
    display_name = "NDFS"
    mode = "ranking"
    requires_y = False

    # Large-scale policy: cap iterations only when the problem is genuinely
    # high-dimensional / high-subset, and cap criterion rows only there.
    auto_min_features = 1000
    auto_ranking_max_iter = 30
    auto_criterion_min_dim = 800
    auto_criterion_max_iter = 20
    # Builds a sample x sample kNN graph on both sides: reads the unified row cap
    # highdim.max_rows_nn (was: auto_criterion_rows = 2000 on the criterion side).
    uses_nn_rows = True
    auto_criterion_min_dim_jobs = 400

    def _row_sample(self, n):
        """Row indices of the unified n x n cap, or None when every row is kept."""
        return highdim.subsample_rows(
            n, int((self._highdim or {}).get("max_rows_nn", 5000)), self._sample_seed)

    def __init__(self, params=None):
        super().__init__(params)
        self._alpha = float(self.params.get("alpha", 1.0))
        self._beta = float(self.params.get("beta", 1.0))
        self._gamma = float(self.params.get("gamma", 1e8))
        # fixed seed for the per-round p x p solve
        self._sample_seed = int(self.params.get("sample_seed", 42))
        self._W = None

    def _compute_ranking(self) -> np.ndarray:
        X = self._X
        n, p = X.shape
        import scipy.sparse as sp
        Xs = X.toarray() if sp.issparse(X) else np.asarray(X, dtype=float)
        ridx = self._row_sample(n)          # unified n x n row cap
        if ridx is not None:
            Xs = Xs[ridx]
        k = int(self._num_clusters) if self._task == "clustering" else 2
        max_iter = self.params.get("ranking_max_iter")
        if max_iter is None:
            max_iter = (self.auto_ranking_max_iter
                        if p >= self.auto_min_features else 60)
        try:
            Wmat = _ndfs_fast(Xs, k, self._alpha, self._beta, self._gamma,
                              seed=self._sample_seed,
                              max_iter=int(max_iter))
            self._W = Wmat
            self._W_scores = np.linalg.norm(Wmat, axis=1)
            from skfeature.function.sparse_learning_based import NDFS
            order = np.asarray(NDFS.feature_ranking(Wmat), dtype=int)
        except Exception as e:  # noqa: BLE001
            log.warning("NDFS failed (%s); fallback to variance ranking", e)
            from ._legacy_metrics import variance_score
            order = np.argsort(variance_score(X))[::-1]
            self._W = None
            self._W_scores = None
            return order
        rest = [i for i in range(p) if i not in set(order.tolist())]
        return np.asarray(list(order) + rest, dtype=int)

    def criterion(self, stats, X_metric, y_metric, X_org, selected) -> float:
        """Rerun NDFS on the subset; criterion is the sum of weight row norms."""
        from .. import highdim
        sel = np.asarray(selected, dtype=int).ravel()
        if sel.size < 2:
            return 0.0
        X = self._criterion_rows(X_metric)
        Xs = highdim.dense_cols(X, sel)   # densify sparse input
        if Xs.shape[0] < 3:
            return 0.0
        key = tuple(np.sort(sel).tolist())
        if not hasattr(self, "_crit_cache"):
            self._crit_cache = {}
        if key in self._crit_cache:
            return self._crit_cache[key]
        k = int(self._num_clusters) if self._task == "clustering" else 2
        max_iter = self.params.get("criterion_max_iter")
        if max_iter is None:
            max_iter = (self.auto_criterion_max_iter
                        if sel.size >= self.auto_criterion_min_dim else 60)
        try:
            Wmat = _ndfs_fast(Xs, k, self._alpha, self._beta, self._gamma,
                              seed=self._sample_seed,
                              max_iter=int(max_iter))
            res = float(np.sum(np.linalg.norm(Wmat, axis=1)))
        except Exception as e:  # noqa: BLE001
            log.warning("NDFS criterion failed (%s); return 0", e)
            res = 0.0
        self._crit_cache[key] = res
        return res

    def _criterion_rows(self, X_metric):
        """Shared row subsample for the q-subset criterion column (unified n x n row cap)."""
        max_n_cfg = self.params.get("max_samples_criterion")
        max_n = int(max_n_cfg) if max_n_cfg is not None else int(
            (self._highdim or {}).get("max_rows_nn", 5000))
        if X_metric.shape[0] <= max_n:
            return X_metric
        key = (X_metric.shape, max_n)
        if getattr(self, "_crit_row_key", None) == key:
            return self._crit_rows
        rng = np.random.default_rng(self._sample_seed)
        ridx = np.sort(rng.choice(X_metric.shape[0], max_n, replace=False))
        self._crit_rows = X_metric[ridx]
        self._crit_row_key = key
        return self._crit_rows

    def criterion_column(self, stats, X_metric, y_metric, X_org, subsets) -> np.ndarray:
        """Batch criterion: shared row sample, parallel over independent subsets."""
        subsets = np.asarray(subsets)
        if subsets.ndim == 1:
            subsets = subsets[None, :]
        q = subsets.shape[0]
        if q == 0:
            return np.zeros(0, dtype=float)
        jobs_cfg = self.params.get("criterion_jobs")
        if jobs_cfg is None:
            p = int(X_metric.shape[1])
            dmax = int(subsets.shape[1]) if subsets.ndim > 1 else 0
            jobs = (2 if q >= 4 and dmax >= self.auto_criterion_min_dim_jobs
                    and p >= self.auto_min_features else 1)
        else:
            jobs = int(jobs_cfg or 1)
        jobs = max(1, min(jobs, 4))

        def _one(i):
            return self.criterion(stats, X_metric, y_metric, X_org, subsets[i])

        if jobs > 1 and q > 1:
            from joblib import Parallel, delayed
            vals = Parallel(n_jobs=jobs, prefer="threads")(
                delayed(_one)(i) for i in range(q))
        else:
            vals = [_one(i) for i in range(q)]
        return np.asarray(vals, dtype=float)
