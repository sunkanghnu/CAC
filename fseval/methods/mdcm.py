"""MDCM feature selection (search, maximize determinant of the selected covariance submatrix)."""
from __future__ import annotations

import numpy as np

from .base import BaseSelector
from ._legacy_metrics import max_determinant_of_covmatrix_and_linear_dependency
from ._legacy_selectors import mdcm_fs


def _use_fast_det(p: int, n: int, params: dict) -> bool:
    """Use the correlation/block-inverse greedy when it is both safe and useful.

    ``FSEVAL_MDCM_FAST`` keeps an explicit override: "1" forces the fast path,
    "0" forces the legacy path.  Otherwise the decision is purely dimensional:
    p must be large enough to amortise the p x p correlation matrix, n must be
    large enough that the baseline's per-step p x n products dominate, and the
    p x p float32 matrix must fit the memory budget.
    """
    import os
    env = os.environ.get("FSEVAL_MDCM_FAST", "auto").strip().lower()
    if env == "1":
        return True
    if env == "0":
        return False
    min_features = int(params.get("mdcm_fast_min_features", 2000))
    min_samples = int(params.get("mdcm_fast_min_samples", 1000))
    max_mb = float(params.get("mdcm_fast_max_matrix_mb", 2048))
    matrix_mb = (float(p) * float(p) * 4.0) / 1e6
    return p >= min_features and n >= min_samples and matrix_mb <= max_mb


class MdcmSelector(BaseSelector):
    name = "mdcm"
    display_name = "MDCM"
    mode = "search"
    input = "raw"            # covariance determinant is scale-dependent by definition
    # Pure forward greedy: the Schur criterion at step s depends only on S, not on k,
    # so each k result is a prefix of the largest-k path (verified on sonar, spambase),
    # and the pipeline computes only the largest k, taking prefixes for the rest.
    nestable_path = True

    def _search(self, n_features: int) -> np.ndarray:
        X = self._X
        p = X.shape[1]
        n = X.shape[0]
        k = int(min(n_features, max(1, (self._max_k or p - 1)), p - 1))
        if _use_fast_det(p, n, self.params):
            from .mdcm_fast import CorrelationGreedy
            if getattr(self, "_fast_det", None) is None:
                self._fast_det = CorrelationGreedy(
                    X, ridge=float(self.params.get("mdcm_ridge", 1e-2)),
                    rebuild_every=int(self.params.get("mdcm_rebuild_every", 10)))
            return self._fast_det.keep(k)
        # Always use forward greedy on all features, with no k cap.
        # The old swap implementation (mdcm_fs) needs a p x p covariance and O(k^3) SVD,
        # slower for small p (sonar p=60, k=20: 6.0 s vs <0.01 s greedy).
        return _mdcm_greedy(X, k)

    def resume_search(self, n_features: int, init) -> np.ndarray:
        """Resume the greedy search from a cached prefix (see mdcm_greedy_resume at module end)."""
        X = self._X
        p = X.shape[1]
        n = X.shape[0]
        k = int(min(n_features, max(1, (self._max_k or p - 1)), p - 1))
        if _use_fast_det(p, n, self.params):
            from .mdcm_fast import CorrelationGreedy
            if getattr(self, "_fast_det", None) is None:
                self._fast_det = CorrelationGreedy(
                    X, ridge=float(self.params.get("mdcm_ridge", 1e-2)),
                    rebuild_every=int(self.params.get("mdcm_rebuild_every", 10)))
            return self._fast_det.keep(k, init=init)
        return mdcm_greedy_resume(X, k, init)

    def criterion(self, stats, X_metric, y_metric, X_org, selected) -> float:
        sel = np.asarray(selected)
        # Numerical stabilization: det = prod(sigma) underflows to 0 for large subsets / few samples
        # (e.g. Arcene test n=100 rank-deficient; Newsgroups float underflow), collapsing a column
        # to constant 0 (undefined CAC rank correlation). Use log-determinant (sum of log singular values):
        # a strictly monotone transform that preserves subset order and CAC rank correlation.
        import scipy.sparse as sp
        Xs = X_metric[:, sel]
        if sp.issparse(Xs):
            Xs = np.asarray(Xs.toarray(), dtype=np.float64)
        if getattr(self, "_criterion_gate", False):
            return self._logdet_approx(np.asarray(Xs, dtype=np.float64))
        # MDCM is defined on the covariance determinant of the original scale.
        # Recompute from the supplied metric matrix; do not reuse the shared
        # covariance component, which is built from the standardized matrix.
        cov = np.cov(np.asarray(Xs, dtype=np.float64), rowvar=False)
        # log-determinant via LU is much cheaper than a full SVD and is the
        # same functional for a symmetric positive-definite covariance.
        import scipy.linalg as sla
        sign, logdet = np.linalg.slogdet(np.asarray(cov, dtype=np.float64))
        if sign > 0 and np.isfinite(logdet):
            return float(logdet)
        eig = np.linalg.eigvalsh(np.asarray(cov, dtype=np.float64))
        pos = eig[eig > 0]
        if pos.size == 0:
            return 0.0
        return float(np.sum(np.log(pos)))

    def set_criterion_gate(self, max_k) -> None:
        # Approximate log-determinant is enabled only for datasets whose largest
        # subset size exceeds 1000 (currently newsgroups20_tfidf only).
        self._criterion_gate = bool(int(max_k) > 1000)

    def _logdet_approx(self, Xs) -> float:
        # Constant columns have a zero covariance row, i.e. eigenvalue exactly 0,
        # which contributes no log term; dropping them is value-neutral.
        if Xs.shape[1] > 1:
            keep = Xs.max(axis=0) > Xs.min(axis=0)
            if not np.any(keep):
                return 0.0
            if not np.all(keep):
                Xs = Xs[:, keep]
        cov = np.atleast_2d(np.asarray(np.cov(Xs, rowvar=False), dtype=np.float64))
        try:
            L = np.linalg.cholesky(cov)
            return float(2.0 * np.sum(np.log(np.diag(L))))
        except np.linalg.LinAlgError:
            pass
        # Numerically singular spectrum: LDL^T with symmetric pivoting is O(k^3)
        # and yields the determinant as a product over 1x1/2x2 blocks; blocks
        # with non-positive determinant stand for eigenvalues that are zero up to
        # rounding and are dropped, as the dense spectrum sum would do for exact
        # zeros.
        import scipy.linalg as sla
        try:
            _, d, _ = sla.ldl(cov, lower=True, hermitian=True)
        except Exception:
            return self._spectrum_sum(cov)
        total = 0.0
        i = 0
        n = d.shape[0]
        while i < n:
            if i + 1 < n and d[i, i + 1] != 0.0:
                det = d[i, i] * d[i + 1, i + 1] - d[i, i + 1] * d[i + 1, i]
                if det > 0.0:
                    total += float(np.log(det))
                i += 2
            else:
                if d[i, i] > 0.0:
                    total += float(np.log(d[i, i]))
                i += 1
        return float(total)

    def _spectrum_sum(self, cov) -> float:
        eig = np.linalg.eigvalsh(cov)
        pos = eig[eig > 0]
        if pos.size == 0:
            return 0.0
        return float(np.sum(np.log(pos)))


def _mdcm_greedy(X, k: int) -> np.ndarray:
    """Forward greedy maximizing the covariance determinant via Schur complements (no p x p matrix)."""
    Xc = np.asarray(X, dtype=float)
    Xc = Xc - Xc.mean(axis=0, keepdims=True)
    p = Xc.shape[1]
    var = (Xc ** 2).sum(axis=0)          # not divided by (n-1); scale does not affect argmax
    G = np.empty((p, 0), dtype=float)    # G[i, s] = <x_i, x_{S_s}>
    sel, Cinv = [], np.zeros((0, 0))
    for step in range(k):
        if step == 0:
            schur = var.copy()
        else:
            schur = var - np.einsum("ij,ij->i", G, G @ Cinv)
        schur[sel] = -np.inf
        j = int(np.argmax(schur))
        sel.append(j)
        v = max(float(schur[j]), 1e-12)  # numerical guard: increment is 0 when collinear
        s = Xc.T @ Xc[:, j]
        if step == 0:
            Cinv = np.array([[1.0 / max(s[j], 1e-12)]])
        else:
            u = Cinv @ G[j]
            Cinv_new = np.zeros((step + 1, step + 1))
            Cinv_new[:step, :step] = Cinv + np.outer(u, u) / v
            Cinv_new[:step, step] = -u / v
            Cinv_new[step, :step] = -u / v
            Cinv_new[step, step] = 1.0 / v
            Cinv = Cinv_new
        G = np.column_stack([G, s])
    return np.asarray(sel, dtype=int)

def mdcm_greedy_resume(X, k: int, init):
    """Resume forward greedy from a cached smaller-k selection up to k."""
    Xc = np.asarray(X, dtype=float)
    Xc = Xc - Xc.mean(axis=0, keepdims=True)
    p = Xc.shape[1]
    var = (Xc ** 2).sum(axis=0)
    sel = [int(j) for j in np.asarray(init).ravel()][:k]
    t = len(sel)
    if t >= k:
        return np.asarray(sel[:k], dtype=int)
    S = Xc[:, sel]
    G = Xc.T @ S                       # (p, t)
    Cinv = np.linalg.inv(S.T @ S)      # (t, t)
    for step in range(t, k):
        schur = var - np.einsum("ij,ij->i", G, G @ Cinv)
        schur[sel] = -np.inf
        j = int(np.argmax(schur))
        sel.append(j)
        v = max(float(schur[j]), 1e-12)
        s = Xc.T @ Xc[:, j]
        u = Cinv @ G[j]
        Cinv_new = np.zeros((step + 1, step + 1))
        Cinv_new[:step, :step] = Cinv + np.outer(u, u) / v
        Cinv_new[:step, step] = -u / v
        Cinv_new[step, :step] = -u / v
        Cinv_new[step, step] = 1.0 / v
        Cinv = Cinv_new
        G = np.column_stack([G, s])
    return np.asarray(sel, dtype=int)
