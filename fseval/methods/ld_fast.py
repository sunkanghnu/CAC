"""Determinant-based backward elimination for tiny-n / screened Linear Dependency.

The paper's objective is ``max det(Corr(S))``.  For a correlation matrix ``R``
the matrix-determinant lemma gives

    det(R_{-j}) = det(R) * (R^{-1})_{jj}

so deleting the feature with the largest inverse diagonal leaves the largest
determinant.  A rank-one update of the inverse (Sherman-Morrison) costs
``O(K^2)`` per deletion, reducing a 1000-candidate run from minutes to seconds.
The routine is unsupervised and operates on the candidate set already produced
by the dataset-level screening layer; it never reads labels.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg.blas import dger

from ..logging_utils import get_logger

log = get_logger()


def correlation_matrix(X) -> np.ndarray:
    """Correlation matrix of a dense or sparse candidate matrix (zero-variance safe)."""
    X = X.toarray() if hasattr(X, "toarray") else np.asarray(X, dtype=np.float64)
    X = X - X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    X = X / sd
    R = (X.T @ X) / max(X.shape[0] - 1, 1)
    np.fill_diagonal(R, 1.0)
    return R


class DeterminantEliminator:
    """Exact determinant backward elimination on the (screened) candidate set."""

    def __init__(self, X, ridge: float = 1e-6, rebuild_every: int = 200):
        self.R = correlation_matrix(X)
        self.K = int(self.R.shape[0])
        self.ridge = float(ridge)
        self.rebuild_every = max(int(rebuild_every), 0)
        self.order: list[int] = []
        self._alive = np.ones(self.K, dtype=bool)
        self._inv = self._inverse()
        self.n_rebuild = 0

    def _inverse(self) -> np.ndarray:
        R = self.R
        lam = self.ridge * max(float(np.trace(R)) / max(self.K, 1), 1e-12)
        A = R + lam * np.eye(self.K)
        try:
            inv = np.linalg.inv(A)
        except np.linalg.LinAlgError:
            inv = np.linalg.pinv(A)
        return np.ascontiguousarray((inv + inv.T) * 0.5)

    def _rebuild(self) -> None:
        S = np.flatnonzero(self._alive)
        if S.size == 0:
            return
        lam = self.ridge * max(float(np.trace(self.R)) / max(self.K, 1), 1e-12)
        A = self.R[np.ix_(S, S)] + lam * np.eye(S.size)
        inv = np.zeros_like(self._inv)
        inv[np.ix_(S, S)] = np.linalg.inv(A)
        self._inv = np.ascontiguousarray((inv + inv.T) * 0.5)
        self.n_rebuild += 1

    def _step(self) -> int:
        d = np.diag(self._inv).copy()
        d[~self._alive] = -np.inf
        j = int(np.argmax(d))
        den = float(d[j])
        if not np.isfinite(den) or den <= 0.0:
            # Numerical breakdown: rebuild once, then take the smallest positive diagonal.
            self._rebuild()
            d = np.diag(self._inv).copy()
            d[~self._alive] = np.inf
            j = int(np.argmin(d))
            den = float(d[j])
            if den <= 0.0:
                raise FloatingPointError("determinant inverse lost positive definiteness")
        self._alive[j] = False
        self.order.append(j)
        v = np.ascontiguousarray(self._inv[:, j])
        # Sherman-Morrison: inverse of the leading block after deleting j.
        self._inv = dger(-1.0 / den, v, v, a=self._inv, overwrite_a=1)
        self._inv[j, :] = 0.0
        self._inv[:, j] = 0.0
        return j

    def keep(self, k: int) -> np.ndarray:
        """Keep ``k`` local candidates, ascending; deletion order is extended lazily."""
        k = int(min(max(k, 1), self.K))
        need = self.K - k
        while len(self.order) < need:
            self._step()
            if self.rebuild_every and len(self.order) % self.rebuild_every == 0:
                self._rebuild()
        removed = np.zeros(self.K, dtype=bool)
        removed[np.asarray(self.order[:need], dtype=int)] = True
        return np.flatnonzero(~removed)
