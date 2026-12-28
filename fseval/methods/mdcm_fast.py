"""Fast exact MDCM forward greedy on the correlation matrix.

The objective is ``max det(Cov(S))``.  With ``C = diag(sigma) R diag(sigma)``
the determinant increment for candidate ``j`` is

    var_j * (1 - r_Sj^T R_S^{-1} r_Sj)

so a correlation matrix plus the variance vector is enough; no p x p covariance
and no per-candidate Python loop are needed.  The row operator
``W = R[:, S] R_S^{-1}`` is maintained by a block-inverse update, which costs
O(p * |S|) per accepted feature instead of forming ``R[:, S] @ inv(R_S)`` from
scratch.
"""
from __future__ import annotations

import numpy as np

from ..logging_utils import get_logger

log = get_logger()


class CorrelationGreedy:
    def __init__(self, X, ridge: float = 1e-6, rebuild_every: int = 100,
                 dtype=np.float32):
        X = X.toarray() if hasattr(X, "toarray") else np.asarray(X, dtype=np.float64)
        self.n, self.p = X.shape
        mean = X.mean(axis=0, keepdims=True)
        sd = X.std(axis=0, ddof=1)
        sd[sd <= 0] = 1.0
        Xs = (X - mean) / sd
        # Correlation matrix; float32 keeps p=7759 at about 241 MB.
        self.R = np.asarray((Xs.T @ Xs) / max(self.n - 1, 1), dtype=dtype)
        np.fill_diagonal(self.R, 1.0)
        self.var = np.asarray(sd.astype(np.float64) ** 2, dtype=np.float64)
        self.ridge = float(ridge)
        self.rebuild_every = max(int(rebuild_every), 1)
        self.dtype = dtype

        self.sel: list[int] = []
        self.W = np.empty((self.p, 0), dtype=dtype)
        self.RS = np.empty((self.p, 0), dtype=dtype)

    # ------------------------------------------------------------------
    def _rebuild(self) -> None:
        if not self.sel:
            self.W = np.empty((self.p, 0), dtype=self.dtype)
            self.RS = np.empty((self.p, 0), dtype=self.dtype)
            return
        S = np.asarray(self.sel, dtype=int)
        RS = self.R[:, S].astype(np.float64)
        # Near-singular selected blocks make the inverse blow up even with a
        # fixed ridge; raise it only when the reconstructed operator is unsafe.
        for _ in range(6):
            A = RS[S, :] + self.ridge * np.eye(S.size)
            try:
                inv = np.linalg.inv(A)
            except np.linalg.LinAlgError:
                self.ridge *= 10.0
                continue
            inv = (inv + inv.T) * 0.5
            W = np.asarray(RS @ inv, dtype=self.dtype)
            if np.all(np.isfinite(W)) and float(np.max(np.abs(W))) < 1e6:
                self.W = W
                self.RS = np.asarray(RS, dtype=self.dtype)
                return
            self.ridge *= 10.0
        raise FloatingPointError("MDCM correlation rebuild is numerically unstable")

    def _candidate_scores(self) -> np.ndarray:
        if not self.sel:
            return self.var * (1.0 + self.ridge)
        # R_S has diag 1; the ridge term adds (1 + ridge) to every candidate.
        diag_term = 1.0 + self.ridge
        gram = np.einsum("ij,ij->i", self.W.astype(np.float64),
                         self.RS.astype(np.float64))
        return self.var * (diag_term - gram)

    def _add(self, j: int, scores: np.ndarray) -> None:
        if not self.sel:
            self.sel.append(int(j))
            self._rebuild()
            return
        S = np.asarray(self.sel, dtype=int)
        # Keep the incremental operator bounded; a near-collinear candidate
        # makes the rank-one update divide by a tiny pivot.
        if self.W.size and float(np.max(np.abs(self.W))) > 1e6:
            self._rebuild()
        # a = R_S^{-1} r_Sj is exactly the j-th row of W.
        a = self.W[j, :].astype(np.float64)
        v = 1.0 + self.ridge - float(np.dot(a, self.R[j, S].astype(np.float64)))
        if not np.isfinite(v) or v <= 0.0:
            self._rebuild()
            a = self.W[j, :].astype(np.float64)
            v = 1.0 + self.ridge - float(np.dot(a, self.R[j, S].astype(np.float64)))
        if not np.isfinite(v) or v <= 1e-8:
            # Skip the rank-one division and rebuild from the regularised
            # inverse; the candidate remains the best available increment.
            self.sel.append(int(j))
            self._rebuild()
            return
        c = self.R[:, j].astype(np.float64)
        Wa = self.W.astype(np.float64) @ a
        W_new = np.empty((self.p, S.size + 1), dtype=np.float64)
        W_new[:, :S.size] = self.W + np.outer(Wa - c, a) / v
        W_new[:, S.size] = (c - Wa) / v
        self.W = np.asarray(W_new, dtype=self.dtype)
        self.RS = np.asarray(np.column_stack([self.RS, c]), dtype=self.dtype)
        self.sel.append(int(j))
        if len(self.sel) % self.rebuild_every == 0:
            self._rebuild()

    def keep(self, k: int, init=None) -> np.ndarray:
        k = int(min(max(k, 1), self.p - 1))
        if init is not None:
            self.sel = [int(x) for x in np.asarray(init).ravel()][:k]
            self._rebuild()
        elif not self.sel:
            self._rebuild()
        while len(self.sel) < k:
            scores = self._candidate_scores()
            if self.sel:
                scores[np.asarray(self.sel, dtype=int)] = -np.inf
            j = int(np.argmax(scores))
            if not np.isfinite(scores[j]):
                raise FloatingPointError("MDCM candidate score is not finite")
            self._add(j, scores)
        return np.asarray(self.sel[:k], dtype=int)


def mdcm_correlation_greedy(X, k: int, ridge: float = 1e-2,
                            rebuild_every: int = 10, init=None) -> np.ndarray:
    return CorrelationGreedy(X, ridge=ridge, rebuild_every=rebuild_every).keep(k, init=init)
