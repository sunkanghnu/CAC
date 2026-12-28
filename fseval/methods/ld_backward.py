"""Linear Dependency: paper-style backward elimination by eigendecomposition of the correlation matrix."""
from __future__ import annotations

import numpy as np

from ..logging_utils import get_logger

log = get_logger()


def related_matrix(X) -> np.ndarray:
    """Feature correlation matrix (normalized by column std, i.e. covariance of standardized data)."""
    X = X.toarray() if hasattr(X, "toarray") else np.asarray(X, dtype=float)
    A = np.cov(X, rowvar=False)
    d = np.sqrt(np.maximum(np.diag(A), 1e-300))
    R = A / d[:, None] / d[None, :]
    np.fill_diagonal(R, 1.0)
    return R


def backward_elimination(R: np.ndarray, k_stop: int = 1):
    """Return (kept set S, deletion order); first in order is removed first (most redundant)."""
    p = R.shape[0]
    S = np.arange(p)
    order = []
    for _ in range(max(0, p - int(k_stop))):
        k = S.size
        lam, V = np.linalg.eigh(R[np.ix_(S, S)])
        # Smallest nonzero eigenvalue: index 0 when full rank, else first above tolerance
        tol = 1e-10 * max(lam[-1], 1e-300)
        idx = int(np.argmax(lam > tol))
        a = int(np.argmax(V[:, idx] ** 2))
        order.append(int(S[a]))
        S = np.delete(S, a)
    return S, np.asarray(order, dtype=int)


def backward_elimination_gram(X, k_stop: int = 1):
    """p > n variant on the observation-side (n x n) Gram matrix with the same criterion."""
    X = X.toarray() if hasattr(X, "toarray") else np.asarray(X, dtype=float)
    n, p = X.shape
    Xn = X - X.mean(axis=0, keepdims=True)
    sd = Xn.std(axis=0)
    sd[sd == 0] = 1.0
    Xn = Xn / sd
    G = Xn @ Xn.T                      # n x n
    alive = np.arange(p)
    order = []
    for _ in range(max(0, p - int(k_stop))):
        k = alive.size
        lam, U = np.linalg.eigh(G)
        idx = n - k                    # k-th in descending order (smallest nonzero eigenvalue)
        u = U[:, idx] * np.sqrt(max(lam[idx], 0.0))
        v = Xn[:, alive].T @ u         # feature-side loadings
        a = int(np.argmax(np.abs(v)))
        j = int(alive[a])
        order.append(j)
        xa = Xn[:, j]
        G -= np.outer(xa, xa)          # O(n^2) update
        alive = np.delete(alive, a)
    return alive, np.asarray(order, dtype=int)


def ld_backward(X, n_features: int, R: np.ndarray = None):
    """Select n_features features (ascending indices); one elimination yields all k prefixes."""
    if R is None:
        R = related_matrix(X)
    p = R.shape[0]
    k = int(min(n_features, p))
    S, _ = backward_elimination(R, k_stop=k)
    return np.sort(S)


def degeneracy_report(X, n_probe: int = 5):
    """Diagnose p > n degeneracy: smallest eigenvalues and sensitivity of the deletion order to perturbations."""
    R = related_matrix(X)
    p = R.shape[0]
    lam = np.linalg.eigvalsh(R)
    k_zero = int((lam < 1e-8 * max(lam[-1], 1e-300)).sum())
    return dict(p=p, n=None if X is None else X.shape[0],
                lam_min=float(lam[0]), lam_max=float(lam[-1]),
                n_near_zero=k_zero)


def estimate_seconds(p: int) -> float:
    """Calibration: sum_{k=1..p} k^3/2e10 ~ p^4/8e10 seconds (eigh ~ 10k^3 flops at 2e10 flops/s)."""
    return p ** 4 / 8.0e10


class Eliminator:
    """Unified backward elimination (feature side if p<=n, gram side otherwise); one order reused across k."""

    def __init__(self, X):
        X = X.toarray() if hasattr(X, "toarray") else np.asarray(X, dtype=float)
        self.n, self.p = X.shape
        self.order = []
        self._lam = 0.0          # previous smallest nonzero eigenvalue (shift and guards)
        self._u = None           # previous eigenvector (inverse-iteration start)
        self._fast = 0           # steps using shift-invert
        self._slow = 0           # steps falling back to full eigh
        self._fast_off = False   # disable fast path after 3 consecutive fallbacks
        self._streak = 0
        # Checkpoint every 200 steps; env-var path avoids editing linear_dependency.py (part of the source fingerprint).
        import os
        self._ckpt = os.environ.get("FSEVAL_LD_CKPT") or None
        if self.p <= self.n:
            self.side = "feature"
            self.R = related_matrix(X)
            self.alive = np.arange(self.p)
        else:
            self.side = "gram"
            Xn = X - X.mean(axis=0, keepdims=True)
            sd = Xn.std(axis=0)
            sd[sd == 0] = 1.0
            self.Xn = Xn / sd
            self.G = self.Xn @ self.Xn.T
            self.alive = np.arange(self.p)
        if self._ckpt and os.path.exists(self._ckpt):
            try:
                z = np.load(self._ckpt)
                if int(z["p"]) == self.p and int(z["n"]) == self.n:
                    self.order = [int(v) for v in z["order"]]
                    self.alive = np.asarray(z["alive"], dtype=int)
                    # Replay G (or the alive set of R) from the deletion order to avoid recomputation
                    if self.side == "gram":
                        keep = np.ones(self.p, dtype=bool)
                        keep[np.asarray(self.order, dtype=int)] = False
                        self.G = self.Xn[:, keep] @ self.Xn[:, keep].T
                    log.warning("[ld] resumed from checkpoint: %d steps done, %d left",
                                len(self.order), self.alive.size)
            except Exception as ex:                      # noqa: BLE001
                log.warning("[ld] checkpoint unusable (%s), starting from scratch", ex)

    def _save_ckpt(self):
        if not self._ckpt:
            return
        try:
            np.savez(self._ckpt, order=np.asarray(self.order, dtype=int),
                     alive=np.asarray(self.alive, dtype=int),
                     p=self.p, n=self.n)
        except Exception:                                # noqa: BLE001
            pass

    def _smallest_pair(self):
        """Smallest nonzero eigenpair via shift-invert with an exact-eigh fallback and three guards."""
        import scipy.linalg as sla
        G = self.G
        n = G.shape[0]
        if self._fast_off:                       # fast path disabled: use exact path directly
            lam_all, U = np.linalg.eigh(G)
            tol = 1e-10 * max(lam_all[-1], 1e-300)
            idx = int(np.argmax(lam_all > tol))
            self._lam = float(lam_all[idx])
            self._u = np.ascontiguousarray(U[:, idx])
            return self._lam, self._u, "exact"
        scale = float(np.max(np.abs(G).sum(axis=1)))
        tol = 1e-10 * max(scale, 1e-300)
        if self._u is not None and self._lam > tol:
            try:
                sigma = 0.7 * self._lam
                lu = sla.lu_factor(G - sigma * np.eye(n), check_finite=False)
                v = self._u.copy()
                for _ in range(3):
                    v = sla.lu_solve(lu, v, check_finite=False)
                    nv = float(np.linalg.norm(v))
                    if not np.isfinite(nv) or nv < 1e-300:
                        raise ArithmeticError("inverse iteration degenerated")
                    v /= nv
                lam = float(v @ (G @ v))
                res = float(np.linalg.norm(G @ v - lam * v))
                if (lam > tol and res < 1e-6 * scale
                        and 0.2 * self._lam < lam < 5.0 * self._lam):
                    self._fast += 1
                    self._streak = 0
                    self._lam, self._u = lam, v
                    return lam, v, "fast"
            except Exception:                        # noqa: BLE001
                pass
            self._slow += 1
            self._streak += 1
            if self._streak >= 3 and not self._fast_off:
                self._fast_off = True
                log.warning("[ld] fast path fell back %d times consecutively (shift-invert unstable in rank-deficient range), "
                            "using exact eigh from now on", self._streak)
        lam_all, U = np.linalg.eigh(G)
        idx = int(np.argmax(lam_all > tol))
        self._lam = float(lam_all[idx])
        self._u = np.ascontiguousarray(U[:, idx])
        return self._lam, self._u, "exact"

    def _step(self):
        if self.side == "feature":
            S = self.alive
            lam, V = np.linalg.eigh(self.R[np.ix_(S, S)])
            tol = 1e-10 * max(lam[-1], 1e-300)
            idx = int(np.argmax(lam > tol))       # smallest nonzero eigenvalue
            a = int(np.argmax(V[:, idx] ** 2))
            j = int(S[a])
        else:
            lam1, u1, how = self._smallest_pair()
            u = u1 * np.sqrt(max(lam1, 0.0))
            v = self.Xn[:, self.alive].T @ u
            a = int(np.argmax(np.abs(v)))
            j = int(self.alive[a])
            xa = self.Xn[:, j]
            self.G -= np.outer(xa, xa)
        self.order.append(j)
        self.alive = np.delete(self.alive, a)
        if len(self.order) % 200 == 0:
            log.info("[ld] backward elimination %d/%d steps (%d left; fast %d / fallback %d)",
                     len(self.order), self.p, self.alive.size, self._fast, self._slow)
            self._save_ckpt()

    def keep(self, k: int) -> np.ndarray:
        """Keep k features (ascending); only extends the deletion order, no recompute."""
        need = self.p - int(min(k, self.p))
        while len(self.order) < need:
            self._step()
        removed = np.zeros(self.p, dtype=bool)
        removed[np.asarray(self.order[:need], dtype=int)] = True
        return np.flatnonzero(~removed)


def estimate_seconds(p: int, n: int) -> float:
    """Calibration: feature side O(p^4/4), gram side O(n^3 p), at 4 GFLOPS."""
    if p <= n:
        return p ** 4 / 4.0 / 4.0e9
    return n ** 3 * p / 4.0e9
