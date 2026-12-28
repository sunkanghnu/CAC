"""Fast ng20 criterion-side computation (dataset-level approximation, no method-source changes)."""
from __future__ import annotations

import os

import numpy as np

SEED = 42
N_SAMPLE = 500
AE_EPOCHS = 20
FAST_METHODS = ("rspca", "ndfs", "concrete_ae")

_WORKER_X = None
_WORKER_PATH = None


def sample_rows(n, n_sample: int = N_SAMPLE, seed: int = SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(int(n), min(int(n_sample), int(n)), replace=False))


def prepare_X(X_metric, cache_root: str):
    """Densify X_test into a float32 memmap, returning (path, shape); reuse if valid."""
    import scipy.sparse as sp

    n, p = int(X_metric.shape[0]), int(X_metric.shape[1])
    path = os.path.join(cache_root, "_ng20_Xtest_f32.mmap")
    need = n * p * 4
    if os.path.exists(path) and os.path.getsize(path) == need:
        return path, (n, p)
    mm = np.memmap(path, dtype=np.float32, mode="w+", shape=(n, p))
    for s in range(0, n, 256):
        e = min(s + 256, n)
        blk = X_metric[s:e]
        mm[s:e] = (blk.toarray() if sp.issparse(blk)
                   else np.asarray(blk)).astype(np.float32)
    mm.flush()
    del mm
    return path, (n, p)


def _xview(path, shape):
    global _WORKER_X, _WORKER_PATH
    if _WORKER_X is None or _WORKER_PATH != path:
        _WORKER_X = np.memmap(path, dtype=np.float32, mode="r", shape=tuple(shape))
        _WORKER_PATH = path
    return _WORKER_X


def subset_matrix(path, shape, rows, cols) -> np.ndarray:
    """Dense float64 (rows, S) sub-block via one fancy index, without touching full p."""
    X = _xview(path, shape)
    return np.asarray(X[np.ix_(rows, np.asarray(cols, dtype=int))], dtype=float)


# ----------------------------------------------------------------------
# RSPCA: same formulation as _rs_pca_value, with optional randomized SVD for top-m eigendecomposition
# ----------------------------------------------------------------------
def _top_eig(X, df, xd, m, spectral: str = "eigsh"):
    """Top m orthonormal eigenvectors of the weighted centered covariance matrix Q."""
    from scipy.linalg import eigh

    d = X.shape[0]
    m = int(min(m, d - 1))
    xd0 = np.asarray(xd).ravel()
    s = float(df.sum())
    if m < 1:
        return np.zeros((d, 0))
    if spectral != "eigsh":
        Q = (X * df) @ X.T - np.outer(xd0, xd0) / s
        _, V = eigh(Q, subset_by_index=(d - m, d - 1), driver="evr")
        return V
    try:
        from scipy.sparse.linalg import LinearOperator, eigsh

        def mv(v):
            return X @ (df * (X.T @ v)) - xd0 * (float(xd0 @ v) / s)

        def mm(V):
            return X @ (df[:, None] * (X.T @ V)) - np.outer(xd0, (xd0 @ V) / s)

        op = LinearOperator((d, d), matvec=mv, matmat=mm,
                            rmatvec=mv, rmatmat=mm, dtype=float)
        _, V = eigsh(op, k=m, which="LA", tol=1e-6, maxiter=500)
        return np.asarray(V)
    except Exception:  # noqa: BLE001
        return _top_eig(X, df, xd0, m, spectral="eigh")


def rspca_value(Xs, sigma: float = 0.1, spectral: str = "eigsh",
                max_iter: int = 100) -> float:
    X = np.ascontiguousarray(Xs.T, dtype=float)      # (|S|, n')
    ns, nf = X.shape
    m = max(1, int(round(0.1 * ns)))
    rng = np.random.default_rng(42)
    P, _ = np.linalg.qr(rng.random((ns, m)))
    d = np.ones((nf, 1))
    obj_new = 0.0
    rank_bound = min(ns, nf)
    for _ in range(max_iter):
        obj_old = obj_new
        b = (X @ d) / np.sum(d)
        A = X - b
        B = A - P @ (P.T @ A)
        Bi = np.sqrt((B ** 2).sum(axis=0)) + np.finfo(float).eps
        d = (1.0 + sigma) * ((Bi + 2.0 * sigma) / (2.0 * (Bi + sigma) ** 2))
        d = d.reshape(-1, 1)
        df = d.ravel()
        xd = X @ df[:, None]
        if rank_bound > m:
            P = _top_eig(X, df, xd, m, spectral)
        Oi = ((1.0 + sigma) * (Bi ** 2)) / (Bi + sigma)
        obj_new = float(np.sum(Oi))
        if abs(obj_new - obj_old) / (obj_old + 1e-10) < 0.001:
            break
    return obj_new


# ----------------------------------------------------------------------
# NDFS: loop mirrors _ndfs_fast but fixes 0/0 at denominator==0; helper keeps the method source hash unchanged.
# ----------------------------------------------------------------------
def _ndfs_fast_stable(Xs, n_clusters: int = 2, alpha: float = 1.0,
                      beta: float = 1.0, gamma: float = 1e8,
                      max_iter: int = 60, seed: int = 42,
                      tol: float = 1e-5) -> np.ndarray:
    from scipy.linalg import cho_factor, cho_solve
    from sklearn.cluster import KMeans
    from .methods.ndfs import _cosine_knn_graph

    X = np.array(Xs, dtype=float, copy=True)
    n_samples, n_features = X.shape
    W = _cosine_knn_graph(X)
    deg = np.asarray(W.sum(axis=1)).ravel()

    def lap_mul(F):
        return deg[:, None] * F - W @ F

    km = KMeans(n_clusters=n_clusters, init="k-means++", n_init=1,
                max_iter=100, random_state=int(seed)).fit(X)
    Y = np.zeros((n_samples, n_clusters))
    Y[np.arange(n_samples), km.labels_] = 1.0
    F = Y @ np.sqrt(np.linalg.inv(Y.T @ Y))
    eye_c = np.identity(n_clusters)

    woodbury = n_features > n_samples
    XtX = None if woodbury else X.T @ X
    dvec = np.ones(n_features)
    obj_prev = None
    for _ in range(max_iter):
        diag = beta * dvec + 1e-6
        dinv = 1.0 / diag
        G = X.T @ F
        if not woodbury:
            cf = cho_factor(XtX + np.diag(diag), lower=True, check_finite=False)
            Wm = cho_solve(cf, G, check_finite=False)
        else:
            Yd = X * dinv
            Z = Yd @ X.T
            cf = cho_factor(np.identity(n_samples) + Z, lower=True, check_finite=False)
            P1 = dinv[:, None] * G
            Y2 = cho_solve(cf, X @ P1, check_finite=False)
            Wm = P1 - Yd.T @ Y2
        quad = float(np.sum(G * Wm))
        LF = lap_mul(F)
        obj = (float(np.sum(F * LF)) + alpha * (float(np.sum(F * F)) - quad)
               + gamma / 4 * np.linalg.norm(F.T @ F - eye_c, "fro") ** 2)
        if obj_prev is not None and abs(obj - obj_prev) <= tol * max(abs(obj), 1.0):
            break
        obj_prev = obj
        MF = LF + alpha * F - alpha * (X @ Wm)
        denominator = MF + gamma * (F @ (F.T @ F))
        # Guard 0/0 at denominator==0 (one-hot F has exact zeros); ratio is 0 there, else unchanged.
        ratio = np.divide(gamma * F, denominator,
                          out=np.zeros_like(F), where=(denominator != 0))
        F = F * ratio
        F = F @ np.diag(np.sqrt(np.diag(1.0 / (F.T @ F + 1e-16))))
        row_norm = np.sqrt((Wm * Wm).sum(1))
        row_norm[row_norm < 1e-16] = 1e-16
        dvec = 0.5 / row_norm
    return Wm


def ndfs_value(Xs, num_clusters: int = 2, alpha: float = 1.0,
               beta: float = 1.0, gamma: float = 1e8) -> float:
    W = _ndfs_fast_stable(Xs, num_clusters, alpha, beta, gamma, seed=SEED)
    return float(np.linalg.norm(W, axis=1).sum())


# ----------------------------------------------------------------------
# Concrete AE: 20 epochs + relative-loss early stop, same init/clipping as the original.
# ----------------------------------------------------------------------
def concrete_ae_value(Xs, epochs: int = AE_EPOCHS, tau: float = 0.5,
                      lr: float = 1e-2, seed: int = SEED, h: int = 64,
                      K: int = 3, tol: float = 1e-4, patience: int = 2) -> float:
    import torch
    import torch.nn.functional as F

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    X = np.asarray(Xs, dtype=np.float32)
    n, d = X.shape
    K = int(min(K, max(d - 1, 1)))
    Xt = torch.tensor(X, dtype=torch.float32)
    logits = torch.zeros(d, K, requires_grad=True)
    dec1 = torch.nn.Linear(d * K, h)
    dec2 = torch.nn.Linear(h, d)
    params = [logits, *dec1.parameters(), *dec2.parameters()]
    opt = torch.optim.Adam(params, lr=lr)
    best, prev, bad = float("inf"), None, 0
    for _ in range(int(epochs)):
        opt.zero_grad()
        z = F.gumbel_softmax(logits, tau=tau, hard=False, dim=0)
        masked = Xt[:, None, :] * z.T[None, :, :]
        recon = dec2(torch.relu(dec1(masked.reshape(n, d * K))))
        loss = F.mse_loss(recon, Xt)
        cur = float(loss)
        if not np.isfinite(cur):
            break
        best = min(best, cur)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if prev is not None and abs(cur - prev) / (abs(prev) + 1e-12) < tol:
            bad += 1
            if bad >= patience:
                break
        else:
            bad = 0
        prev = cur
    with torch.no_grad():
        z_hard = torch.zeros_like(logits)
        z_hard[torch.argmax(logits, dim=0), torch.arange(K)] = 1.0
        masked = Xt[:, None, :] * z_hard.T[None, :, :]
        recon = dec2(torch.relu(dec1(masked.reshape(n, d * K))))
        infer = float(F.mse_loss(recon, Xt))
    if not np.isfinite(infer):
        return best if np.isfinite(best) else float("nan")
    return float(min(best, infer))


# ----------------------------------------------------------------------
# Single-cell entry point (worker side).
# ----------------------------------------------------------------------
def compute_cell(mid: str, path: str, shape, cols, opts: dict | None = None) -> float:
    opts = opts or {}
    rows = sample_rows(shape[0], int(opts.get("n_sample", N_SAMPLE)), SEED)
    Xs = subset_matrix(path, shape, rows, cols)
    if mid == "rspca":
        return rspca_value(Xs, sigma=float(opts.get("sigma", 0.1)),
                           spectral=str(opts.get("spectral", "eigsh")))
    if mid == "ndfs":
        return ndfs_value(Xs)
    if mid == "concrete_ae":
        return concrete_ae_value(Xs, epochs=int(opts.get("epochs", AE_EPOCHS)))
    raise ValueError("unknown ng20 fast method: %s" % mid)
