"""Concrete Autoencoder (Balin, Abid & Zou, ICML 2019), PyTorch port."""
from __future__ import annotations

import os
import numpy as np

from .base import BaseSelector
from ..logging_utils import get_logger

log = get_logger()


def _train_concrete_ae(X: np.ndarray, K: int, epochs: int = 40, tau: float = 0.5,
                       lr: float = 1e-2, seed: int = 42, h: int = 64,
                       device: str = "cpu", threads: int = 1,
                       verbose: bool = False):
    """Train the Concrete Autoencoder; return (importance, recon_loss).

    The decoder is evaluated head-by-head:
        h = b + sum_k (X * z[:, k]) @ W1[k].T
    This is algebraically identical to the original ``Linear(d*K, h)`` on the
    concatenated (n, K, d) mask, but avoids materializing the n*K*d tensor.
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.set_num_threads(max(1, int(threads)))  # avoid thread contention with joblib workers
    torch.manual_seed(seed)
    import scipy.sparse as sp
    if sp.issparse(X):
        X = X.toarray()               # densify sparse input (caller already subsampled columns)
    X = np.asarray(X, dtype=np.float32)
    n, d = X.shape
    Xt = torch.tensor(X, dtype=torch.float32, device=device)

    logits = nn.Parameter(torch.zeros(d, K, device=device))   # α ∈ R^{d×K}
    dec1 = nn.Linear(d * K, h, device=device)
    dec2 = nn.Linear(h, d, device=device)                     # D: R^{dK} -> R^h -> R^d
    W1 = dec1.weight.view(h, K, d)                            # grouped by head

    def _forward(z):
        h1 = dec1.bias.expand(n, h).clone()
        for k in range(K):
            h1 = h1 + (Xt * z[:, k].unsqueeze(0)) @ W1[:, k, :].T
        return dec2(torch.relu(h1))

    opt = torch.optim.Adam([logits, *dec1.parameters(), *dec2.parameters()], lr=lr)
    best_loss = float("inf")
    diverged = False
    for ep in range(epochs):
        opt.zero_grad()
        # Concrete (Gumbel-Softmax) sampling; argmax at inference
        z = F.gumbel_softmax(logits, tau=tau, hard=False, dim=0)   # (d, K)
        recon = _forward(z)
        loss = F.mse_loss(recon, Xt)
        cur = float(loss.detach())
        if not np.isfinite(cur):
            diverged = True
            break
        best_loss = min(best_loss, cur)
        loss.backward()
        # Clip gradients to prevent divergence; return the best training loss.
        torch.nn.utils.clip_grad_norm_(
            [logits, *dec1.parameters(), *dec2.parameters()], 1.0)
        opt.step()
        if verbose and (ep % 10 == 0 or ep == epochs - 1):
            log.info("    AE epoch %d/%d loss=%.6f", ep + 1, epochs, cur)
    # Inference: hard argmax selection (straight-through)
    with torch.no_grad():
        z_hard = torch.zeros_like(logits)
        idx = torch.argmax(logits, dim=0)
        z_hard[idx, torch.arange(K)] = 1.0
        recon = _forward(z_hard)
        infer_loss = float(F.mse_loss(recon, Xt).detach())
    if not np.isfinite(infer_loss):
        recon_loss = best_loss if np.isfinite(best_loss) else float("nan")
    else:
        recon_loss = min(best_loss, infer_loss)
    importance = np.abs(logits.detach().cpu().numpy()).max(axis=1)  # max across heads
    return importance, recon_loss


def _train_concrete_ae_batch(Xb: np.ndarray, K: int, epochs: int = 40, tau: float = 0.5,
                             lr: float = 1e-2, seed: int = 42, h: int = 64,
                             device: str = "cpu"):
    """Train B independent AEs in a batch; return (losses, ok)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.set_num_threads(1)
    Xb = np.asarray(Xb, dtype=np.float32)
    B, n, d = Xb.shape
    Xt = torch.tensor(Xb, dtype=torch.float32, device=device)

    # Match _train_concrete_ae's initialization exactly: concatenate the same
    # nn.Linear construction under the same seed, then broadcast the resulting
    # weights across B.  A hand-written uniform_ initializer is close but not
    # bit-identical, which is enough to perturb the stochastic training path.
    torch.manual_seed(int(seed))
    dec1 = nn.Linear(d * K, h)
    dec2 = nn.Linear(h, d)

    W10 = dec1.weight.detach().t().contiguous()
    b10 = dec1.bias.detach().contiguous()
    W20 = dec2.weight.detach().t().contiguous()
    b20 = dec2.bias.detach().contiguous()

    def _rep(t, batch):
        return t[None].repeat(batch, *([1] * t.dim())).contiguous().to(device).requires_grad_(True)

    logits = _rep(torch.zeros(d, K), B)
    W1, b1 = _rep(W10, B), _rep(b10, B)
    W2, b2 = _rep(W20, B), _rep(b20, B)
    params = [logits, W1, b1, W2, b2]

    opt = torch.optim.Adam(params, lr=lr)
    best = np.full(B, np.inf, dtype=float)
    ok = np.ones(B, dtype=bool)

    for _ in range(epochs):
        # Draw Gumbel noise each round from the shared global stream (d, K).
        z0 = F.gumbel_softmax(torch.zeros(d, K, device=device), tau=tau,
                              hard=False, dim=0)
        gh = tau * torch.log(z0.clamp_min(1e-30))                    # (d, K)
        opt.zero_grad()
        z = torch.softmax((logits + gh[None]) / tau, dim=1)           # (B, d, K)
        # Mask and concatenate all heads into the last dim: (B, n, d*K)
        masked = torch.cat([Xt * z[:, None, :, kk] for kk in range(K)], dim=2)
        h1 = torch.relu(torch.baddbmm(b1[:, None, :], masked, W1))
        out = torch.baddbmm(b2[:, None, :], h1, W2)
        lb = ((out - Xt) ** 2).mean(dim=(1, 2))                      # (B,)
        finite = torch.isfinite(lb)
        if not bool(finite.all()):
            ok &= finite.detach().cpu().numpy()
            lb = torch.where(finite, lb, torch.zeros_like(lb))
        lb.sum().backward()
        # Per-subset gradient clipping (matches clip_grad_norm_(..., 1.0))
        sq = torch.zeros(B, device=device)
        for pm in params:
            if pm.grad is not None:
                sq = sq + pm.grad.reshape(B, -1).pow(2).sum(dim=1)
        scale = torch.clamp(1.0 / sq.sqrt().clamp_min(1e-12), max=1.0)
        for pm in params:
            if pm.grad is not None:
                pm.grad.mul_(scale.reshape([-1] + [1] * (pm.dim() - 1)))
        opt.step()
        cur = lb.detach().cpu().numpy()
        good = np.isfinite(cur) & ok
        best[good] = np.minimum(best[good], cur[good])

    with torch.no_grad():
        z_hard = torch.zeros_like(logits)
        z_hard.scatter_(1, torch.argmax(logits, dim=1)[:, :, None], 1.0)
        masked = torch.cat([Xt * z_hard[:, None, :, kk] for kk in range(K)], dim=2)
        h1 = torch.relu(torch.baddbmm(b1[:, None, :], masked, W1))
        out = torch.baddbmm(b2[:, None, :], h1, W2)
        infer = ((out - Xt) ** 2).mean(dim=(1, 2)).cpu().numpy()

    losses = np.where(np.isfinite(infer), np.minimum(best, infer), best)
    ok &= np.isfinite(losses)
    return losses, ok


class ConcreteAESelector(BaseSelector):
    name = "concrete_ae"
    display_name = "Concrete AE"
    mode = "ranking"
    requires_y = False
    descending = False       # criterion = reconstruction loss (smaller is better); ranking via _compute_ranking

    # Generic large-scale policy: row sampling / epoch truncation only when the
    # feature dimension and selected-subset size make the exact run infeasible.
    auto_min_features = 1000
    auto_ranking_rows = 1500
    auto_ranking_min_samples = 1500
    auto_criterion_rows = 800
    auto_criterion_min_dim = 800
    auto_criterion_min_samples = 800
    auto_criterion_epochs = 12
    auto_ranking_threads = 4

    def __init__(self, params=None):
        super().__init__(params)
        self._epochs = int(self.params.get("epochs", 40))
        self._tau = float(self.params.get("tau", 0.5))
        self._lr = float(self.params.get("lr", 1e-2))
        self._seed = int(self.params.get("seed", 42))
        self._k_cap = int(self.params.get("k_cap", 16))
        self._h = int(self.params.get("bottleneck", 64))
        self._sample_seed = int(self.params.get("sample_seed", 42))
        # Ranking is one training per dataset; criterion is retrained for every subset.
        self._ranking_epochs = int(self.params.get("ranking_epochs", self._epochs))
        rv = self.params.get("max_samples_ranking")
        self._ranking_rows = int(rv) if rv is not None else None
        tv = self.params.get("ranking_threads")
        self._ranking_threads = int(tv) if tv is not None else 1
        self._ranking_threads_explicit = tv is not None
        self._crit_epochs = int(self.params.get("criterion_epochs", self._epochs))
        self._crit_epochs_explicit = "criterion_epochs" in self.params
        cv = self.params.get("max_samples_criterion")
        self._crit_rows = int(cv) if cv is not None else None
        self._device = str(self.params.get("device", "cpu"))

    def _importance(self, X: np.ndarray) -> np.ndarray:
        n, d = X.shape
        mrow = self._ranking_rows
        if mrow is None and d >= self.auto_min_features \
                and n > self.auto_ranking_min_samples:
            mrow = self.auto_ranking_rows
        if mrow and n > mrow:
            rng = np.random.default_rng(self._sample_seed)
            ridx = np.sort(rng.choice(n, mrow, replace=False))
            X = X[ridx]
        threads = self._ranking_threads
        if not self._ranking_threads_explicit and d >= self.auto_min_features:
            threads = max(1, min(self.auto_ranking_threads, os.cpu_count() or 1))
        d = X.shape[1]
        K = min(self._k_cap, max(d - 1, 1))
        imp, _ = _train_concrete_ae(
            X, K, self._ranking_epochs, self._tau, self._lr, self._seed,
            h=self._h, device=self._device, threads=threads)
        return imp

    def _compute_ranking(self) -> np.ndarray:
        X = self._X
        scores = np.asarray(self._importance(X), dtype=float)
        self._scores = scores
        return np.argsort(scores)[::-1]

    def _criterion_loss(self, Xs: np.ndarray) -> float:
        d = Xs.shape[1]
        if d < 2:
            return 0.0
        K = min(int(self.params.get("k_cap_criterion", 3)), d)
        epochs = max(int(self._crit_epochs), 1)
        if not self._crit_epochs_explicit and d >= self.auto_criterion_min_dim:
            epochs = max(int(self.auto_criterion_epochs), 1)
        _, recon_loss = _train_concrete_ae(
            Xs, K, epochs, self._tau, self._lr, self._seed, h=self._h,
            device=self._device, threads=1)
        return float(recon_loss)

    def _metric_dense(self, X_metric):
        """Cache a dense test matrix for the criterion column (one per selector/k)."""
        import scipy.sparse as sp
        key = (X_metric.shape, id(X_metric))
        if getattr(self, "_metric_key", None) == key:
            return getattr(self, "_metric_dense_val", None)
        X = X_metric.toarray() if sp.issparse(X_metric) else np.asarray(X_metric, dtype=float)
        n, p = X.shape
        val = None if n * p > 40_000_000 else np.asarray(X, dtype=np.float32)
        self._metric_key, self._metric_dense_val = key, val
        return val

    def _criterion_rows(self, nrow: int, d: int, p: int) -> np.ndarray:
        mrow = self._crit_rows
        if mrow is None:
            mrow = (self.auto_criterion_rows
                    if p >= self.auto_min_features
                    and d >= self.auto_criterion_min_dim
                    and nrow > self.auto_criterion_min_samples else 0)
        if mrow and nrow > mrow:
            rng = np.random.default_rng(self._sample_seed)
            return np.sort(rng.choice(nrow, mrow, replace=False))
        return np.arange(nrow)

    def criterion(self, stats, X_metric, y_metric, X_org, selected) -> float:
        from .. import highdim
        # CAC: cap heads/epochs and subsample rows with a fixed seed to bound retraining cost.
        sel = np.asarray(selected, dtype=int)
        key = tuple(np.sort(sel).tolist())
        if not hasattr(self, "_crit_cache"):
            self._crit_cache = {}
        if key in self._crit_cache:
            return self._crit_cache[key]
        if sel.size < 2:
            return 0.0
        Xs = highdim.dense_cols(X_metric, sel)   # densify sparse input
        d = Xs.shape[1]
        if d < 2:
            return 0.0
        Xs = Xs[self._criterion_rows(Xs.shape[0], d, X_metric.shape[1])]
        if Xs.shape[0] < 2:
            return 0.0
        val = self._criterion_loss(Xs)
        self._crit_cache[key] = val
        return val

    # ------------------------------------------------------------------
    def criterion_column(self, stats, X_metric, y_metric, X_org, subsets) -> np.ndarray:
        """Batch criterion: dense the test matrix once, then slice/train each subset."""
        from .. import highdim
        subsets = np.asarray(subsets)
        n_q = subsets.shape[0]
        out = np.zeros(n_q, dtype=float)
        if n_q == 0:
            return out
        sels = [np.asarray(subsets[i], dtype=int) for i in range(n_q)]
        d0 = sels[0].size
        if any(s.size != d0 for s in sels) or d0 < 2:
            return np.asarray([self.criterion(stats, X_metric, y_metric, X_org,
                                              subsets[i]) for i in range(n_q)])
        Xd = self._metric_dense(X_metric)
        if Xd is None:
            return np.asarray([self.criterion(stats, X_metric, y_metric, X_org,
                                              subsets[i]) for i in range(n_q)])
        Xrow = Xd[self._criterion_rows(Xd.shape[0], d0, X_metric.shape[1])]
        if Xrow.shape[0] < 2:
            return out
        if not hasattr(self, "_crit_cache"):
            self._crit_cache = {}
        for i, sel in enumerate(sels):
            key = tuple(np.sort(sel).tolist())
            if key in self._crit_cache:
                out[i] = self._crit_cache[key]
                continue
            val = self._criterion_loss(Xrow[:, sel])
            self._crit_cache[key] = val
            out[i] = val
        return out
