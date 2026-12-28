"""HITON-PC (Aliferis et al., JMLR 2010): Markov-blanket discovery via conditional-independence tests."""
from __future__ import annotations

import numpy as np
from scipy import stats as sps

from .base import BaseSelector
from ..logging_utils import get_logger

log = get_logger()


def _pearson_scores(X, y) -> np.ndarray:
    """Vectorized |Pearson r| for a continuous target (legacy path, exact to 1e-14)."""
    import scipy.sparse as sp

    if sp.issparse(X):
        X = np.asarray(X.toarray(), dtype=np.float64)
    else:
        X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).ravel()
    if X.shape[1] < 1 or X.shape[0] < 2:
        return np.zeros(X.shape[1])
    xc = X - X.mean(axis=0, keepdims=True)
    yc = y - y.mean()
    den = np.linalg.norm(xc, axis=0) * np.linalg.norm(yc)
    num = np.abs(xc.T @ yc)
    return np.divide(num, den + 1e-12, out=np.zeros_like(num), where=den > 1e-12)


def _chi2_scores(X, y) -> np.ndarray:
    """Univariate association strength for marginal ranking (chi-square or |Pearson r|, robust to constant/degenerate columns)."""
    scores = np.zeros(X.shape[1])
    y = np.asarray(y, dtype=float).ravel()
    yu = np.unique(y)
    # Continuous target: |Pearson r|
    if len(yu) > 5:
        return _pearson_scores(X, y)
    # Categorical target: chi-square association
    for j in range(X.shape[1]):
        try:
            x = np.asarray(X[:, j], dtype=float)
            xu = np.unique(x)
            if len(xu) < 2 or len(yu) < 2:
                scores[j] = 0.0
                continue
            if len(xu) > 10:
                edges = np.unique(np.quantile(x, np.linspace(0, 1, 11)[1:-1]))
                if edges.size < 1:
                    scores[j] = 0.0
                    continue
                xd = np.digitize(x, edges)
            else:
                xd = np.searchsorted(xu, x)
            ncat = max(2, int(xd.max()) + 1)
            ncls = max(2, len(yu))
            ctab = np.zeros((ncat, ncls))
            for a, b in zip(xd, y.astype(int)):
                if 0 <= a < ncat and 0 <= b < ncls:
                    ctab[a, b] += 1
            # Drop all-zero rows/columns (empty category / empty class label)
            row_ok = ctab.sum(axis=1) > 0
            col_ok = ctab.sum(axis=0) > 0
            ctab = ctab[row_ok][:, col_ok]
            if ctab.shape[0] < 2 or ctab.shape[1] < 2:
                scores[j] = 0.0
                continue
            _, p, _, _ = sps.chi2_contingency(ctab, correction=False)
            scores[j] = -np.log10(max(float(p), 1e-300))
        except Exception:
            scores[j] = 0.0
    return scores


def _hit_pc_fisher_fast(data, target, alpha=0.05, max_k=3):
    """HITON-PC with Fisher-z CI tests using one covariance per subspace.

    Equivalent to pyCausalFS HITON_PC(is_discrete=False): the partial
    correlation is obtained from the precision matrix of the same covariance
    instead of recomputing np.cov and norm.ppf for every CI test.
    """
    from pyCausalFS.CBD.MBs.common.subsets import subsets

    n, kvar = data.shape
    cov = np.cov(data, rowvar=False)
    cutoff = sps.norm.ppf(1 - 0.5 * alpha)
    sepset = [[] for _ in range(kvar)]
    PC = []
    ci_number = 0

    def ci(var, cond):
        nonlocal ci_number
        ci_number += 1
        idx = [target, var] + list(cond)
        prec = np.linalg.inv(cov[np.ix_(idx, idx)])
        r = -prec[0, 1] / np.sqrt(prec[0, 0] * prec[1, 1])
        z = 0.5 * np.log((1 + r) / (1 - r))
        W = np.sqrt(n - len(cond) - 3) * z
        return float(sps.norm.cdf(W)), float(abs(r))

    variDepSet = []
    for x in [i for i in range(kvar) if i != target]:
        pval, dep = ci(x, [])
        if pval <= alpha:
            variDepSet.append([x, dep])
    variDepSet = sorted(variDepSet, key=lambda z: z[1], reverse=True)

    for x in [z[0] for z in variDepSet]:
        PC.append(x)
        PC_index = len(PC)
        breakFlagTwo = False
        while PC_index >= 0:
            PC_index -= 1
            y = PC[PC_index]
            breakFlag = False
            conditions = [i for i in PC if i != y]
            slength = min(max_k, len(conditions))
            for j in range(slength + 1):
                for s in subsets(conditions, j):
                    pval, dep = ci(y, s)
                    if pval > alpha:
                        sepset[y] = [i for i in s]
                        if y == x:
                            breakFlagTwo = True
                        PC.remove(y)
                        breakFlag = True
                        break
                if breakFlag:
                    break
            if breakFlagTwo:
                break
    return list(set(PC)), sepset, ci_number


class HitonPcSelector(BaseSelector):
    name = "hiton_pc"
    display_name = "HITON-PC"
    mode = "ranking"
    requires_y = True

    def __init__(self, params=None):
        super().__init__(params)
        # Causal MB discovery is O(p*CI tests); fixed-seed feature subsample for high dimensions
        self._sample_seed = int(self.params.get("sample_seed", 42))
        self._fast_ci = bool(self.params.get("fast_ci", False))

    def _compute_ranking(self) -> np.ndarray:
        p = self._X.shape[1]
        # Random-subspace ensemble (RS-HITON): enabled only when set in the dataset-level highdim section.
        # Off by default, so other datasets use standard HITON-PC unchanged.
        _hd = getattr(self, "_highdim", None) or {}
        _rs = _hd.get("hiton_pc_rs") if isinstance(_hd, dict) else None
        if _rs:
            return self._rs_ranking(int(_rs.get("m", 50)), int(_rs.get("T", 600)))
        try:
            mb = self._run_mb(self._X, self._y)
        except Exception as e:  # noqa: BLE001
            log.warning("pyCausalFS unavailable/failed (%s); using chi2 marginal ranking", e)
            sc = _chi2_scores(self._X, self._y)
            return np.argsort(sc)[::-1]
        mb = np.asarray(list(mb), dtype=int)
        mb = mb[mb < p]
        rest = [i for i in range(p) if i not in set(mb.tolist())]
        # Sort MB features by chi-square strength, then append the rest
        sc = _chi2_scores(self._X, self._y)
        mb = mb[np.argsort(sc[mb])[::-1]]
        return np.asarray(list(mb) + rest, dtype=int)

    def _rs_ranking(self, m: int, T: int) -> np.ndarray:
        """Random-subspace HITON-PC: rank features by MB-selection frequency across T subspace runs."""
        import time

        from pyCausalFS.CBD.MBs.HITON.HITON_PC import HITON_PC

        X = self._X
        X = X.toarray() if hasattr(X, "toarray") else np.asarray(X, dtype=float)
        y = np.asarray(self._y, dtype=float).ravel()
        n, p = X.shape
        mm = int(min(m, p - 1))
        counts = np.zeros(p, dtype=np.int32)
        rng = np.random.default_rng(int(getattr(self, "_sample_seed", 42)))
        ok = fail = 0
        t0 = time.time()
        for t in range(int(T)):
            sub = np.sort(rng.choice(p, mm, replace=False))
            data = np.column_stack([X[:, sub], y])
            try:
                if self._fast_ci:
                    mb_list = _hit_pc_fisher_fast(data, mm, 0.05, 3)[0]
                else:
                    res = HITON_PC(data, mm, 0.05, is_discrete=False)
                    mb_list = res[0] if res is not None else []
                mb = [int(i) for i in mb_list if 0 <= int(i) < mm]
                ok += 1
            except Exception:  # noqa: BLE001
                mb = []
                fail += 1
            if mb:
                counts[sub[mb]] += 1
            if (t + 1) % 100 == 0:
                log.info("[hiton_pc-rs] subspace %d/%d (%.0fs, ok %d fail %d, nonzero-freq features %d)",
                         t + 1, T, time.time() - t0, ok, fail, int((counts > 0).sum()))
        sc = _chi2_scores(X, y)
        # Sort by frequency desc, then chi-square desc, then original index for reproducibility
        return np.lexsort((np.arange(p), -sc, -counts))

    def _run_mb(self, X, y):
        """Run pyCausalFS HITON_PC to obtain the Markov blanket (Fisher-z for continuous, chi-square fallback)."""
        from pyCausalFS.CBD.MBs.HITON.HITON_PC import HITON_PC
        X = np.asarray(X, dtype=float)
        data = np.column_stack([X, np.asarray(y, dtype=float)])
        target = X.shape[1]
        # Prefer continuous (Fisher-z); fall back to discrete chi-square on small samples or errors
        try:
            res = HITON_PC(data, target, 0.05, is_discrete=False)
            # Returns (PC, sepset, ci_number); PC are parent/child indices of the target
            if res is not None and len(res[0]):
                return list(res[0])
        except Exception:
            pass
        from ._itb_utils import discretize_X
        data_d = np.column_stack([discretize_X(X), np.asarray(y).astype(int)])
        try:
            res = HITON_PC(data_d, target, 0.05, is_discrete=True)
            if res is not None:
                return list(res[0])
        except Exception:
            pass
        return []

    def _phi_full(self, stats, X_metric, y_metric) -> np.ndarray:
        """Per-feature univariate association (chi-square for <=5 classes, |Pearson r| otherwise); summing over S equals per-subset recompute."""
        cache = getattr(stats, "_phi_cache", None)
        if cache is None:
            cache = {}
            setattr(stats, "_phi_cache", cache)
        key = "hitonpc"
        if cache.get(key + "_failed"):
            raise RuntimeError("cached failure")
        if key in cache:
            return cache[key]

        from .. import highdim
        n, p = X_metric.shape
        phi = np.zeros(p, dtype=float)
        chunk = 512
        for s in range(0, p, chunk):
            idx = np.arange(s, min(s + chunk, p))
            Xb = highdim.dense_cols(X_metric, idx)
            phi[s:s + Xb.shape[1]] = _chi2_scores(Xb, y_metric)
        cache[key] = phi
        return phi

    def criterion(self, stats, X_metric, y_metric, X_org, selected) -> float:
        """CAC-side: sum of per-feature univariate association over the selected subset."""
        try:
            phi = self._phi_full(stats, X_metric, y_metric)
            return float(np.asarray(phi)[np.asarray(selected, dtype=int)].sum())
        except Exception as exc:  # noqa: BLE001
            cache = getattr(stats, "_phi_cache", None)
            if cache is not None:
                cache["hitonpc_failed"] = True
            log.warning("HITON-PC full-feature scoring unavailable, falling back to per-subset: %s", exc)

        from .. import highdim
        sel = np.asarray(selected)
        Xs = highdim.dense_cols(X_metric, sel)   # convert sparse input to dense
        if Xs.shape[1] < 1:
            return 0.0
        return float(np.sum(_chi2_scores(Xs, y_metric)))
