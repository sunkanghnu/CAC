"""Representation (SVD) Entropy feature selection (ranking); lower entropy is better."""
from __future__ import annotations

import numpy as np

from .base import RankingScoreSumSelector
from .. import highdim
from ..entropy_dual import svd_entropy_dual
from ._legacy_metrics import svd_entropy


class RepresentationEntropySelector(RankingScoreSumSelector):
    name = "rep_entropy"
    display_name = "Rep Entropy"
    score_key = "rep_entropy"
    descending = False
    accepts_sparse = True
    uses_org = False
    reuse_ranking_across_k = True

    # Generic high-dim policy: the shared-Gram path is gated by p and n, not by
    # a dataset name.  A dataset may override any of these through method_params.
    auto_min_features = 1000
    auto_max_features = 20000
    auto_rep_min_samples = 400
    # Builds a sample x sample Gram: reads the unified row cap highdim.max_rows_nn
    # (was: auto_ranking_rows = 600, i.e. 600 rows for p >= 1000, 3000 otherwise).
    uses_nn_rows = True

    def set_criterion_gate(self, max_k: int) -> None:
        """Enable the Renyi-2 spectral-moment criterion for this dataset.

        Only datasets whose largest subset exceeds 1000 features use it; there
        the legacy O(k^4) Shannon loop is not affordable.  All other datasets
        keep the bit-identical legacy path (this attribute stays False).
        """
        self._moment_gate = int(max_k) > 1000

    def criterion(self, stats, X_metric, y_metric, X_org, selected) -> float:
        """CAC criterion on the raw selected columns (lower entropy is better)."""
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
        if getattr(self, "_moment_gate", False):
            from .rep_entropy_moment import renyi2_criterion
            val = float(renyi2_criterion(X))
        else:
            val = float(np.sum(np.asarray(svd_entropy(X)).ravel()))
        self._crit_cache[key] = val
        return val

    def _compute_scores(self) -> np.ndarray:
        X = self._X
        n, p = X.shape
        pcfg = getattr(self, "params", {})
        nn_rows = int((self._highdim or {}).get("max_rows_nn", 5000))   # unified n x n row cap
        mrow = pcfg.get("max_samples_ranking")
        mrow = nn_rows if mrow is None else int(mrow)
        gcfg = self._highdim.get("gram_shared") if isinstance(self._highdim, dict) else None
        if isinstance(gcfg, dict) and gcfg.get("enabled"):
            lo = int(gcfg.get("min_features", self.auto_min_features))
            hi = int(gcfg.get("max_features", self.auto_max_features))
            nmin = int(gcfg.get("rep_min_samples", self.auto_rep_min_samples))
            if lo <= p <= hi and n >= nmin:
                from ..spectral_gram import rep_scores_for_rows
                return rep_scores_for_rows(
                    X, max_rows=nn_rows,
                    seed=int(pcfg.get("sample_seed", 42)),
                    n_iter=int(gcfg.get("rep_bisect_iters", 6)),
                    chunk=int(gcfg.get("rep_chunk", 128)))
        if n > mrow:
            rng = np.random.default_rng(int(pcfg.get("sample_seed", 42)))
            ridx = np.sort(rng.choice(n, mrow, replace=False))
            X = X[ridx]
        # Small p: legacy implementation; large p: exact dual (n x n Gram) computation.
        limit = 400
        if p <= limit:
            Xd = X.toarray() if hasattr(X, "toarray") else np.asarray(X, dtype=float)
            cov = np.cov(Xd, rowvar=False)
            return svd_entropy(Xd, convariance_matrix=cov)
        return svd_entropy_dual(X, n_jobs=int(self._highdim.get("entropy_jobs", 1)))
