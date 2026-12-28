"""Linear Dependency feature selection (search, iterative SVD minimizing linear dependency)."""
from __future__ import annotations

import numpy as np

from .base import BaseSelector
from ._legacy_metrics import max_determinant_of_covmatrix_and_linear_dependency
from ._legacy_selectors import linear_dependency_fs


# Bump when ld_fast.py changes; the method hash includes this module-level
# constant, so selection caches do not silently reuse an old determinant order.
_LD_FAST_DET_VERSION = 1


class LinearDependencySelector(BaseSelector):
    name = "linear_dependency"
    display_name = "Linear Depend"
    mode = "search"

    def _search(self, n_features: int) -> np.ndarray:
        """Backward elimination; the deletion order is cached per candidate pool for all k.

        ``ld_variance_preselect`` applies an unsupervised variance screen first.
        ``ld_fast_det`` switches to exact determinant elimination on that pool
        (matrix-determinant lemma + Sherman-Morrison), which is the literal
        max-det objective.  The default keeps the legacy smallest-eigenvector
        heuristic for other datasets.
        """
        X = self._X
        X = X.toarray() if hasattr(X, "toarray") else np.asarray(X, dtype=float)
        k_presel = int(self.params.get("ld_variance_preselect", 0) or 0)
        if k_presel > 0 and X.shape[1] > k_presel:
            if getattr(self, "_ld_cand", None) is None:
                if hasattr(self._X, "toarray"):
                    import scipy.sparse as sp
                    mean = np.asarray(self._X.mean(axis=0)).ravel()
                    mean2 = np.asarray(self._X.multiply(self._X).mean(axis=0)).ravel()
                    var = np.maximum(mean2 - mean * mean, 0.0)
                else:
                    var = np.var(np.asarray(self._X, dtype=float), axis=0)
                self._ld_cand = np.argsort(var)[::-1][:k_presel]
                self._ld_X = np.asarray(X[:, self._ld_cand], dtype=float)
            X = self._ld_X
        local_out = self._eliminate(X, n_features)
        if getattr(self, "_ld_cand", None) is not None:
            return np.asarray(self._ld_cand, dtype=int)[local_out]
        return local_out

    def _eliminate(self, X: np.ndarray, n_features: int) -> np.ndarray:
        if bool(self.params.get("ld_fast_det", False)):
            from .ld_fast import DeterminantEliminator
            if getattr(self, "_det_elim", None) is None:
                self._det_elim = DeterminantEliminator(
                    X, ridge=float(self.params.get("ld_ridge", 1e-6)),
                    rebuild_every=int(self.params.get("ld_rebuild_every", 200)))
            return self._det_elim.keep(int(n_features))
        from .ld_backward import Eliminator
        if getattr(self, "_elim", None) is None:
            self._elim = Eliminator(X)
        return self._elim.keep(int(n_features))

    def criterion(self, stats, X_metric, y_metric, X_org, selected) -> float:
        """Legacy linear-dependency score on the selected k columns only.

        Computing the k×k covariance directly avoids any p×p statistic and is
        numerically identical to slicing a precomputed full covariance.
        """
        sel = np.asarray(selected, dtype=int).ravel()
        if sel.size < 2:
            return 0.0
        Xsel = X_metric[:, sel]
        if hasattr(Xsel, "toarray"):
            Xsel = np.asarray(Xsel.toarray(), dtype=np.float64)
        else:
            Xsel = np.asarray(Xsel, dtype=np.float64)
        _, ld = max_determinant_of_covmatrix_and_linear_dependency(Xsel, np.arange(sel.size))
        return float(ld)
