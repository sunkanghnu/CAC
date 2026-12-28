"""MPMR feature selection (search); scored by linear representation error."""
from __future__ import annotations

import numpy as np

from .base import BaseSelector
from ._legacy_metrics import linear_rep_error
from ._legacy_selectors import mpmr_fs


def _trace_reduced(XtX, A):
    """tr(XtX^+ A) via a symmetric eigendecomposition (np.linalg.pinv-equivalent).

    Same cutoff rule as pinv's default rcond: keep eigenvalues > 1e-15 * lambda_max.
    Replacing gesdd by syevd is ~4x cheaper for k >~ 300 and numerically identical
    to the pinv fallback that XtX (often rank deficient on collinear features) hits.
    """
    rcond = 1e-15
    w, V = np.linalg.eigh(XtX)
    if w.size == 0:
        return 0.0
    wmax = float(w.max())
    if wmax <= 0.0:
        return 0.0
    keep = w > rcond * wmax
    if not np.any(keep):
        return 0.0
    M = (V.T @ A) @ V
    return float(np.sum(M[np.diag_indices_from(M)][keep] / w[keep]))


class MpmrSelector(BaseSelector):
    name = "mpmr"
    display_name = "MPMR"
    mode = "search"
    descending = False       # lower linear representation error is better
    _G = None                # cached C = X^T X for the criterion side
    _G_src = None
    _C_sel = None            # selection-side C = X^T X and G = C C^T, reused across k
    _G_sel = None

    def _search(self, n_features: int) -> np.ndarray:
        """Greedy forward selection equivalent to column-pivoted QR."""
        from .mpmr_fast import mpmr_greedy
        X = self._X
        p = X.shape[1]
        k = int(min(n_features, p))
        return mpmr_greedy(X, k)

    def _feature_gram(self, X_metric):
        """Return (C, trG): C = X^T X as an ndarray (or None when p is too large).

        C is built once per data matrix and sliced per subset, because
        X_S^T X_S = C[S, S] and X^T X_S = C[:, S] are exact submatrices; the
        sparse p×k matmul and one k×k Gram are then no longer recomputed per cell.
        Skipped when a dense p×p Gram would exceed 512 MB (p >~ 8200).
        """
        import scipy.sparse as sp
        cap_bytes = 512 * 1024 ** 2
        p = int(X_metric.shape[1])
        if sp.issparse(X_metric):
            trG_sparse = float(X_metric.multiply(X_metric).sum())
        else:
            X = np.asarray(X_metric, dtype=float)
            trG_sparse = float(np.einsum("ij,ij->", X, X))
        key = (id(X_metric), X_metric.shape)
        if self._G_src == key:
            return (self._G, trG_sparse) if self._G is not None else (None, trG_sparse)
        if p * p * 8 > cap_bytes:
            self._G = None
            self._G_src = key
            return None, trG_sparse
        if sp.issparse(X_metric):
            C = X_metric.T @ X_metric
            C = np.asarray(C.todense(), dtype=float)
        else:
            C = np.asarray(X_metric, dtype=float)
            C = C.T @ C
        self._G = C
        self._G_src = key
        return C, float(np.trace(C))

    def criterion(self, stats, X_metric, y_metric, X_org, selected) -> float:
        """Linear representation error (the MPMR projection term).

        err²(S) = ‖X‖_F² − tr((X_SᵀX_S)^{+} X_Sᵀ X Xᵀ X_S)

        Fast path: C = XᵀX is cached once and X_SᵀX_S = C[S,S], XᵀX_S = C[:,S]
        are sliced from it. Fallback (p too large for a dense Gram): build the
        p×k cross-product on the fly. The pseudo-inverse is applied through a
        symmetric eigendecomposition, pinv-equivalent.
        """
        sel = np.asarray(selected, dtype=int).ravel()
        if sel.size < 2 or X_metric.shape[0] < 2:
            return 0.0
        from .. import highdim
        import scipy.sparse as sp
        C, trG = self._feature_gram(X_metric)
        if C is None:
            Xs = highdim.dense_cols(X_metric, sel)      # (n, k)
            if sp.issparse(X_metric):
                B = X_metric.T @ Xs                      # (p, k)
                B = np.asarray(B.todense(), dtype=float) if sp.issparse(B) else np.asarray(B, dtype=float)
            else:
                B = np.asarray(X_metric, dtype=float).T @ Xs
            XtX = Xs.T @ Xs
        else:
            XtX = C[np.ix_(sel, sel)]                   # (k, k) = X_SᵀX_S
            B = C[:, sel]                                # (p, k) = XᵀX_S
        A = B.T @ B
        red = _trace_reduced(XtX, A)
        return float(np.sqrt(max(trG - red, 0.0)))
