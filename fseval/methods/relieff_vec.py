"""Vectorised ReliefF scoring for wide / many-class problems.

skrebate's ReliefF accumulates feature scores with a pure-Python double loop:
``for feature in range(num_attributes): for neighbour in NN``.  On a 20-class
problem with ``n_neighbors = 100`` the neighbour list degenerates to nearly
every training row (100 hits + 100 misses for each of the 19 remaining classes),
so the loop costs ``n * n * p`` Python iterations - hours for 20 Newsgroups'
2000 x 7759 matrix.

This module keeps skrebate's attribute typing, its distance array and the
neighbour selection it would have performed, and replaces only the
accumulation.  The per-(instance, neighbour) weight is a product of two
class-count terms, so all updates collapse into a single ``n x n`` weight
matrix followed by ``p`` numpy passes over ``|x_if - x_jf|``.

Equivalence
-----------
``scores_from_instance`` reproduces ``scoring_utils.compute_score`` exactly for
binary and multiclass endpoints without missing values:

* hits are summed and divided by ``count_hit`` (sign negative);
* misses are summed per class ``c``, weighted by
  ``(n_c / count_miss) * (K - 1)``, then divided by ``count_miss``;
* the instance contribution is divided by ``len(X)``.

Hence one update weighs ``-1/count_hit`` for a hit and
``(K - 1) * n_c / count_miss**2`` for a miss of class ``c``.  ``delta`` follows
``ramp_function``: ``|dx|/range`` on purely continuous data, and
``1 if |dx| > std else |dx|/range`` when discrete and continuous features are
mixed; discrete features contribute ``1`` whenever the values differ.

Anything outside that contract (missing values, a continuous endpoint, a
degenerate range) raises :class:`NotImplementedError` so the caller can fall
back to skrebate's own loop.
"""
from __future__ import annotations

import os

import numpy as np

# numpy releases the GIL inside its element-wise kernels, so a thread pool does
# help here; keep the default modest so the rest of the stage still has cores.
_THREADS = int(os.environ.get("FSEVAL_RELIEFF_THREADS", "0")) or min(8, os.cpu_count() or 1)


def _ranked_mask(ys: np.ndarray, y: np.ndarray, k: int, class_type: str) -> np.ndarray:
    """Which ranked positions skrebate's ``_find_neighbors`` would keep."""
    same = ys == y[:, None]
    mask = np.zeros(same.shape, dtype=bool)
    mask |= same & (np.cumsum(same, axis=1) <= k)
    if class_type == "binary":
        mask |= (~same) & (np.cumsum(~same, axis=1) <= k)
        return mask
    for cls in np.unique(y):
        m = ys == cls
        mask |= m & (np.cumsum(m, axis=1) <= k)
    return mask


def scores_from_instance(rlf) -> np.ndarray:
    """Feature scores for a fitted-but-not-yet-scored skrebate ``ReliefF``."""
    if rlf._class_type not in ("binary", "multiclass"):
        raise NotImplementedError("continuous endpoint not vectorised")
    if getattr(rlf, "_missing_data_count", 0) > 0:
        raise NotImplementedError("missing values not vectorised")

    X = np.asarray(rlf._X, dtype=float)
    y = np.asarray(rlf._y)
    n, p = X.shape
    if n > 6000:      # an n*n weight matrix would exceed the memory budget
        raise NotImplementedError("row count too large for the dense weight matrix")
    k = int(rlf.n_neighbors)
    dist = np.asarray(rlf._distance_array, dtype=float)

    labels, codes = np.unique(y, return_inverse=True)
    K = 2 if rlf._class_type == "binary" else len(labels)

    # feature typing, mirroring _get_attribute_info
    is_disc = np.zeros(p, dtype=bool)
    rng = np.ones(p, dtype=float)
    std = np.zeros(p, dtype=float)
    for f, h in enumerate(rlf._headers):
        info = rlf.attr[h]
        if info[0] == "discrete":
            is_disc[f] = True
        else:
            if info[3] <= 0:
                raise NotImplementedError("degenerate feature range")
            rng[f] = info[3]
            std[f] = info[4]
    mixed = rlf.data_type == "mixed"

    # neighbour selection: rank every row, keep skrebate's k per class
    order = np.argsort(np.where(np.eye(n, dtype=bool), np.inf, dist), axis=1, kind="stable")
    ys = y[order]
    mask_r = _ranked_mask(ys, y, k, rlf._class_type)
    if not mask_r.any():
        return np.zeros(p)
    mask = np.zeros((n, n), dtype=bool)
    np.put_along_axis(mask, order, mask_r, axis=1)

    # update weights
    hit = mask & (codes[None, :] == codes[:, None])
    hit_cnt = hit.sum(axis=1)
    W = np.zeros((n, n), dtype=float)
    if hit_cnt.any():
        W = np.where(hit, (-1.0 / np.maximum(hit_cnt, 1))[:, None], W)

    if rlf._class_type == "binary":
        miss = mask & ~hit
        miss_cnt = miss.sum(axis=1)
        if miss_cnt.any():
            W = np.where(miss, (1.0 / np.maximum(miss_cnt, 1))[:, None], W)
    else:
        counts = np.zeros((n, K), dtype=float)
        for c in range(K):
            counts[:, c] = (mask & (codes[None, :] == c)).sum(axis=1)
        counts[np.arange(n), codes] = 0.0          # a class never counts against itself
        tot = counts.sum(axis=1)
        coef = np.where((tot > 0)[:, None],
                        (K - 1) * counts / np.maximum(tot, 1e-300)[:, None] ** 2, 0.0)
        miss = mask & ~hit
        W = np.where(miss, coef[:, codes], W)

    # per-feature accumulation
    scores = np.zeros(p, dtype=float)
    # one worker holds ~3 n*n float64 temporaries; keep the pool within ~1.2 GB
    workers = max(1, min(_THREADS, int(1.2e9 / (24.0 * n * n))))

    def _chunk(cols):
        local = np.empty(len(cols), dtype=float)
        for idx, f in enumerate(cols):
            xf = X[:, f]
            dx = np.abs(xf[:, None] - xf[None, :])
            if is_disc[f]:
                delta = (dx > 0).astype(float)
            elif mixed:
                delta = np.where(dx > std[f], 1.0, dx / rng[f])
            else:
                delta = dx / rng[f]
            local[idx] = np.einsum("ij,ij->", W, delta)
        return cols, local

    if workers > 1 and p > 64:
        from concurrent.futures import ThreadPoolExecutor
        chunks = [c for c in np.array_split(np.arange(p), workers * 4) if len(c)]
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for cols, vals in ex.map(_chunk, chunks):
                scores[cols] = vals
    else:
        cols, vals = _chunk(np.arange(p))
        scores[cols] = vals

    return scores / float(n)
