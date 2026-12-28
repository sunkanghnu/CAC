"""Information-theoretic greedy selectors (CMIM/DISR, score-exposing)."""
from __future__ import annotations

import time

import numpy as np

from ..logging_utils import get_logger

log = get_logger()


# ---------- Vectorized discrete entropy (skfeature, base 2) ----------

def _ent(a: np.ndarray, n_bins: int) -> float:
    """Discrete entropy H(a) for integer array a (values < n_bins)."""
    c = np.bincount(a, minlength=n_bins)
    nz = c[c > 0] / a.size
    return float(-np.sum(nz * np.log2(nz)))


def entropyd_vec(a: np.ndarray, n_bins: int) -> float:
    return _ent(np.asarray(a), n_bins)


def _y_bins(y: np.ndarray) -> int:
    """Number of distinct label values."""
    y = np.asarray(y)
    return int(y.max()) + 1 if y.size else 1


def midd_vec(x: np.ndarray, y: np.ndarray, n_bins: int) -> float:
    # I(x;y)=H(x)+H(y)-H(x,y); xy = x*By + y (unique joint code)
    nby = _y_bins(y)
    xy = np.asarray(x) * nby + np.asarray(y)
    return (_ent(x, n_bins) + _ent(y, nby) - _ent(xy, n_bins * nby))


def cmidd_vec(x: np.ndarray, y: np.ndarray, z: np.ndarray, n_bins: int) -> float:
    # I(x;y|z) = H(x,z) + H(y,z) − H(x,y,z) − H(z)
    nbz, nby = _y_bins(z), _y_bins(y)
    xz = np.asarray(x) * nbz + np.asarray(z)
    yz = np.asarray(y) * nbz + np.asarray(z)
    xyz = (np.asarray(x) * nby + np.asarray(y)) * nbz + np.asarray(z)
    return (_ent(xz, n_bins * nbz)
            + _ent(yz, nby * nbz)
            - _ent(xyz, n_bins * nby * nbz)
            - _ent(z, nbz))


def cond_entropy_vec(x: np.ndarray, y: np.ndarray, n_bins: int) -> float:
    # H(x|y) = H(x,y) − H(y)
    nby = _y_bins(y)
    xy = np.asarray(x) * nby + np.asarray(y)
    return _ent(xy, n_bins * nby) - _ent(y, nby)


# ---------- Greedy selection ----------

def _n_bins_of(Xd: np.ndarray) -> int:
    return int(Xd.max()) + 1 if Xd.size else 1


def _cmim_greedy_ref(Xd: np.ndarray, yd: np.ndarray, n_sel: int):
    """CMIM forward greedy (Fleuret 2004); returns (order, J)."""
    p = Xd.shape[1]
    nb = _n_bins_of(Xd)
    nby = _y_bins(yd)
    n = Xd.shape[0]
    # Precompute univariate entropies and H(X_i;y)
    h_y = _ent(yd, nby)
    hx = np.empty(p)
    hxy = np.empty(p)
    for i in range(p):
        hx[i] = _ent(Xd[:, i], nb)
        hxy[i] = _ent(Xd[:, i] * nby + yd, nb * nby)
    t1 = hx + h_y - hxy
    max_vals = -1e7 * np.ones(p)
    selected = np.zeros(p, dtype=bool)
    order, J = [], []
    if n_sel < 1:
        return np.array(order, dtype=int), np.array(J, dtype=float)
    idx = int(np.argmax(t1))
    order.append(idx)
    J.append(t1[idx])
    selected[idx] = True
    fsel = Xd[:, idx]
    for _ in range(n_sel - 1):
        h_fsel = _ent(fsel, nb)
        h_fsel_y = _ent(fsel * nby + yd, nb * nby)
        j_best, idx_best = -1e13, -1
        for i in range(p):
            if selected[i]:
                continue
            f = Xd[:, i]
            h_fsel_f = _ent(fsel * nb + f, nb * nb)
            h_fsel_f_y = _ent((fsel * nb + f) * nby + yd, nb * nb * nby)
            # midd(fsel,f) − cmidd(fsel,f,yd)
            v = (h_fsel + hx[i] - h_fsel_f) - (h_fsel_y + hxy[i] - h_fsel_f_y - h_y)
            if v > max_vals[i]:
                max_vals[i] = v
            t = t1[i] - max_vals[i]
            if t > j_best:
                j_best, idx_best = t, i
        order.append(idx_best)
        J.append(j_best)
        selected[idx_best] = True
        fsel = Xd[:, idx_best]
    return np.array(order, dtype=int), np.array(J, dtype=float)


def _disr_greedy_ref(Xd: np.ndarray, yd: np.ndarray, n_sel: int):
    """DISR forward greedy (Meyer & Bontempi 2006); returns (order, J)."""
    p = Xd.shape[1]
    nb = _n_bins_of(Xd)
    nby = _y_bins(yd)
    h_y = _ent(yd, nby)
    hx = np.empty(p)
    for i in range(p):
        hx[i] = _ent(Xd[:, i], nb)
    t1 = np.empty(p)
    for i in range(p):
        t1[i] = midd_vec(Xd[:, i], yd, nb)
    sumv = np.zeros(p)
    sum2 = np.zeros(p)
    selected = np.zeros(p, dtype=bool)
    order, J = [], []
    if n_sel < 1:
        return np.array(order, dtype=int), np.array(J, dtype=float)
    idx = int(np.argmax(t1))
    order.append(idx)
    J.append(t1[idx])
    selected[idx] = True
    fsel = Xd[:, idx]
    for _ in range(n_sel - 1):
        h_fsel = _ent(fsel, nb)
        h_fsel_y = _ent(fsel * nby + yd, nb * nby)
        j_best, idx_best = -1e13, -1
        for i in range(p):
            if selected[i]:
                continue
            f = Xd[:, i]
            h_f_fsel = _ent(f * nb + fsel, nb * nb)
            h_f_fsel_y = _ent((f * nb + fsel) * nby + yd, nb * nb * nby)
            h_fsel_f_y = _ent((fsel * nb + f) * nby + yd, nb * nb * nby)
            t2 = h_y - h_fsel_y + h_f_fsel + h_fsel_y - h_f_fsel_y
            t3 = max(float(h_fsel_f_y), 1e-12)
            sumv[i] += t2 / t3
            sum2[i] += 1 + h_fsel + hx[i] - h_f_fsel
            if sumv[i] / sum2[i] > j_best:
                j_best = sumv[i] / sum2[i]
                idx_best = i
        order.append(idx_best)
        J.append(j_best)
        selected[idx_best] = True
        fsel = Xd[:, idx_best]
    return np.array(order, dtype=int), np.array(J, dtype=float)


# Pairwise entropy tables for vectorized CMIM/DISR greedy (built once per dataset).

def _ent_cols(codes: np.ndarray, nbins: int) -> np.ndarray:
    """Column-wise discrete entropy (single bincount)."""
    m = codes.shape[1]
    if m == 0:
        return np.zeros(0)
    shift = (np.arange(m, dtype=np.int64) * nbins)[None, :]
    flat = (codes + shift).ravel()
    counts = np.bincount(flat, minlength=m * nbins)
    if counts.size != m * nbins:                       # guard: out-of-range codes (should not occur)
        counts = counts[:m * nbins] if counts.size > m * nbins else \
            np.concatenate([counts, np.zeros(m * nbins - counts.size, dtype=counts.dtype)])
    counts = counts.reshape(m, nbins).astype(np.float64)
    tot = counts.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        prob = np.where(counts > 0, counts / np.maximum(tot, 1e-12), 0.0)
        logp = np.zeros_like(prob)
        nz = prob > 0
        logp[nz] = np.log2(prob[nz])
    return -np.sum(prob * logp, axis=1)


def build_tables(Xd: np.ndarray, yd: np.ndarray, nb: int | None = None):
    """Return (pairH, tripleH) of pairwise entropies, symmetric in (i,j)."""
    p = Xd.shape[1]
    if nb is None:
        nb = _n_bins_of(Xd)
    nby = _y_bins(yd)
    pairH = np.zeros((p, p), dtype=np.float64)
    tripleH = np.zeros((p, p), dtype=np.float64)
    for i in range(p - 1):
        fi = Xd[:, i]
        rest = Xd[:, i + 1:]
        c2 = fi[:, None] * nb + rest
        c3 = c2 * nby + yd[:, None]
        pairH[i, i + 1:] = _ent_cols(c2, nb * nb)
        tripleH[i, i + 1:] = _ent_cols(c3, nb * nb * nby)
    pairH += pairH.T
    tripleH += tripleH.T
    return pairH, tripleH


def univariate_terms(Xd: np.ndarray, yd: np.ndarray, nb: int):
    """h_y, hx=H(X_i), hxy=H(X_i,Y) via vectorized counting."""
    nby = _y_bins(yd)
    h_y = _ent(yd, nby)
    hx = _ent_cols(Xd, nb)
    hxy = _ent_cols(Xd * nby + yd[:, None], nb * nby)
    return h_y, hx, hxy


def cmim_greedy_tab(Xd, yd, n_sel, pairH, tripleH, nb, uni=None):
    """CMIM greedy via pairwise tables (value-equivalent to cmim_greedy)."""
    p = Xd.shape[1]
    h_y, hx, hxy = uni if uni is not None else univariate_terms(Xd, yd, nb)
    t1 = hx + h_y - hxy
    max_vals = -1e7 * np.ones(p)
    selected = np.zeros(p, dtype=bool)
    order, J = [], []
    if n_sel < 1 or p == 0:
        return np.array(order, dtype=int), np.array(J, dtype=float)
    idx = int(np.argmax(t1))
    order.append(idx); J.append(float(t1[idx])); selected[idx] = True
    for _ in range(n_sel - 1):
        s = order[-1]
        h_fsel = hx[s]
        h_fsel_y = hxy[s]
        pair = pairH[:, s]
        trip = tripleH[:, s]
        v = (h_fsel + hx - pair) - (h_fsel_y + hxy - trip - h_y)
        np.maximum(max_vals, v, out=max_vals)
        t = t1 - max_vals
        t[selected] = -np.inf
        i = int(np.argmax(t))
        order.append(i); J.append(float(t[i])); selected[i] = True
    return np.array(order, dtype=int), np.array(J, dtype=float)


def disr_greedy_tab(Xd, yd, n_sel, pairH, tripleH, nb, uni=None):
    """DISR greedy via pairwise tables (value-equivalent to disr_greedy)."""
    p = Xd.shape[1]
    h_y, hx, hxy = uni if uni is not None else univariate_terms(Xd, yd, nb)
    t1 = np.empty(p)
    for i in range(p):
        t1[i] = midd_vec(Xd[:, i], yd, nb) if uni is None else (hx[i] + h_y - hxy[i])
    sumv = np.zeros(p)
    sum2 = np.zeros(p)
    selected = np.zeros(p, dtype=bool)
    order, J = [], []
    if n_sel < 1 or p == 0:
        return np.array(order, dtype=int), np.array(J, dtype=float)
    idx = int(np.argmax(t1))
    order.append(idx); J.append(float(t1[idx])); selected[idx] = True
    for _ in range(n_sel - 1):
        s = order[-1]
        h_fsel = hx[s]
        h_fsel_y = hxy[s]
        pair = pairH[:, s]
        trip = tripleH[:, s]
        t2 = h_y - h_fsel_y + pair + h_fsel_y - trip
        t3 = np.maximum(trip, 1e-12)
        sumv += t2 / t3
        sum2 += 1.0 + h_fsel + hx - pair
        sc = sumv / sum2
        sc[selected] = -np.inf
        i = int(np.argmax(sc))
        order.append(i); J.append(float(sc[i])); selected[i] = True
    return np.array(order, dtype=int), np.array(J, dtype=float)


def _pair_rows(Xd, yd, s, nb):
    """H(X_i,X_s) and H(X_i,X_s,Y) for selected s and all candidates."""
    nby = _y_bins(yd)
    c2 = Xd * nb + Xd[:, s][:, None]
    pair = _ent_cols(c2, nb * nb)
    c3 = c2 * nby + yd[:, None]
    trip = _ent_cols(c3, nb * nb * nby)
    return pair, trip


def cmim_greedy_row(Xd, yd, n_sel, nb=None, uni=None):
    """CMIM greedy with on-demand row-wise pairwise entropy."""
    p = Xd.shape[1]
    if nb is None:
        nb = _n_bins_of(Xd)
    h_y, hx, hxy = uni if uni is not None else univariate_terms(Xd, yd, nb)
    t1 = hx + h_y - hxy
    max_vals = -1e7 * np.ones(p)
    selected = np.zeros(p, dtype=bool)
    order, J = [], []
    if n_sel < 1 or p == 0:
        return np.array(order, dtype=int), np.array(J, dtype=float)
    idx = int(np.argmax(t1))
    order.append(idx); J.append(float(t1[idx])); selected[idx] = True
    for _ in range(n_sel - 1):
        s = order[-1]
        pair, trip = _pair_rows(Xd, yd, s, nb)
        v = (hx[s] + hx - pair) - (hxy[s] + hxy - trip - h_y)
        np.maximum(max_vals, v, out=max_vals)
        t = t1 - max_vals
        t[selected] = -np.inf
        i = int(np.argmax(t))
        order.append(i); J.append(float(t[i])); selected[i] = True
    return np.array(order, dtype=int), np.array(J, dtype=float)


def disr_greedy_row(Xd, yd, n_sel, nb=None, uni=None):
    """DISR greedy with on-demand row-wise pairwise entropy."""
    p = Xd.shape[1]
    if nb is None:
        nb = _n_bins_of(Xd)
    h_y, hx, hxy = uni if uni is not None else univariate_terms(Xd, yd, nb)
    t1 = hx + h_y - hxy
    sumv = np.zeros(p)
    sum2 = np.zeros(p)
    selected = np.zeros(p, dtype=bool)
    order, J = [], []
    if n_sel < 1 or p == 0:
        return np.array(order, dtype=int), np.array(J, dtype=float)
    idx = int(np.argmax(t1))
    order.append(idx); J.append(float(t1[idx])); selected[idx] = True
    for _ in range(n_sel - 1):
        s = order[-1]
        pair, trip = _pair_rows(Xd, yd, s, nb)
        t2 = h_y - hxy[s] + pair + hxy[s] - trip
        sumv += t2 / np.maximum(trip, 1e-12)
        sum2 += 1.0 + hx[s] + hx - pair
        sc = sumv / sum2
        sc[selected] = -np.inf
        i = int(np.argmax(sc))
        order.append(i); J.append(float(sc[i])); selected[i] = True
    return np.array(order, dtype=int), np.array(J, dtype=float)

# ======================================================================
# Fast forward-greedy implementation (same criterion as the ref versions).

_BLOCK = 256
_PROGRESS = 200        # emit progress every 200 steps (heartbeat for long fits)


def _row_ent(codes: np.ndarray, nbins: int) -> np.ndarray:
    """Row-wise discrete entropy for (b, n) non-negative codes < nbins."""
    b = codes.shape[0]
    if b == 0:
        return np.zeros(0)
    shift = (np.arange(b, dtype=np.int64) * nbins)[:, None]
    cnt = np.bincount((codes + shift).ravel(),
                      minlength=b * nbins).reshape(b, nbins)
    pr = cnt / np.maximum(cnt.sum(axis=1, keepdims=True), 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        lp = np.where(pr > 0, np.log2(pr), 0.0)
    return -np.sum(pr * lp, axis=1)


def _layout(Xd):
    """Column-major layout sorted by bin count; XT[i] is column order[i]."""
    XT = np.ascontiguousarray(np.asarray(Xd, dtype=np.int32).T)
    nb_col = (XT.max(axis=1) + 1).astype(np.int64)
    order = np.argsort(nb_col, kind="stable")
    return XT[order], nb_col[order], order


def _blocks(nb_col, block: int = _BLOCK):
    """Group by bin count then split into blocks [(a, b, g)]."""
    p = nb_col.size
    out, a = [], 0
    while a < p:
        g = int(nb_col[a])
        b = min(a + block, int(np.searchsorted(nb_col, g, side="right")))
        out.append((a, b, g))
        a = b
    return out


def _uni_compact(XT, yd, nby: int, blocks):
    """Compact-alphabet univariate entropies hx, hxy (sorted order)."""
    p = XT.shape[0]
    hx = np.empty(p)
    hxy = np.empty(p)
    for a, b, g in blocks:
        hx[a:b] = _row_ent(XT[a:b], g)
        hxy[a:b] = _row_ent(XT[a:b] * nby + yd[None, :], g * nby)
    return hx, hxy


def _cond_mi_one(XT: np.ndarray, yd: np.ndarray, s: int, f: int, nb: int,
                 nby: int, h_y: float, hx: np.ndarray, hxy: np.ndarray) -> float:
    """I(X_f; Y | X_s) from two discrete columns, O(n)."""
    ss = XT[s]
    ff = XT[f]
    c2 = ss * nb + ff
    h_fs = _ent(c2, nb * nb)
    c3 = c2 * nby + yd
    h_fsy = _ent(c3, nb * nb * nby)
    return (hx[s] + hx[f] - h_fs) - (hxy[s] + hxy[f] - h_fsy - h_y)


def cmim_greedy_lazy(Xd: np.ndarray, yd: np.ndarray, n_sel: int,
                     nb: int | None = None, uni=None):
    """Fleuret-style lazy CMIM: exact same criterion, skip candidates that
    cannot beat the current best because their score only decreases.

    ``score[f]`` is an upper bound (min over the selected features evaluated
    so far).  When a candidate is actually evaluated, all newly selected
    features since its last evaluation are incorporated, so the result is
    value-equivalent to ``cmim_greedy``.
    """
    Xd = np.asarray(Xd)
    yd = np.asarray(yd)
    p = Xd.shape[1]
    if nb is None:
        nb = _n_bins_of(Xd)
    nby = _y_bins(yd)
    if uni is None:
        h_y, hx, hxy = univariate_terms(Xd, yd, nb)
    else:
        h_y, hx, hxy = uni
    t1 = hx + h_y - hxy
    if n_sel < 1 or p == 0:
        return np.array([], dtype=int), np.array([], dtype=float)
    XT = np.ascontiguousarray(Xd.T)
    used = np.zeros(p, dtype=bool)
    order, J = [], []
    i0 = int(np.argmax(t1))
    used[i0] = True
    order.append(i0)
    J.append(float(t1[i0]))
    # IMPORTANT: I(f;y|s) can exceed I(f;y), so the marginal score is not an
    # upper bound.  A valid and much tighter bound is obtained by evaluating
    # every candidate against the first selected feature once; the min over
    # evaluated features then only decreases.
    if n_sel > 1:
        max_vals = np.empty(p, dtype=float)
        for f in range(p):
            max_vals[f] = _cond_mi_one(XT, yd, i0, f, nb, nby, h_y, hx, hxy)
    else:
        max_vals = np.full(p, -1e7, dtype=float)
    score = t1 - max_vals
    last = np.ones(p, dtype=np.int32) if n_sel > 1 else np.zeros(p, dtype=np.int32)
    for _ in range(1, int(n_sel)):
        best_score = -np.inf
        best_f = -1
        cand_order = np.argsort(-score, kind="stable")
        for f in cand_order:
            f = int(f)
            if used[f]:
                continue
            # Upper bound before incorporating the newly selected features.
            if score[f] <= best_score:
                break
            for t in range(int(last[f]), len(order)):
                s = order[t]
                v = _cond_mi_one(XT, yd, s, f, nb, nby, h_y, hx, hxy)
                if v > max_vals[f]:
                    max_vals[f] = v
            last[f] = len(order)
            new_score = float(t1[f] - max_vals[f])
            score[f] = new_score
            if new_score > best_score:
                best_score = new_score
                best_f = f
        if best_f < 0:
            rem = np.where(~used)[0]
            if rem.size == 0:
                break
            best_f = int(rem[np.argmax(score[rem])])
            best_score = float(score[best_f])
        used[best_f] = True
        order.append(best_f)
        J.append(best_score)
    return np.asarray(order, dtype=int), np.asarray(J, dtype=float)


def cmim_greedy(Xd: np.ndarray, yd: np.ndarray, n_sel: int):
    """CMIM forward greedy (fast; value-equivalent to _cmim_greedy_ref)."""
    Xd = np.asarray(Xd)
    yd = np.asarray(yd)
    p = Xd.shape[1]
    nby = _y_bins(yd)
    h_y = _ent(yd, nby)
    XT, nb_col, order = _layout(Xd)
    blocks = _blocks(nb_col)
    hx, hxy = _uni_compact(XT, yd, nby, blocks)
    t1 = hx + h_y - hxy
    if n_sel < 1 or p == 0:
        return np.array([], dtype=int), np.array([], dtype=float)
    max_vals = -1e7 * np.ones(p)
    used = np.zeros(p, dtype=bool)
    sel_s = []
    order_out, J = [], []
    i0 = int(np.argmax(t1))
    used[i0] = True
    sel_s.append(i0)
    order_out.append(int(order[i0]))
    J.append(float(t1[i0]))
    t_start = time.time()
    for step in range(1, int(n_sel)):
        s = sel_s[-1]
        nb_s = int(nb_col[s])
        fs = XT[s]
        h_fsel = hx[s]
        h_fsel_y = hxy[s]
        for a, b, g in blocks:
            c2 = fs[None, :] * g + XT[a:b]
            h2 = _row_ent(c2, nb_s * g)
            h3 = _row_ent(c2 * nby + yd[None, :], nb_s * g * nby)
            v = (h_fsel + hx[a:b] - h2) - (h_fsel_y + hxy[a:b] - h3 - h_y)
            np.maximum(max_vals[a:b], v, out=max_vals[a:b])
        t = t1 - max_vals
        t[used] = -np.inf
        i = int(np.argmax(t))
        used[i] = True
        sel_s.append(i)
        order_out.append(int(order[i]))
        J.append(float(t[i]))
        if step % _PROGRESS == 0:
            log.info("[itb] cmim greedy %d/%d steps (%.1f s, %.2f s/step)",
                     step + 1, int(n_sel), time.time() - t_start,
                     (time.time() - t_start) / (step + 1))
    return np.asarray(order_out, dtype=int), np.asarray(J, dtype=float)


def disr_greedy(Xd: np.ndarray, yd: np.ndarray, n_sel: int):
    """DISR forward greedy (fast; value-equivalent to _disr_greedy_ref)."""
    Xd = np.asarray(Xd)
    yd = np.asarray(yd)
    p = Xd.shape[1]
    nby = _y_bins(yd)
    h_y = _ent(yd, nby)
    XT, nb_col, order = _layout(Xd)
    blocks = _blocks(nb_col)
    hx, hxy = _uni_compact(XT, yd, nby, blocks)
    t1 = hx + h_y - hxy
    if n_sel < 1 or p == 0:
        return np.array([], dtype=int), np.array([], dtype=float)
    sumv = np.zeros(p)
    sum2 = np.zeros(p)
    used = np.zeros(p, dtype=bool)
    sel_s = []
    order_out, J = [], []
    i0 = int(np.argmax(t1))
    used[i0] = True
    sel_s.append(i0)
    order_out.append(int(order[i0]))
    J.append(float(t1[i0]))
    t_start = time.time()
    for step in range(1, int(n_sel)):
        s = sel_s[-1]
        nb_s = int(nb_col[s])
        fs = XT[s]
        h_fsel = hx[s]
        h_fsel_y = hxy[s]
        for a, b, g in blocks:
            c2 = fs[None, :] * g + XT[a:b]
            h2 = _row_ent(c2, nb_s * g)
            h3 = _row_ent(c2 * nby + yd[None, :], nb_s * g * nby)
            t2 = h_y - h_fsel_y + h2 + h_fsel_y - h3
            t3 = np.maximum(h3, 1e-12)
            sumv[a:b] += t2 / t3
            sum2[a:b] += 1.0 + h_fsel + hx[a:b] - h2
        sc = sumv / sum2
        sc[used] = -np.inf
        i = int(np.argmax(sc))
        used[i] = True
        sel_s.append(i)
        order_out.append(int(order[i]))
        J.append(float(sc[i]))
        if step % _PROGRESS == 0:
            log.info("[itb] disr greedy %d/%d steps (%.1f s, %.2f s/step)",
                     step + 1, int(n_sel), time.time() - t_start,
                     (time.time() - t_start) / (step + 1))
    return np.asarray(order_out, dtype=int), np.asarray(J, dtype=float)
