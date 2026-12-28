"""CMIM bin-count grid on additional small classification datasets.

Exact replication of the pre-registered Heart Disease protocol
(cmim_bins_grid.py): for each n_bins in 2..20 and each q=200 k level,

  criterion side : production CmimSelector.criterion() on the same q=200
                   random subsets -> CAC (per-model Spearman, 5-model mean)
  selection side : the SAME n_bins drives X_train discretisation and the CMIM
                   greedy ranking; top-k subset -> 5-model mean test OA (TA)

Both column-order conventions are kept: CAC's a(S) is defined on SORTED
subsets, the production fsacc cache fits the raw SELECTION order.  Sorted is
the primary readout.

Difference vs the single-dataset script: one CmimSelector is built per n_bins
and reused across all k levels, so the expensive entropy table is built once
per n_bins instead of once per (n_bins, k).  Numerically identical.

Nothing in experiment/cache or experiment/results is modified.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

def _find_experiment_root(start):
    """Locate the directory containing the fseval package."""
    starts = [os.path.abspath(start)]
    env = os.environ.get("CAC_PROJECT_ROOT")
    if env:
        starts.insert(0, os.path.abspath(env))
    for base in starts:
        cur = base
        while True:
            if os.path.isdir(os.path.join(cur, "fseval")):
                return cur
            nested = os.path.join(cur, "experiment")
            if os.path.isdir(os.path.join(nested, "fseval")):
                return nested
            parent = os.path.dirname(cur)
            if parent == cur:
                break
            cur = parent
    raise RuntimeError("fseval package not found from %s" % start)


HERE = os.path.dirname(os.path.abspath(__file__))
NM = os.path.dirname(HERE)
ROOT = _find_experiment_root(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, NM)

import mrmr_alpha_accuracy as M  # noqa: E402 (chdir into experiment/)
from fseval.methods.cmim import CmimSelector  # noqa: E402
from fseval import evaluation as ev  # noqa: E402

GRID = list(range(2, 21))
DEFAULT_FIXED = 10          # pre-fix DEFAULT_BINS in the criterion side
DS_LIST = ["sonar", "spambase"]
OUTDIR = HERE


class _Stats:
    """Minimal SharedStats stand-in: disable shared table caching."""
    _cache = None
    _ns = ""


def auto_bins(n):
    return int(np.clip(round((0.20 * n) ** (1.0 / 3.0)), 3, 10))


def blocks_for(exp, ds):
    """q=200 random subsets and their per-model accuracy matrix, per k."""
    base = os.path.join(ROOT, "cache")
    hits = sorted(glob.glob(os.path.join(base, ds + "__*")))
    cache = hits[-1] if hits else os.path.join(base, ds)
    out = {}
    for fn in sorted(os.listdir(os.path.join(cache, "subsets"))):
        if not (fn.startswith("classification_k")
                and fn.endswith("_q200_s42.npy")):
            continue
        k = int(fn.split("_k")[1].split("_q")[0])
        subs = np.load(os.path.join(cache, "subsets", fn))
        # one (q,) array per model: stack all five into (q, n_models)
        cand = sorted(glob.glob(os.path.join(
            cache, "baseline", "classification_k%d_q200_s42_*.npy" % k)))
        if not cand:
            print("[warn] baseline missing for k=%d, skipped" % k, flush=True)
            continue
        acc_mat = np.column_stack([np.load(f).reshape(-1) for f in cand])
        out[k] = (subs, acc_mat.mean(axis=1), acc_mat)
    return out


def make_criterion(nb, X_metric, y_metric, task):
    """One selector per n_bins, reused across k (entropy table built once)."""
    sel = CmimSelector({"crit_n_bins": nb}).with_highdim({}, task)
    sel._metric_rows = int(X_metric.shape[0])
    st = _Stats()

    def col_of(subsets):
        return np.asarray(
            [sel.criterion(st, X_metric, y_metric, None, s) for s in subsets],
            dtype=float)

    return sel, col_of


def ranking(nb, Xtr, ytr, p, n_metric, task):
    sel = CmimSelector({"crit_n_bins": nb})
    sel._metric_rows = int(n_metric)
    sel.fit(Xtr, ytr, max_k=p - 1, task=task, num_clusters=2)
    return np.asarray(sel.ranking, dtype=int)


def fit_ta(exp, Xtr, ytr, Xte, yte, S):
    vals = []
    for _n, m in exp.models.items():
        m.fit(Xtr[:, S], ytr)
        vals.append(accuracy_score(yte, m.predict(Xte[:, S])))
    return float(np.mean(vals))


def probe(exp, ds, blocks):
    d = exp.ds
    Xtr, ytr = np.asarray(d.X_train), np.asarray(d.y_train)
    Xte, yte = np.asarray(d.X_test), np.asarray(d.y_test)
    p = Xtr.shape[1]
    ks = sorted(blocks)
    nb_auto = auto_bins(len(yte))
    print("[%s] p=%d n_train=%d n_test=%d models=%s"
          % (ds, p, len(ytr), len(yte), list(exp.models)), flush=True)
    print("[%s] auto_bins(n_test)=%d ; q=200 k=%s ; grid=%s"
          % (ds, nb_auto, ks, GRID), flush=True)

    # criterion side: reproduce production cache at one k
    k0 = ks[0]
    subs, _am, acc_mat = blocks[k0]
    t0 = time.perf_counter()
    _sel, col_of = make_criterion("auto", Xte, yte, "classification")
    col = col_of(subs)
    t_table = time.perf_counter() - t0
    base = os.path.join(ROOT, "cache")
    hits = sorted(glob.glob(os.path.join(base, ds + "__*")))
    cache = hits[-1] if hits else os.path.join(base, ds)
    _prod = sorted(glob.glob(os.path.join(
        cache, "metrics", "metric_cmim_*_classification_k%d_q200_s42.npy" % k0)))
    diff = (float(np.abs(col - np.load(_prod[0])).max())
            if _prod else float("nan"))
    sp = ev.compute_cac(acc_mat, col[:, None], [1.0])[0]
    print("[probe] |criterion(auto) - production metric| max = %.3g" % diff,
          flush=True)
    print("[probe] CAC(auto,k=%d) = %.4f ; one (nb,k) column = %.2f s"
          % (k0, sp.mean(), t_table), flush=True)
    assert not np.isnan(diff) and diff < 1e-9, \
        "criterion side does not reproduce production cache"

    # cost of the most expensive bin count (largest table)
    t0 = time.perf_counter()
    _sel20, col20_of = make_criterion(GRID[-1], Xte, yte, "classification")
    col20_of(subs[:10])
    t20 = time.perf_counter() - t0
    print("[probe] nb=20 table + 10 subsets = %.2f s -> estimated full grid "
          "criterion side ~ %.1f min"
          % (t20, t20 / 10 * 200 * len(GRID) * len(ks) / 60), flush=True)

    # selection side: reproduce production fsacc at the same k
    r = ranking("auto", Xtr, ytr, p, len(yte), "classification")
    S_order = np.asarray(r[:k0], dtype=int)
    ta_sorted = fit_ta(exp, Xtr, ytr, Xte, yte, np.sort(S_order))
    ta_order = fit_ta(exp, Xtr, ytr, Xte, yte, S_order)
    # per-model fsacc files: stack all five, matching fit_ta's 5-model mean
    fsdir = os.path.join(cache, "fsacc")
    cand = sorted(glob.glob(os.path.join(fsdir, "cmim_*_k%d_*.npy" % k0)))
    prod = float(np.concatenate([np.ravel(np.load(f)) for f in cand]).mean()) \
        if cand else float("nan")
    print("[probe] TA sorted=%.6f  TA selection-order=%.6f  "
          "production fsacc=%.6f  |order-prod|=%.3g"
          % (ta_sorted, ta_order, prod, abs(ta_order - prod)), flush=True)


def run(exp, ds, blocks):
    d = exp.ds
    Xtr, ytr = np.asarray(d.X_train), np.asarray(d.y_train)
    Xte, yte = np.asarray(d.X_test), np.asarray(d.y_test)
    p = Xtr.shape[1]
    ks = sorted(blocks)
    nb_auto = auto_bins(len(yte))
    print("\n===== %s : p=%d n_test=%d auto_bins=%d k=%s ====="
          % (ds, p, len(yte), nb_auto, ks), flush=True)

    ta_cache = {}

    def ta_of(S_order, k):
        key = (tuple(S_order), k)
        if key in ta_cache:
            return ta_cache[key]
        S_sorted = np.sort(S_order)
        ta_sorted = fit_ta(exp, Xtr, ytr, Xte, yte, S_sorted)
        ta_order = (ta_sorted if np.array_equal(S_order, S_sorted)
                    else fit_ta(exp, Xtr, ytr, Xte, yte,
                                np.asarray(S_order, dtype=int)))
        ta_cache[key] = (ta_sorted, ta_order)
        return ta_sorted, ta_order

    rows = []
    t_start = time.perf_counter()
    for nb in GRID:
        t0 = time.perf_counter()
        r = ranking(nb, Xtr, ytr, p, len(yte), "classification")
        _sel, col_of = make_criterion(nb, Xte, yte, "classification")
        for k in ks:
            S_order = np.asarray(r[:k], dtype=int)
            subs, _am, acc_mat = blocks[k]
            col = col_of(subs)
            sp, kd, _spp, _kdp = ev.compute_cac(acc_mat, col[:, None], [1.0])
            ta_sorted, ta_order = ta_of(S_order, k)
            rows.append(dict(dataset=ds, n_bins=nb, k=k,
                             CAC=float(sp.mean()), kendall=float(kd.mean()),
                             TA=ta_sorted, TA_production_order=ta_order,
                             subset_sorted=",".join(map(str, np.sort(S_order))),
                             subset_selection_order=",".join(map(str, S_order))))
        cur = [x for x in rows
               if x["n_bins"] == nb and x["k"] == ks[0]][0]
        print("  nb=%2d  %.1fs  CAC(k=%d)=%+.4f  TA(k=%d)=%.4f"
              % (nb, time.perf_counter() - t0, ks[0], cur["CAC"],
                 ks[0], cur["TA"]), flush=True)
    out = pd.DataFrame(rows)
    path = os.path.join(OUTDIR, "cmim_bins_grid_%s.csv" % ds)
    out.to_csv(path, index=False)
    print("[%s] -> %s (%d rows) in %.1f min"
          % (ds, path, len(out), (time.perf_counter() - t_start) / 60),
          flush=True)

    # pre-registered decision readout, all cells reported
    summary = []
    for k in ks:
        g = out[out.k == k]
        best = int(g.loc[g.CAC.idxmax(), "n_bins"])
        for label, base in (("auto=%d" % nb_auto, nb_auto),
                            ("fixed=10", DEFAULT_FIXED)):
            b = g[g.n_bins == base].iloc[0]
            x = g[g.n_bins == best].iloc[0]
            summary.append(dict(
                dataset=ds, k=k, default=label, default_n_bins=base,
                CAC_default=b.CAC, TA_default=b.TA,
                n_bins_at_max_CAC=best,
                CAC_at_max_CAC=x.CAC, TA_at_max_CAC=x.TA,
                delta_TA=x.TA - b.TA,
                delta_TA_prod_order=(x.TA_production_order
                                     - b.TA_production_order),
                delta_CAC=x.CAC - b.CAC,
                success=bool(x.TA > b.TA)))
    s = pd.DataFrame(summary)
    print(s.to_string(index=False, float_format=lambda v: "%.4f" % v),
          flush=True)
    return out, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--dataset", default=None,
                    help="run one dataset; default runs all")
    a = ap.parse_args()
    targets = [a.dataset] if a.dataset else DS_LIST
    cfg = M.Config()
    all_out, all_sum = [], []
    for ds in targets:
        exp = M.make_exp(cfg, ds)
        blocks = blocks_for(exp, ds)
        if a.probe:
            probe(exp, ds, blocks)
            continue
        out, s = run(exp, ds, blocks)
        all_out.append(out)
        all_sum.append(s)
    if not a.probe:
        pd.concat(all_out, ignore_index=True).to_csv(
            os.path.join(OUTDIR, "cmim_bins_multi_grid.csv"), index=False)
        pd.concat(all_sum, ignore_index=True).to_csv(
            os.path.join(OUTDIR, "cmim_bins_multi_decision.csv"), index=False)
        print("\n-> cmim_bins_multi_grid.csv / cmim_bins_multi_decision.csv",
              flush=True)


if __name__ == "__main__":
    main()
