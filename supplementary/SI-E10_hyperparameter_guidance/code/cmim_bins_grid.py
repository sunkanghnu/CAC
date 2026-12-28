"""CMIM bin-count grid: does choosing n_bins by max CAC improve downstream TA?

Heart Disease, one fixed train/test split. For every n_bins in the grid:

  criterion side : the production CmimSelector.criterion() is evaluated on the
                   same q=200 random subsets used by the paper -> CAC(n_bins)
                   (per-model Spearman, averaged over the 5 task models).
  selection side : the SAME n_bins drives discretisation of X_train and the
                   CMIM greedy ranking; the top-k subset is selected and its
                   5-model mean test OA (TA) is measured.

Both "default" readings are reported explicitly:
  - n_bins=3  : current production default, crit_n_bins="auto" with n_test=179
  - n_bins=10 : the former fixed DEFAULT_BINS (the pre-fix criterion side)

Nothing in experiment/cache or experiment/results is modified.
"""
from __future__ import annotations
import argparse
import itertools
import os
import sys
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
sys.path.insert(0, ROOT)
sys.path.insert(0, NM)

import mrmr_alpha_accuracy as M  # noqa: E402 (chdir into experiment/)
from fseval.methods.cmim import CmimSelector  # noqa: E402
from fseval import evaluation as ev  # noqa: E402

_BASE_CACHE = os.path.join(ROOT, "cache")
_hits = sorted(__import__("glob").glob(os.path.join(_BASE_CACHE, "heart_disease__*")))
CACHE = _hits[-1] if _hits else os.path.join(_BASE_CACHE, "heart_disease")
LANDSCAPE = os.path.join(NM, "mrmr_alpha", "full_landscape_acc_k8.npy")
GRID = list(range(2, 21))
DEFAULT_AUTO = 3          # clip(round((0.2*179)**(1/3)), 3, 10)
DEFAULT_FIXED = 10        # pre-fix DEFAULT_BINS
OUT = os.path.join(HERE, "cmim_bins_grid.csv")


class _Stats:
    """Minimal SharedStats stand-in: disable shared table caching."""
    _cache = None
    _ns = ""


def auto_bins(n):
    return int(np.clip(round((0.20 * n) ** (1.0 / 3.0)), 3, 10))


def criterion_column(nb, X_metric, y_metric, subsets, task="classification"):
    sel = CmimSelector({"crit_n_bins": nb}).with_highdim({}, task)
    sel._metric_rows = int(X_metric.shape[0])
    st = _Stats()
    return sel, np.array([sel.criterion(st, X_metric, y_metric, None, s)
                          for s in subsets], dtype=float)


def ranking(nb, Xtr, ytr, p, n_metric, task="classification"):
    sel = CmimSelector({"crit_n_bins": nb})
    sel._metric_rows = int(n_metric)
    sel.fit(Xtr, ytr, max_k=p - 1, task=task, num_clusters=2)
    return np.asarray(sel.ranking, dtype=int)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true",
                    help="verify the production criterion/accuracy alignment")
    a = ap.parse_args()

    cfg = M.Config()
    exp = M.make_exp(cfg, M.DS)
    d = exp.ds
    Xtr = np.asarray(d.X_train)
    ytr = np.asarray(d.y_train)
    Xte = np.asarray(d.X_test)
    yte = np.asarray(d.y_test)
    p = Xtr.shape[1]
    blocks = M.load_blocks()
    ks = sorted(k for k, (s, _am, _mat) in blocks.items() if len(s) == 200)
    print("p=%d n_train=%d n_test=%d models=%s"
          % (p, len(ytr), len(yte), list(exp.models)), flush=True)
    print("auto_bins(n_test)=%d ; q=200 k levels=%s ; grid=%s"
          % (auto_bins(len(yte)), ks, GRID), flush=True)

    # ---- production alignment check on k=8 ---------------------------------
    k0 = 8
    subs, _am, acc_mat = blocks[k0]
    _, col_auto = criterion_column("auto", Xte, yte, subs)
    _prod = sorted(__import__("glob").glob(os.path.join(
        CACHE, "metrics", "metric_cmim_*_classification_k8_q200_s42.npy")))
    assert _prod, "production cmim metric for k=8 not found"
    prod = np.load(_prod[0])
    diff = float(np.abs(col_auto - prod).max())
    sp = ev.compute_cac(acc_mat, col_auto[:, None], [1.0])[0]
    print("[probe] |criterion(auto) - production metric| max = %.3g" % diff,
          flush=True)
    print("[probe] CAC(auto, k=8) per-model mean = %.4f  (cells=%s)"
          % (sp.mean(), np.round(sp.ravel(), 4).tolist()), flush=True)
    assert diff < 1e-9, "criterion side does not reproduce production cache"
    _fs = sorted(__import__("glob").glob(os.path.join(CACHE, "fsacc", "cmim_*_k8_*.npy")))
    assert _fs, "production cmim fsacc for k=8 not found"
    fsacc = np.concatenate([np.ravel(np.load(f)) for f in _fs])
    print("[probe] production fsacc(k=8) = %s  mean %.6f"
          % (np.round(np.ravel(fsacc), 5).tolist(),
             np.ravel(fsacc).mean()), flush=True)
    if a.probe:
        r = ranking("auto", Xtr, ytr, p, len(yte))
        S = np.sort(r[:k0])
        vals = []
        for _n, m in exp.models.items():
            m.fit(Xtr[:, S], ytr)
            vals.append(accuracy_score(yte, m.predict(Xte[:, S])))
        print("[probe] reproduced TA(auto,k=8) = %.6f  subset=%s"
              % (np.mean(vals), ",".join(map(str, S))), flush=True)
        print("[probe] |TA - production fsacc mean| = %.3g"
              % abs(np.mean(vals) - np.ravel(fsacc).mean()), flush=True)
        if os.path.exists(LANDSCAPE):
            S_all = np.array(list(itertools.combinations(range(p), k0)))
            lut = {tuple(x): i for i, x in enumerate(S_all)}
            la = np.load(LANDSCAPE).mean(axis=1)[lut[tuple(S)]]
            print("[probe] exact landscape a(S) = %.6f  |diff| = %.3g"
                  % (la, abs(la - np.mean(vals))), flush=True)
        return

    # ---- full grid --------------------------------------------------------
    landscape = None
    lut = None
    if os.path.exists(LANDSCAPE):
        S_all = np.array(list(itertools.combinations(range(p), k0)))
        lut = {tuple(x): i for i, x in enumerate(S_all)}
        landscape = np.load(LANDSCAPE).mean(axis=1)
        print("[landscape] exact k=8 accuracy loaded (n=%d, oracle %.6f)"
              % (len(landscape), landscape.max()), flush=True)

    ta_cache = {}
    def fit_ta(S):
        vals = []
        for _n, m in exp.models.items():
            m.fit(Xtr[:, S], ytr)
            vals.append(accuracy_score(yte, m.predict(Xte[:, S])))
        return float(np.mean(vals))

    def ta_of(S_order, k):
        """Return (TA_sorted, TA_production_order).

        CAC's a(S) is defined on SORTED subsets (verified against the q=200
        baseline cache and the exact k=8 landscape).  The production fsacc
        cache instead fits the model on the raw SELECTION order, so RFC/DST
        see different column positions.  Both are reported; TA_sorted is the
        primary readout because it removes column order as a confound.
        """
        key = (tuple(S_order), k)
        if key in ta_cache:
            return ta_cache[key]
        S_sorted = np.sort(S_order)
        ta_sorted = fit_ta(S_sorted)
        if k == k0 and landscape is not None:
            la = float(landscape[lut[tuple(S_sorted)]])
            assert abs(la - ta_sorted) < 1e-12, (S_sorted, la, ta_sorted)
        ta_prod = (ta_sorted if np.array_equal(S_order, S_sorted)
                   else fit_ta(np.asarray(S_order, dtype=int)))
        ta_cache[key] = (ta_sorted, ta_prod)
        return ta_sorted, ta_prod

    rows = []
    for nb in GRID:
        r = ranking(nb, Xtr, ytr, p, len(yte))
        for k in ks:
            S_order = np.asarray(r[:k], dtype=int)
            sub, _am, acc_mat = blocks[k]
            _, col = criterion_column(nb, Xte, yte, sub)
            sp, kd, _spp, _kdp = ev.compute_cac(acc_mat, col[:, None], [1.0])
            ta_sorted, ta_prod = ta_of(S_order, k)
            rows.append(dict(n_bins=nb, k=k, CAC=float(sp.mean()),
                             kendall=float(kd.mean()), TA=ta_sorted,
                             TA_production_order=ta_prod,
                             subset_sorted=",".join(map(str, np.sort(S_order))),
                             subset_selection_order=",".join(
                                 map(str, S_order))))
        cur = [x for x in rows if x["n_bins"] == nb and x["k"] == k0][0]
        print("  n_bins=%2d done  CAC(k=8)=%+.4f  TA(k=8)=%.4f  "
              "TA(prod order)=%.4f"
              % (nb, cur["CAC"], cur["TA"], cur["TA_production_order"]),
              flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False)
    print("\n-> %s  (%d rows)" % (OUT, len(out)), flush=True)

    # ---- decision readout: pre-registered, all cells reported -------------
    print("\n=== decision readout (all %d (n_bins,k) cells reported) ==="
          % len(out), flush=True)
    summary = []
    for k in ks:
        g = out[out.k == k]
        best = int(g.loc[g.CAC.idxmax(), "n_bins"])
        for label, base in (("auto=3", DEFAULT_AUTO),
                            ("fixed=10", DEFAULT_FIXED)):
            b = g[g.n_bins == base].iloc[0]
            x = g[g.n_bins == best].iloc[0]
            summary.append(dict(k=k, default=label, default_n_bins=base,
                                CAC_default=b.CAC, TA_default=b.TA,
                                n_bins_at_max_CAC=best,
                                CAC_at_max_CAC=x.CAC, TA_at_max_CAC=x.TA,
                                delta_TA=x.TA - b.TA,
                                delta_TA_prod_order=(x.TA_production_order
                                                     - b.TA_production_order),
                                delta_CAC=x.CAC - b.CAC,
                                success=bool(x.TA > b.TA)))
    s = pd.DataFrame(summary)
    s.to_csv(os.path.join(HERE, "cmim_bins_decision.csv"), index=False)
    print(s.to_string(index=False, float_format=lambda v: "%.4f" % v),
          flush=True)
    print("\nsuccess cells: %d/%d"
          % (int(s.success.sum()), len(s)), flush=True)
    for k in ks:
        g = out[out.k == k].sort_values("n_bins")
        print("\n[k=%d] n_bins: CAC / TA" % k, flush=True)
        print("  " + "  ".join("%d:%.3f/%.4f" % (r.n_bins, r.CAC, r.TA)
                              for r in g.itertuples()), flush=True)


if __name__ == "__main__":
    main()
