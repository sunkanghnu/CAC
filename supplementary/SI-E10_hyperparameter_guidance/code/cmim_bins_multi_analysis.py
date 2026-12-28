"""Readout for the two replication datasets, on the same pre-registered terms
as cmim_bins_analysis.py (Heart Disease).

For every (dataset, k): within-grid Spearman/Kendall between CAC and TA,
the bin count selected by max CAC, TA percentile at that bin count, random-bin
baseline, and paired-bootstrap CI for the two decision contrasts:

    max-CAC bins  vs  current production default (auto)
    max-CAC bins  vs  former fixed DEFAULT_BINS = 10

One model/sample flip = 1/(n_test * 5).  Heart Disease results are read from
the existing files and merged into a single cross-dataset summary (no refit).
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, kendalltau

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

import mrmr_alpha_accuracy as M  # noqa: E402
from cmim_bins_multi import auto_bins  # noqa: E402

B = 20000
SEED = 20261114
DEFAULT_FIXED = 10


def main():
    grid = pd.read_csv(os.path.join(HERE, "cmim_bins_multi_grid.csv"))
    cfg = M.Config()
    exps, data = {}, {}
    for ds in sorted(grid.dataset.unique()):
        exp = M.make_exp(cfg, ds)
        exps[ds] = exp
        d = exp.ds
        data[ds] = (np.asarray(d.X_train), np.asarray(d.y_train),
                    np.asarray(d.X_test), np.asarray(d.y_test))

    correctness_cache = {}

    def correctness(ds, S):
        key = (ds, tuple(S))
        if key in correctness_cache:
            return correctness_cache[key]
        exp = exps[ds]
        Xtr, ytr, Xte, yte = data[ds]
        out = np.zeros(len(yte))
        for _n, m in exp.models.items():
            m.fit(Xtr[:, S], ytr)
            out += (m.predict(Xte[:, S]) == yte).astype(float)
        out /= len(exp.models)
        correctness_cache[key] = out
        return out

    rows, boots, mech = [], [], []
    rng = np.random.default_rng(SEED)
    print("%-11s %-4s %8s %8s %8s %8s %9s %9s %9s"
          % ("dataset", "k", "rho", "tau", "argCAC", "argTA",
             "pct(maxCAC)", "rand>10", "flip"),
          flush=True)
    for (ds, k), g in grid.groupby(["dataset", "k"]):
        g = g.sort_values("n_bins")
        n_test = len(data[ds][3])
        nb_auto = auto_bins(n_test)
        rho = spearmanr(g.CAC, g.TA).statistic
        tau = kendalltau(g.CAC, g.TA).statistic
        nb_cac = int(g.loc[g.CAC.idxmax(), "n_bins"])
        nb_ta = int(g.loc[g.TA.idxmax(), "n_bins"])
        v = float(g[g.n_bins == nb_cac].TA.iloc[0])
        pct = 100.0 * (np.sum(g.TA < v)
                       + 0.5 * np.sum(np.isclose(g.TA, v))) / len(g)
        ta_auto = float(g[g.n_bins == nb_auto].TA.iloc[0])
        ta10 = float(g[g.n_bins == DEFAULT_FIXED].TA.iloc[0])
        rand_beat = float(np.mean(g.TA > ta10))
        flip = 1.0 / (n_test * len(exps[ds].models))
        rows.append(dict(
            dataset=ds, k=k, n_test=n_test, auto_bins=nb_auto,
            n_bins_grid=len(g), spearman=rho, kendall=tau,
            n_bins_max_CAC=nb_cac, n_bins_max_TA=nb_ta,
            CAC_at_auto=float(g[g.n_bins == nb_auto].CAC.iloc[0]),
            CAC_at_10=float(g[g.n_bins == 10].CAC.iloc[0]),
            CAC_at_20=float(g[g.n_bins == 20].CAC.iloc[0]),
            TA_at_auto=ta_auto, TA_at_10=ta10, TA_at_max_CAC=v,
            delta_TA_maxCAC_minus_auto=v - ta_auto,
            delta_TA_maxCAC_minus_10=v - ta10,
            TA_pct_at_max_CAC=pct,
            random_bin_mean_TA=float(g.TA.mean()),
            random_bin_P_beat_10=rand_beat,
            one_flip=flip,
            rows_per_triple_bin_at_CACmax=n_test / (nb_cac ** 2 * 2),
            delta_TA_prod_order=float(
                g[g.n_bins == nb_cac].TA_production_order.iloc[0]
                - g[g.n_bins == 10].TA_production_order.iloc[0])))
        print("%-11s %-4d %+8.3f %+8.3f %8d %8d %8.1f%% %8.1f%% %.6f"
              % (ds, k, rho, tau, nb_cac, nb_ta, pct, 100 * rand_beat, flip),
              flush=True)

        S_best = np.array([int(x) for x in
                           g[g.n_bins == nb_cac].subset_sorted.iloc[0].split(",")])
        idx = rng.integers(0, n_test, size=(B, n_test), dtype=np.int32)
        c_best = correctness(ds, S_best)
        for label, base, ta_base in (("auto=%d" % nb_auto, nb_auto, ta_auto),
                                     ("fixed=10", 10, ta10)):
            if base == nb_cac:
                boots.append(dict(dataset=ds, k=k, contrast="maxCAC_vs_" + label,
                                  delta_point=0.0, ci_low=0.0, ci_high=0.0,
                                  p_two_sided=1.0,
                                  checked_against_grid=float(
                                      abs(0.0 - (v - ta_base)))))
                continue
            S_b = np.array([int(x) for x in
                            g[g.n_bins == base].subset_sorted.iloc[0].split(",")])
            diff = c_best - correctness(ds, S_b)
            boot = diff[idx].mean(axis=1)
            lo, hi = np.quantile(boot, [0.025, 0.975])
            boots.append(dict(
                dataset=ds, k=k, contrast="maxCAC_vs_" + label,
                delta_point=float(diff.mean()), ci_low=float(lo),
                ci_high=float(hi),
                p_two_sided=float(min(1.0, 2 * min((boot <= 0).mean(),
                                                   (boot >= 0).mean()))),
                checked_against_grid=float(abs(diff.mean() - (v - ta_base)))))
        # mechanism: rows per three-way bin at each grid point
        for r in g.itertuples():
            mech.append(dict(dataset=ds, k=k, n_bins=int(r.n_bins),
                             rows_per_triple_bin=n_test / (r.n_bins ** 2 * 2),
                             CAC=float(r.CAC), TA=float(r.TA)))

    a = pd.DataFrame(rows)
    b = pd.DataFrame(boots)
    m = pd.DataFrame(mech)
    a.to_csv(os.path.join(HERE, "cmim_bins_multi_analysis.csv"), index=False)
    b.to_csv(os.path.join(HERE, "cmim_bins_multi_bootstrap.csv"), index=False)
    m.to_csv(os.path.join(HERE, "cmim_bins_multi_mechanism.csv"), index=False)

    print("\n=== paired bootstrap (sorted column order) ===", flush=True)
    print(b.to_string(index=False, float_format=lambda v: "%.5f" % v),
          flush=True)

    # ---- cross-dataset summary, Heart Disease read from existing outputs ----
    heart_a = pd.read_csv(os.path.join(HERE, "cmim_bins_analysis.csv"))
    heart_b = pd.read_csv(os.path.join(HERE, "cmim_bins_bootstrap.csv"))
    hb = heart_b.rename(columns={"delta_point": "delta_point",
                                 "p_two_sided": "p_two_sided"})
    hb.insert(0, "dataset", "heart_disease")
    hb["contrast"] = "maxCAC_vs_fixed=10"   # CAC argmax is 3 at all 6 k levels
    allb = pd.concat([hb[["dataset", "k", "contrast", "delta_point",
                          "ci_low", "ci_high", "p_two_sided"]],
                      b[["dataset", "k", "contrast", "delta_point",
                         "ci_low", "ci_high", "p_two_sided"]]],
                     ignore_index=True)

    summary = []
    for ds, g in a.groupby("dataset"):
        n_test = int(g.n_test.iloc[0])
        sub = allb[(allb.dataset == ds)
                   & (allb.contrast.str.contains("fixed=10"))]
        summary.append(dict(
            dataset=ds, n_test=n_test, auto_bins=int(g.auto_bins.iloc[0]),
            n_k=len(g),
            maxCAC_bins=";".join(map(str, sorted(g.n_bins_max_CAC.unique()))),
            maxCAC_equals_auto=bool((g.n_bins_max_CAC == g.auto_bins).all()),
            mean_rho=float(g.spearman.mean()),
            mean_TA_pct=float(g.TA_pct_at_max_CAC.mean()),
            mean_delta_vs_10=float(sub.delta_point.mean()),
            n_sig_vs_10=int(((sub.p_two_sided < 0.05)
                             & (sub.delta_point > 0)).sum()),
            n_positive_vs_10=int((sub.delta_point > 0).sum()),
            CAC_at_20_min=float(g.CAC_at_20.min()),
            CAC_at_20_max=float(g.CAC_at_20.max())))
    # heart row
    hsub = allb[(allb.dataset == "heart_disease")
                & (allb.contrast.str.contains("fixed=10"))]
    summary.insert(0, dict(
        dataset="heart_disease", n_test=179, auto_bins=3,
        n_k=len(heart_a), maxCAC_bins="3",
        maxCAC_equals_auto=True,
        mean_rho=float(heart_a.spearman.mean()),
        mean_TA_pct=float(heart_a.TA_pct_at_max_CAC.mean()),
        mean_delta_vs_10=float(hsub.delta_point.mean()),
        n_sig_vs_10=int(((hsub.p_two_sided < 0.05)
                         & (hsub.delta_point > 0)).sum()),
        n_positive_vs_10=int((hsub.delta_point > 0).sum()),
        CAC_at_20_min=float(heart_a.CAC_at_20.min()),
        CAC_at_20_max=float(heart_a.CAC_at_20.max())))
    s = pd.DataFrame(summary)
    s.to_csv(os.path.join(HERE, "cmim_bins_cross_dataset.csv"), index=False)
    print("\n=== cross-dataset summary ===", flush=True)
    print(s.to_string(index=False, float_format=lambda v: "%.4f" % v),
          flush=True)
    print("\ngrid consistency max|delta-check| = %.3g"
          % float(b.checked_against_grid.max()), flush=True)


if __name__ == "__main__":
    main()
