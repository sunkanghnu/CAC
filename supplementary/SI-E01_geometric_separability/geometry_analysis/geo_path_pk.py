"""Trajectory version of p(k): geometric percentile of the criterion-selected top-k subset
among the 200 random subsets at the same k.

Why percentile instead of absolute silhouette:
  Geometric values change with k (distance concentration, subset composition and random
  baseline drift), so absolute values are not comparable across k;
  within a fixed k the percentile is dimensionless and comparable across k.
  p = 100 means the subset is the most separable of the 200 same-size random subsets;
  p = 50 means it is indistinguishable from the random median.

Output: results/geometry_analysis/pk_<ds>.csv
"""
from __future__ import annotations

import os
import sys
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score
from joblib import Parallel, delayed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fseval.config import Config
from fseval.methods import build_selectors
from geometry_analysis import geo_metrics as G

CRIT = ["anova_f", "mrmr", "fcbf", "disr", "relieff", "ndfs"]
CAP = 2500


def sil_of(X, idx, y, cap=CAP, seed=0):
    sub = X[:, idx]
    if cap and sub.shape[0] > cap:
        rng = np.random.default_rng(seed)
        rows = rng.choice(sub.shape[0], cap, replace=False)
        sub, y = sub[rows], y[rows]
    return float(silhouette_score(sub, y))


def sil_batch(X, y, subsets, cap, seed0):
    return np.array(Parallel(n_jobs=18)(
        delayed(sil_of)(X, s, y, cap, seed0 + i) for i, s in enumerate(subsets)))


def pctile(ref, v):
    return 100.0 * (np.sum(ref < v) + 0.5 * np.sum(ref == v)) / len(ref)


def run(cfg, ds):
    _, _, _, X_tr, y_tr, X_org, _ = G.load_dataset(cfg, ds)
    hd = cfg.experiment["highdim"]
    ncl = len(np.unique(y_tr))
    cells = pd.read_csv(os.path.join("results", "geometry_analysis", f"geo_cells_{ds}.csv"))
    ks = sorted(cells.k.unique())

    rows = []
    for k in ks:
        fsr = float(cells[cells.k == k].fsr.iloc[0])
        sp = os.path.join("cache", f"{ds}__rawtrain-v1", "subsets",
                          f"classification_k{k}_q200_s42.npy")
        subsets = np.load(sp)
        cache_sil = os.path.join("results", "geometry_analysis", f"sil_rand_{ds}_k{k}.npy")
        if os.path.exists(cache_sil):
            sil_rand = np.load(cache_sil)
        else:
            sil_rand = sil_batch(X_tr, y_tr, subsets, CAP, 1000)
            np.save(cache_sil, sil_rand)
        m0, m1 = np.nanmin(sil_rand), np.nanmax(sil_rand)
        print(f"[{ds}] k={k} fsr={fsr:.3f} rand sil mean={np.nanmean(sil_rand):.4f} "
              f"range=[{m0:.4f}, {m1:.4f}]")

        for m in CRIT:
            sel = build_selectors(cfg, "classification", [m])[0]
            idx = G.selected_indices(sel, X_tr, y_tr, X_org, k, hd, ncl)
            s = sil_of(X_tr, idx, y_tr, cap=0)
            c = cells[cells.method == m]
            cac = float(c[c.k == k].cac.iloc[0]) if len(c) else np.nan
            rbp = float(c[c.k == k].rbp.iloc[0]) if len(c) else np.nan
            rows.append({"dataset": ds, "method": m, "k": int(k), "fsr": round(fsr, 4),
                         "p_pct": round(pctile(sil_rand, s), 2), "sil_sel": round(s, 5),
                         "sil_rand_mean": round(float(np.nanmean(sil_rand)), 5),
                         "sil_rand_max": round(float(np.nanmax(sil_rand)), 5),
                         "excess": round(s - float(np.nanmean(sil_rand)), 5),
                         "cac": round(cac, 4), "rbp": round(rbp, 2)})
    df = pd.DataFrame(rows)
    out = os.path.join("results", "geometry_analysis", f"pk_{ds}.csv")
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(df.pivot(index="k", columns="method", values="p_pct").to_string())
    print("saved", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["spambase", "student_success"])
    a = ap.parse_args()
    cfg = Config()
    for ds in a.datasets:
        run(cfg, ds)
