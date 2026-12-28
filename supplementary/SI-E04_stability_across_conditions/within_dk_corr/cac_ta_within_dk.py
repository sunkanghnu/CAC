"""CAC <-> TA association at the correct comparison scale (zero recomputation).

Two confounders in the earlier pooled analysis:
  (1) TA is not comparable across datasets: dataset level differences dominate
      TA variance but not CAC variance;
  (2) pooling over k is invalid: TA generally increases with k while CAC
      decreases, which injects a spurious negative covariance.

The valid unit of comparison is one (dataset, k) cell, and the association is
*between methods* within that cell: do FSMs with a higher CAC also attain a
higher TA under the same evaluation condition?  k is represented by its rank
within a dataset (absolute k is itself not comparable across datasets).

Reads only cells_long.csv / unit_dataset_method.csv (production results).
"""
from __future__ import annotations

import os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, kendalltau

HERE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(HERE, "cells_long.csv"))
df["k_rank"] = df.groupby("dataset")["k"].rank(method="dense").astype(int)
old = pd.read_csv(os.path.join(HERE, "unit_dataset_method.csv"))


def rho(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 4 or np.std(x[ok]) == 0 or np.std(y[ok]) == 0:
        return np.nan
    return float(spearmanr(x[ok], y[ok]).statistic)


def tau(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 4:
        return np.nan
    return float(kendalltau(x[ok], y[ok]).statistic)


# method-level values: average over the 5 task models inside each (dataset, k)
u = (df.groupby(["task", "dataset", "k", "k_rank", "method", "supervised"],
                as_index=False)
       .agg(cac=("cac_spearman", "mean"), ta=("acc_raw", "mean"),
            rbp=("rbp", "mean")))
assert (u.groupby(["dataset", "k"]).size() == 30).all()

# ---------------------------------------------------------------- main table
rows = []
for (task, ds, k, kr), g in u.groupby(["task", "dataset", "k", "k_rank"]):
    s, n = g[g.supervised == 1], g[g.supervised == 0]
    gc = g.copy()
    for c in ("cac", "ta", "rbp"):
        gc[c + "_c"] = gc[c] - gc.groupby("supervised")[c].transform("mean")
    raw = df[(df.dataset == ds) & (df.k == k)]
    rows.append(dict(
        task=task, dataset=ds, k=k, k_rank=kr, n_methods=len(g),
        rho_all=rho(g.cac, g.ta), tau_all=tau(g.cac, g.ta),
        rho_cac_rbp=rho(g.cac, g.rbp),
        rho_supervised=rho(s.cac, s.ta),
        rho_unsupervised=rho(n.cac, n.ta),
        rho_group_centered=rho(gc.cac_c, gc.ta_c),
        rho_per_model_mean=float(np.nanmean(
            [rho(gm.cac_spearman, gm.acc_raw)
             for _, gm in raw.groupby("model")])),
        ta_mean=g.ta.mean(), ta_sd=g.ta.std(),
        cac_mean=g.cac.mean(), cac_sd=g.cac.std(),
    ))
cells = pd.DataFrame(rows)


def clustered_ci(frame, col, B=5000, seed=20261114):
    by = {d: g[col].to_numpy(float) for d, g in frame.groupby("dataset")}
    keys = list(by)
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(B):
        pick = rng.choice(keys, size=len(keys), replace=True)
        means.append(np.nanmean(np.concatenate([by[d] for d in pick])))
    return np.percentile(means, [2.5, 97.5])


# ------------------------------------------------- bias ladder (old -> new)
ladder = []


def add(label, n, val, lo=np.nan, hi=np.nan):
    ladder.append(dict(scope=label, n_units=n, rho=val, ci_lo=lo, ci_hi=hi))


add("L0 pool all raw cells (ds x k x model x method)", len(df),
    rho(df.cac_spearman, df.acc_raw))
add("L1 pool (ds,method) units after k&model averaging [old]", len(old),
    rho(old.cac, old.ta))
o = old.copy()
for c in ("cac", "ta"):
    o[c + "_c"] = o[c] - o.groupby("dataset")[c].transform("mean")
add("L2 = L1 + dataset centering", len(o), rho(o.cac_c, o.ta_c))
add("L3 mean within-dataset rho, k averaged [old]", len(old.dataset.unique()),
    float(np.nanmean([rho(g.cac, g.ta) for _, g in old.groupby("dataset")])))
cen = df.copy()
for c in ("cac_spearman", "acc_raw"):
    cen[c + "_c"] = cen[c] - cen.groupby(["dataset", "k"])[c].transform("mean")
add("L4 pool raw cells with (ds,k) centering", len(cen),
    rho(cen.cac_spearman_c, cen.acc_raw_c))
lo, hi = clustered_ci(cells, "rho_all")
add("L5 mean within-(ds,k) rho across 30 methods [correct]", len(cells),
    cells.rho_all.mean(), lo, hi)
for col, label in [("tau_all", "Kendall tau"),
                   ("rho_cac_rbp", "CAC vs RBP"),
                   ("rho_supervised", "supervised methods only"),
                   ("rho_unsupervised", "unsupervised methods only"),
                   ("rho_group_centered", "group-effect removed"),
                   ("rho_per_model_mean", "per-model rho, then averaged")]:
    lo, hi = clustered_ci(cells, col)
    add("L5 variant: " + label, len(cells), cells[col].mean(), lo, hi)
ladder_df = pd.DataFrame(ladder)

# ------------------------------------------------- stratification by k rank
by_k = (cells.groupby("k_rank")
        .agg(n=("rho_all", "size"), rho_all=("rho_all", "mean"),
             rho_sup=("rho_supervised", "mean"),
             rho_unsup=("rho_unsupervised", "mean"),
             rho_group_centered=("rho_group_centered", "mean"),
             ta_mean=("ta_mean", "mean"), cac_mean=("cac_mean", "mean"))
        .reset_index())

# ------------------------------------------------- evidence for confounder 2
kt = []
for (ds, m, su), g in u.groupby(["dataset", "method", "supervised"]):
    g = g.sort_values("k_rank")
    kt.append(dict(dataset=ds, method=m, supervised=su,
                   rho_k_cac=rho(g.k_rank, g.cac),
                   rho_k_ta=rho(g.k_rank, g.ta),
                   cac_first=g.cac.iloc[0], cac_last=g.cac.iloc[-1],
                   ta_first=g.ta.iloc[0], ta_last=g.ta.iloc[-1]))
kt_df = pd.DataFrame(kt)

# ------------------------------------------------- evidence for confounder 1
scale = []
for c in ("cac", "ta"):
    between = old.groupby("dataset")[c].mean().var()
    scale.append(dict(quantity=c, total_var=old[c].var(),
                      between_dataset_var=between,
                      between_share=between / old[c].var(),
                      dataset_mean_min=old.groupby("dataset")[c].mean().min(),
                      dataset_mean_max=old.groupby("dataset")[c].mean().max()))
scale_df = pd.DataFrame(scale)

cells.to_csv(os.path.join(HERE, "within_dk_cells.csv"), index=False)
ladder_df.to_csv(os.path.join(HERE, "within_dk_summary.csv"), index=False)
by_k.to_csv(os.path.join(HERE, "within_dk_by_krank.csv"), index=False)

by_k_task = (cells.groupby(["task", "k_rank"])
             .agg(n=("rho_all", "size"), rho_all=("rho_all", "mean"),
                  rho_sup=("rho_supervised", "mean"),
                  rho_unsup=("rho_unsupervised", "mean"),
                  rho_group_centered=("rho_group_centered", "mean"))
             .reset_index())
by_k_task.to_csv(os.path.join(HERE, "within_dk_by_krank_task.csv"), index=False)
kt_df.to_csv(os.path.join(HERE, "within_dk_k_trend.csv"), index=False)
scale_df.to_csv(os.path.join(HERE, "within_dk_scale.csv"), index=False)

pd.set_option("display.width", 220)
print("=== bias ladder ===")
print(ladder_df.round(4).to_string(index=False))
print("\n=== by k rank (1..5 = FSR<=50% grid) ===")
print(by_k.round(4).to_string(index=False))
print("\n=== confounder 1: between-dataset share of variance ===")
print(scale_df.round(4).to_string(index=False))
print("\n=== confounder 2: within (ds,method) trend over k ===")
print("mean rho(k,CAC) = %.4f | negative %.1f%%" %
      (kt_df.rho_k_cac.mean(), 100 * (kt_df.rho_k_cac < 0).mean()))
print("mean rho(k,TA)  = %.4f | positive %.1f%%" %
      (kt_df.rho_k_ta.mean(), 100 * (kt_df.rho_k_ta > 0).mean()))
print("mean CAC first->last %.4f -> %.4f | TA %.4f -> %.4f" %
      (kt_df.cac_first.mean(), kt_df.cac_last.mean(),
       kt_df.ta_first.mean(), kt_df.ta_last.mean()))
print("\n=== L5 sign consistency over %d cells ===" % len(cells))
for c in ("rho_all", "rho_supervised", "rho_unsupervised",
          "rho_group_centered"):
    v = cells[c].dropna()
    print("%-20s mean %+.4f  pos %d / neg %d  min %+.4f max %+.4f" %
          (c, v.mean(), (v > 0).sum(), (v < 0).sum(), v.min(), v.max()))
