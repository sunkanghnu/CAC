# -*- coding: utf-8 -*-
"""band validation, p-value agreement and multiplicity control.

Reads `out/perm_null_cells.csv` (one row per dataset x objective x k x model x
criterion) and answers three questions:

1. Does the analytic band 0.139 hold cell by cell?  `level` is the realised
   size of the band under permutation, `c_emp` its 95% quantile.
2. Do the published p-values (normal approximation of Spearman, which is
   inaccurate under heavy ties) agree with permutation p-values?
3. How many |CAC| > 0.139 claims survive Benjamini-Hochberg control?
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import null_band_lib as C


def bh(p):
    """Benjamini-Hochberg adjusted p-values; NaN kept as NaN."""
    p = np.asarray(p, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = ~np.isnan(p)
    q = p[ok]
    n = q.size
    if n == 0:
        return out
    order = np.argsort(q)
    qs = q[order]
    adj = np.minimum.accumulate((qs * n / np.arange(1, n + 1))[::-1])[::-1]
    adj = np.clip(adj, 0, 1)
    tmp = np.empty(n)
    tmp[order] = adj
    out[ok] = tmp
    return out


def _n_test_column(cells):
    reg = C.registry()
    vals = {}
    for name, info in reg.items():
        vals[name] = (C.cluster_n(name, info["tag"])
                      if info["task"] == "clustering"
                      else C.n_test_map(name, info["tag"]))
    return cells["dataset"].map(vals)


def run():
    cfg = C.config()
    cells = pd.read_csv(os.path.join(C.OUT, "perm_null_cells.csv"),
                        encoding="utf-8-sig")
    band = float(cfg["analytic_band"])
    a1, a2 = float(cfg["fdr_alpha"][0]), float(cfg["fdr_alpha"][1])

    cells["n_test"] = _n_test_column(cells)
    cells["d_band"] = cells["c_emp"] - band
    labeled = cells.dropna(subset=["published_p"]).copy()
    print("cells: %d, matched to the published tables: %d"
          % (len(cells), len(labeled)))
    unmatched = cells[cells["published_p"].isna()]
    if len(unmatched):
        print("unmatched:\n%s"
              % unmatched.groupby(["task", "dataset"]).size().to_string())

    # ---- 1. is the analytic band the right band? ---------------------------
    val = []
    for scope, sub in [("all", cells)] + [(t, cells[cells["task"] == t])
                                         for t in C.TASKS]:
        for obj in sorted(sub["objective"].unique()):
            s = sub[sub["objective"] == obj]
            val.append(dict(
                scope=scope, objective=obj, cells=len(s),
                level_med=float(s["level"].median()),
                level_p90=float(np.quantile(s["level"], 0.90)),
                level_max=float(s["level"].max()),
                share_level_gt_055=float(np.mean(s["level"] > 0.055)),
                share_level_gt_060=float(np.mean(s["level"] > 0.060)),
                c_emp_med=float(s["c_emp"].median()),
                c_emp_p05=float(np.quantile(s["c_emp"], 0.05)),
                c_emp_p95=float(np.quantile(s["c_emp"], 0.95)),
                c_emp_max=float(s["c_emp"].max()),
                share_c_emp_gt_band=float(np.mean(s["c_emp"] > band)),
                tie_med=float(s["tie_frac_obj"].median()),
                tie_max=float(s["tie_frac_obj"].max()),
                acc_dec=int(s["band_analytic"].sum()),
                emp_dec=int(s["band_emp"].sum()),
                dec_flip=int((s["band_analytic"] != s["band_emp"]).sum())))
    val = pd.DataFrame(val)

    # how the distortion tracks tie fraction and test-set size
    drivers = []
    for scope, sub in [("all", cells)] + [(t, cells[cells["task"] == t])
                                         for t in C.TASKS]:
        for obj in sorted(sub["objective"].unique()):
            s = sub[sub["objective"] == obj].dropna(subset=["n_test"])
            if len(s) < 30:
                continue
            drivers.append(dict(
                scope=scope, objective=obj, cells=len(s),
                rho_level_tie=spearmanr(s["level"], s["tie_frac_obj"])[0],
                rho_c_tie=spearmanr(s["c_emp"], s["tie_frac_obj"])[0],
                rho_level_ntest=spearmanr(s["level"], s["n_test"])[0],
                rho_c_ntest=spearmanr(s["c_emp"], s["n_test"])[0]))
    drivers = pd.DataFrame(drivers)

    # ---- 2. published p vs permutation p ---------------------------------
    gap = []
    scopes = [("matched", labeled)] + [(t, labeled[labeled["task"] == t])
                                       for t in C.TASKS]
    for scope, sub in scopes:
        for alpha in (a1, a2):
            pp = sub["p_perm"].to_numpy()
            sp = sub["published_p"].to_numpy()
            gap.append(dict(scope=scope, alpha=alpha, cells=len(sub),
                            both_lt=int(np.sum((pp < alpha) & (sp < alpha))),
                            perm_only=int(np.sum((pp < alpha) & (sp >= alpha))),
                            pub_only=int(np.sum((pp >= alpha) & (sp < alpha))),
                            neither=int(np.sum((pp >= alpha) & (sp >= alpha))),
                            agree=float(np.mean((pp < alpha) == (sp < alpha)))))
    gap = pd.DataFrame(gap)

    # ---- 3. multiplicity control -----------------------------------------
    cells["p_bh_task"] = np.nan
    for t in C.TASKS:
        m = cells["task"] == t
        cells.loc[m, "p_bh_task"] = bh(cells.loc[m, "p_perm"].to_numpy())
    cells.loc[cells["published_p"].isna(), "p_bh_task"] = np.nan
    cells["band"] = cells["rho_obs"].abs() > band
    cells["bh05"] = cells["p_bh_task"] <= a1
    cells["bh01"] = cells["p_bh_task"] <= a2

    fdr = []
    scopes = [("all", cells), ("matched", cells.dropna(subset=["published_p"]))] \
        + [(t, cells[(cells["task"] == t) & cells["published_p"].notna()])
           for t in C.TASKS]
    for scope, sub in scopes:
        m = sub["bh05"].fillna(False)
        fdr.append(dict(scope=scope, cells=len(sub),
                        band_declared=int(sub["band"].sum()),
                        band_share=float(sub["band"].mean()),
                        p05=int((sub["p_perm"] < a1).sum()),
                        bh05=int(m.sum()),
                        band_and_bh05=int((sub["band"] & m).sum()),
                        band_dropped=int((sub["band"] & ~m).sum()),
                        nonband_but_bh=int((~sub["band"] & m).sum())))
    fdr = pd.DataFrame(fdr)

    per_ds = (cells[cells["published_p"].notna()]
              .groupby(["task", "objective", "dataset"])
              .agg(cells=("k", "size"), n_test=("n_test", "max"),
                   tie_med=("tie_frac_obj", "median"),
                   level_med=("level", "median"),
                   level_max=("level", "max"),
                   c_emp_med=("c_emp", "median"),
                   band_declared=("band", "sum"),
                   dec_flip=("band", "sum"))
              .reset_index())
    per_ds["dec_flip"] = per_ds.apply(
        lambda r: int(((cells["task"] == r["task"]) &
                       (cells["objective"] == r["objective"]) &
                       (cells["dataset"] == r["dataset"]) &
                       (cells["band_analytic"] != cells["band_emp"])).sum()),
        axis=1)

    for name, d in [("fdr_band_validation.csv", val),
                    ("fdr_drivers.csv", drivers),
                    ("fdr_pvalue_gap.csv", gap),
                    ("fdr_overview.csv", fdr),
                    ("fdr_band_by_dataset.csv", per_ds),
                    ("fdr_cells.csv", cells)]:
        d.to_csv(os.path.join(C.OUT, name), index=False, encoding="utf-8-sig")

    print("\n--- band validation ---")
    print(val.round(4).to_string(index=False))
    print("\n--- who moves the band ---")
    print(drivers.round(3).to_string(index=False))
    print("\n--- published vs permutation p ---")
    print(gap.round(4).to_string(index=False))
    print("\n--- multiplicity ---")
    print(fdr.round(4).to_string(index=False))

    worst = cells.nlargest(12, "level")[
        ["dataset", "task", "objective", "k", "model", "method", "n_test",
         "n_unique_obj", "tie_frac_obj", "c_emp", "level", "rho_obs"]]
    print("\n--- 12 cells with the largest realised size ---")
    print(worst.round(4).to_string(index=False))
    return cells


if __name__ == "__main__":
    run()
