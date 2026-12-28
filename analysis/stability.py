# -*- coding: utf-8 -*-
"""analysis/stability.py: ranking stability in three dimensions (MC across models / RC across FSR / DC across datasets).

MC and DC via Kendall's W (blocks = downstream models / datasets); RC = normalized rank std.
Output: results/stability_summary.csv (task, MC_cac, MC_acc, RC_cac, RC_acc, DC_cac, DC_acc).
Scope: PRIMARY FSR<=50% (first 5 levels per dataset).
One CSV per function: build_stability_summary().
"""
import os
import numpy as np
import pandas as pd
from common import (RES, TASKS, PRIMARY_CAP, real_datasets, k_cap_set, k_levels,
                    kendall_w, rank_of, write_table)

N_METHODS = {"classification": 29, "regression": 29, "clustering": 16}


def _compute():
    """Shared computation: return (df, dc_levels) without writing."""
    rows, dc_levels = [], {}
    for task in TASKS:
        dss = real_datasets(task)
        std_unif = np.sqrt((N_METHODS[task] ** 2 - 1) / 12.0)
        wc, wa, sc_, sa, dc_c, dc_a = [], [], [], [], [], []
        for ds in dss:
            keep = k_cap_set(ds, task)
            kw = pd.read_csv(os.path.join(RES, ds, "kendall_w_{}.csv".format(task)))
            kw = kw[kw["k"].isin(keep)]
            wc.append(kw["kendall_w"].mean())                     # MC_cac
            rbp = pd.read_csv(os.path.join(RES, ds, "rbp_{}.csv".format(task)))
            rbp = rbp[rbp["k"].isin(keep)]
            for k, g in rbp.groupby("k"):
                mat = g.pivot_table(index="method", columns="model", values="acc_raw").values
                if mat.shape[0] >= 8 and mat.shape[1] >= 5:
                    wa.append(kendall_w(rank_of(mat.T).T))        # MC_acc per k
            for model in rbp["model"].unique():
                sub = rbp[rbp["model"] == model].pivot_table(index="method", columns="k",
                                                           values="acc_raw")
                sc_.append(sub.rank(axis=0).std(axis=1).mean())   # RC_acc
            sdf = pd.read_csv(os.path.join(RES, ds, "summary_{}_cac.csv".format(ds)))
            sdf = sdf[sdf["k"].isin(keep)]
            cv = sdf.pivot_table(index="metric", columns="k", values="CACsp_mean")
            if cv.shape[0] >= 3 and cv.shape[1] >= 3:
                sa.append(cv.rank(ascending=False, method="average").T.std().mean())  # RC_cac

        # DC: cross-dataset agreement over the first PRIMARY_CAP levels, datasets as blocks.
        n_levels = PRIMARY_CAP
        lv_c, lv_a = [], []
        for j in range(n_levels):
            m_c, m_a = {}, {}
            for ds in dss:
                ks = sorted(k_levels(ds, task))
                if j >= len(ks):
                    continue
                kv = ks[j]
                keep_ds = k_cap_set(ds, task)     # per-dataset levels
                rbp_ds = pd.read_csv(os.path.join(RES, ds, "rbp_{}.csv".format(task)))
                sdf_ds = pd.read_csv(os.path.join(RES, ds, "summary_{}_cac.csv".format(ds)))
                rbp_ds = rbp_ds[rbp_ds["k"].isin(keep_ds)]
                sdf_ds = sdf_ds[sdf_ds["k"].isin(keep_ds)]
                g = rbp_ds.groupby(["k", "method"])["acc_raw"].mean().reset_index()
                m_a[ds] = g[g["k"] == kv].set_index("method")["acc_raw"]
                m_c[ds] = sdf_ds[sdf_ds["k"] == kv].set_index("metric")["CACsp_mean"]
            for mat, acc in ((m_c, lv_c), (m_a, lv_a)):
                M = pd.DataFrame(mat).T.dropna(axis=1, how="any")
                if M.shape[0] >= 3 and M.shape[1] >= 3:
                    acc.append(kendall_w(rank_of(M).T))
        dc_c, dc_a = float(np.mean(lv_c)), float(np.mean(lv_a))
        dc_levels[task] = {"cac": lv_c, "acc": lv_a}
        rows.append({"task": task,
                     "MC_cac": float(np.mean(wc)), "MC_acc": float(np.mean(wa)),
                     "RC_cac": float(1 - np.mean(sa) / std_unif) if sa else np.nan,
                     "RC_acc": float(1 - np.mean(sc_) / std_unif) if sc_ else np.nan,
                     "DC_cac": dc_c, "DC_acc": dc_a})
    return pd.DataFrame(rows), dc_levels


def build_stability_summary():
    """Write results/stability_summary.csv."""
    df, _ = _compute()
    write_table(df, "stability_summary.csv")
    return df


if __name__ == "__main__":
    print(build_stability_summary().to_string(index=False))
