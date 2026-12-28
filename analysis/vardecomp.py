# -*- coding: utf-8 -*-
"""analysis/vardecomp.py: 2-way / 4-way variance decomposition.

2-way: cell=(method, ds x FSR), value=mean over models; 4-way: cell=(method, ds, FSR, model).
Share of each factor's sum of squares in the total.
Output: results/vardecomp_2way.csv, results/vardecomp_4way.csv.
Scope: PRIMARY FSR<=50% (first 5 levels per dataset).
One CSV per function: build_vardecomp_2way() / build_vardecomp_4way().
"""
import os
import numpy as np
import pandas as pd
from common import RES, TASKS, real_datasets, k_cap_set, write_table


def four_way(Y):
    vals = np.array(list(Y.values()))
    grand = vals.mean()
    SS_tot = float(((vals - grand) ** 2).sum())
    out = {}
    for idx, name in [(0, "method"), (1, "dataset"), (2, "fsr"), (3, "model")]:
        lvls = sorted({k[idx] for k in Y})
        ss = 0.0
        for lv in lvls:
            grp = np.array([Y[k] for k in Y if k[idx] == lv])
            ss += len(grp) * (grp.mean() - grand) ** 2
        out[name] = 100.0 * ss / SS_tot
    out["interaction"] = 100.0 - sum(out[n] for n in ["method", "dataset", "fsr", "model"])
    out["n_cells"] = len(Y)
    return out


def two_way(cell, cdim="condition"):
    methods = sorted({k[0] for k in cell})
    conds = sorted({k[1] for k in cell})
    vals = np.array(list(cell.values()))
    grand = vals.mean()
    SS_tot = float(((vals - grand) ** 2).sum())
    out = {}
    for idx, lvls in [(0, methods), (1, conds)]:
        ss = 0.0
        for lv in lvls:
            grp = np.array([cell[k] for k in cell if k[idx] == lv])
            ss += len(grp) * (grp.mean() - grand) ** 2
        out["method" if idx == 0 else cdim] = 100.0 * ss / SS_tot
    out["interaction_residual"] = 100.0 - out["method"] - out[cdim]
    return out


def _compute():
    """Shared computation: return (df2, df4) without writing."""
    rows2, rows4 = [], []
    for task in TASKS:
        dss = real_datasets(task)
        c2, a2, c4, a4 = {}, {}, {}, {}
        for ds in dss:
            keep = k_cap_set(ds, task)
            cac = pd.read_csv(os.path.join(RES, ds, "cac_{}.csv".format(task)))
            rbp = pd.read_csv(os.path.join(RES, ds, "rbp_{}.csv".format(task)))
            cac = cac[cac["k"].isin(keep)]
            rbp = rbp[rbp["k"].isin(keep)]
            k_bands = {k: i + 1 for i, k in enumerate(sorted(cac["k"].unique()))}
            for (m, k), g in cac.groupby(["metric", "k"]):
                c2[(m, ds, k_bands[k])] = float(g["cac_spearman"].mean())
            for (m, k), g in rbp.groupby(["method", "k"]):
                a2[(m, ds, k_bands[k])] = float(g["acc_raw"].mean())
            for (m, k, mo), g in cac.groupby(["metric", "k", "model"]):
                c4[(m, ds, k_bands[k], mo)] = float(g["cac_spearman"].mean())
            for (m, k, mo), g in rbp.groupby(["method", "k", "model"]):
                a4[(m, ds, k_bands[k], mo)] = float(g["acc_raw"].mean())
        for name, Y in [("CAC", c2), ("ACC", a2)]:
            r = two_way(Y)
            rows2.append([task, name, r["method"], r["condition"], r["interaction_residual"]])
        for name, Y in [("CAC", c4), ("ACC", a4)]:
            r = four_way(Y)
            rows4.append([task, name, r["method"], r["dataset"], r["fsr"], r["model"],
                          r["interaction"], r["n_cells"]])
    df2 = pd.DataFrame(rows2, columns=["task", "metric", "method_pct", "condition_pct",
                                       "interaction_residual_pct"])
    df4 = pd.DataFrame(rows4, columns=["task", "metric", "method_pct", "dataset_pct",
                                       "fsr_pct", "model_pct", "interaction_pct", "n_cells"])
    return df2, df4


def build_vardecomp_2way():
    """Write results/vardecomp_2way.csv."""
    df2, _ = _compute()
    write_table(df2, "vardecomp_2way.csv")
    return df2


def build_vardecomp_4way():
    """Write results/vardecomp_4way.csv."""
    _, df4 = _compute()
    write_table(df4, "vardecomp_4way.csv")
    return df4


if __name__ == "__main__":
    print("vardecomp_2way.csv: {} rows".format(len(build_vardecomp_2way())))
    print(build_vardecomp_4way().to_string(index=False))
