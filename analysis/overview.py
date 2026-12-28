# -*- coding: utf-8 -*-
"""analysis/overview.py: fig1 method-level mean table.

Mean CAC and Mean task accuracy per method across (dataset x FSR x model).
Output: results/overview.csv (task, method, supervised, mean_cac, mean_acc).
Scope: PRIMARY FSR<=50% (first 5 levels per dataset).
One CSV per function: build_overview().
"""
import os
import numpy as np
import pandas as pd
from common import RES, TASKS, real_datasets, k_cap_set, is_sup, write_table


def build_overview():
    """Write results/overview.csv; return the same DataFrame."""
    out = []
    for task in TASKS:
        for ds in real_datasets(task):
            keep = k_cap_set(ds, task)
            s = pd.read_csv(os.path.join(RES, ds, "summary_{}_cac.csv".format(ds)))
            rbp = pd.read_csv(os.path.join(RES, ds, "rbp_{}.csv".format(task)))
            s = s[s["k"].isin(keep)]
            rbp = rbp[rbp["k"].isin(keep)]
            g = s.groupby("metric")["CACsp_mean"].mean()
            g2 = rbp.groupby("method")["acc_raw"].mean()
            for m, v in g.items():
                out.append({"task": task, "method": m,
                            "supervised": int(is_sup(m, task)),
                            "ds_mean_cac": v, "ds_mean_acc": float(g2.get(m, np.nan))})
    df = pd.DataFrame(out)
    agg = df.groupby(["task", "method", "supervised"])[
        ["ds_mean_cac", "ds_mean_acc"]].mean().reset_index()
    agg.columns = ["task", "method", "supervised", "mean_cac", "mean_acc"]
    write_table(agg, "overview.csv")
    return agg


if __name__ == "__main__":
    print("overview.csv: {} rows".format(len(build_overview())))
