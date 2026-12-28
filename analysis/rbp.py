# -*- coding: utf-8 -*-
"""analysis/rbp.py: fig5 RBP distribution stats.

RBP_mean distribution of supervised/unsupervised methods per task (across datasets x FSR).
Output: results/rbp_values.csv (long table for violin plots)
        results/rbp_summary.csv (per-task group quantiles).
Scope: PRIMARY FSR<=50% (first 5 levels per dataset).
One CSV per function: build_rbp_values() / build_rbp_summary().
"""
import os
import pandas as pd
from common import RES, TASKS, real_datasets, k_cap_set, is_sup, ID2DISP, write_table

Q = [0.05, 0.25, 0.5, 0.75, 0.95]


def _compute():
    """Shared computation: return (vals, summ) without writing."""
    rows_v, rows_s = [], []
    for task in TASKS:
        for ds in real_datasets(task):
            keep = k_cap_set(ds, task)
            r = pd.read_csv(os.path.join(RES, ds, "summary_{}_rbp.csv".format(ds)))
            r["method"] = r["method"].map(ID2DISP).fillna(r["method"])
            r = r[r["k"].isin(keep)]
            for m, g in r.groupby("method"):
                rows_v.append({"task": task, "method": m,
                               "supervised": int(is_sup(m, task)),
                               "rbp": float(g["RBP_mean"].mean())})
    vals = pd.DataFrame(rows_v)
    for task in TASKS:
        for sup in (1, 0):
            sub = vals[(vals["task"] == task) & (vals["supervised"] == sup)]["rbp"]
            if sub.empty:
                continue
            row = {"task": task, "supervised": sup,
                   "median": float(sub.median()), "mean": float(sub.mean()),
                   "q05": float(sub.quantile(0.05)), "q25": float(sub.quantile(0.25)),
                   "q75": float(sub.quantile(0.75)), "q95": float(sub.quantile(0.95))}
            rows_s.append(row)
    return vals, pd.DataFrame(rows_s)


def build_rbp_values():
    """Write results/rbp_values.csv (per-value long table)."""
    vals, _ = _compute()
    write_table(vals, "rbp_values.csv")
    return vals


def build_rbp_summary():
    """Write results/rbp_summary.csv (quantile summary)."""
    _, summ = _compute()
    write_table(summ, "rbp_summary.csv")
    return summ


if __name__ == "__main__":
    print("rbp_values.csv: {} rows".format(len(build_rbp_values())))
    print("rbp_summary.csv:\n{}".format(build_rbp_summary().to_string(index=False)))
