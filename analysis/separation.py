# -*- coding: utf-8 -*-
"""analysis/separation.py: supervised/unsupervised separation (probabilistic superiority P + within-condition mean difference).

Condition c = (dataset, FSR level); P_c = P(random supervised CAC > random unsupervised CAC),
d_c = mean(S_c)-mean(U_c); equal-weight average over conditions. OA uses the same structure (acc_raw averaged over models).
Output: results/separation_conditions.csv (detail)
        results/separation_summary.csv (per-task summary).
Scope: PRIMARY FSR<=50% (first 5 levels per dataset).
One CSV per function: build_separation_conditions() / build_separation_summary().
"""
import os
import pandas as pd
from common import (RES, TASKS, SUPERSETS, real_datasets, k_cap_set,
                    is_sup, cond_stats, task_of, write_table)


def _compute():
    """Shared computation: return (cond, summary) without writing."""
    rows = []
    for ds in real_datasets("classification") + \
            real_datasets("regression") + real_datasets("clustering"):
        task = task_of(ds)
        sup_set = SUPERSETS[task]
        if not sup_set:                       # clustering has no supervised/unsupervised separation
            continue
        keep = k_cap_set(ds, task)
        summ = pd.read_csv(os.path.join(RES, ds, "summary_{}_cac.csv".format(ds)))
        rbp = pd.read_csv(os.path.join(RES, ds, "rbp_{}.csv".format(task)))
        summ = summ[summ["k"].isin(keep)]
        rbp = rbp[rbp["k"].isin(keep)]
        oa = rbp.groupby(["k", "method"])["acc_raw"].mean().reset_index()
        for kk in sorted(summ["k"].unique()):
            s = summ[summ["k"] == kk]
            o = oa[oa["k"] == kk]
            row = {"task": task, "dataset": ds, "fsr": kk}
            row.update(cond_stats(
                s.loc[s["metric"].map(lambda m: is_sup(m, task)), "CACsp_mean"].values,
                s.loc[s["metric"].map(lambda m: not is_sup(m, task)), "CACsp_mean"].values,
                o.loc[o["method"].map(lambda m: is_sup(m, task)), "acc_raw"].values,
                o.loc[o["method"].map(lambda m: not is_sup(m, task)), "acc_raw"].values))
            rows.append(row)
    cond = pd.DataFrame(rows)
    summary = []
    for t in TASKS:
        g = cond[cond["task"] == t]
        if g.empty:
            continue
        summary.append({"task": t, "n_conditions": len(g),
                        "P_cac": g["P_cac"].mean(), "diff_cac": g["diff_cac"].mean(),
                        "P_oa": g["P_oa"].mean(), "diff_oa": g["diff_oa"].mean(),
                        "cond_P_cac_gt_half": (g["P_cac"] > 0.5).mean(),
                        "cond_P_oa_gt_half": (g["P_oa"] > 0.5).mean()})
    return cond, pd.DataFrame(summary)


def build_separation_conditions():
    """Write results/separation_conditions.csv (per-condition detail)."""
    cond, _ = _compute()
    write_table(cond, "separation_conditions.csv")
    return cond


def build_separation_summary():
    """Write results/separation_summary.csv (per-task summary)."""
    _, out = _compute()
    write_table(out, "separation_summary.csv")
    return out


if __name__ == "__main__":
    print("separation_conditions.csv: {} rows".format(len(build_separation_conditions())))
    print(build_separation_summary().to_string(index=False))
