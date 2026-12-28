# -*- coding: utf-8 -*-
"""Scratch: does the within-(dataset,k) CAC-TA association hold on the
regression datasets too?  Zero recomputation, same logic as
cac_ta_within_dk.py but the task scope is a parameter.

Writes trial_reg_scope.csv / trial_reg_cells.csv; touches nothing production.
"""
from __future__ import annotations

import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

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
ROOT = _find_experiment_root(HERE)
sys.path.insert(0, os.path.join(ROOT, "paper", "final_assets"))
RES = os.path.join(ROOT, "results")

import style as S  # noqa: E402

sys.path.insert(0, os.path.join(ROOT, "analysis"))
from plot_style import SUPER_CLS  # noqa: E402

SUP = set(SUPER_CLS)


def load(ds, task):
    c = pd.read_csv(os.path.join(RES, ds, "cac_%s.csv" % task))
    r = pd.read_csv(os.path.join(RES, ds, "rbp_%s.csv" % task))
    ks = sorted(c["k"].unique())[:5]
    c = c[c["k"].isin(ks)].copy()
    r = r[r["k"].isin(ks)].copy()
    r = r.rename(columns={"method": "metric"})
    m = c.merge(r, on=["k", "metric", "model"], how="inner",
                suffixes=("_cac", "_rbp"))
    m["dataset"] = ds
    m["task"] = task
    m["supervised"] = m["metric"].isin(SUP).astype(int)
    m = m.rename(columns={"metric": "method"})
    return m[["dataset", "task", "k", "model", "method", "supervised",
              "cac_spearman", "acc_raw", "rbp"]]


def rho(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 4 or np.std(x[ok]) == 0 or np.std(y[ok]) == 0:
        return np.nan
    return float(spearmanr(x[ok], y[ok]).statistic)


def cells_of(df):
    """One (dataset,k) cell: average over 5 models, then rho over 30 methods."""
    u = (df.groupby(["task", "dataset", "k", "method"], as_index=False)
           .agg(cac=("cac_spearman", "mean"), ta=("acc_raw", "mean")))
    rows = []
    for (t, ds, k), g in u.groupby(["task", "dataset", "k"]):
        rows.append(dict(task=t, dataset=ds, k=k, n_methods=len(g),
                         rho_all=rho(g.cac, g.ta)))
    out = pd.DataFrame(rows)
    out["k_rank"] = out.groupby("dataset")["k"].rank(method="dense").astype(int)
    return out


def summarise(cells, label):
    per = cells.rho_all.values
    per = per[np.isfinite(per)]
    # dataset-clustered bootstrap of the mean
    ds_groups = [g.rho_all.values[np.isfinite(g.rho_all.values)]
                 for _, g in cells.groupby("dataset")]
    rng = np.random.default_rng(7)
    boots = []
    for _ in range(4000):
        idx = rng.integers(0, len(ds_groups), len(ds_groups))
        vals = np.concatenate([ds_groups[i] for i in idx])
        boots.append(vals.mean())
    return dict(scope=label, n_datasets=cells.dataset.nunique(), n_cells=len(per),
                rho_mean=float(per.mean()),
                ci_lo=float(np.quantile(boots, 0.025)),
                ci_hi=float(np.quantile(boots, 0.975)),
                n_pos=int((per > 0).sum()),
                min_rho=float(per.min()), max_rho=float(per.max()),
                sd=float(per.std(ddof=1)))


def main():
    frames = [load(ds, "classification") for ds in S.DATASETS["classification"]]
    frames += [load(ds, "regression") for ds in S.DATASETS["regression"]]
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(os.path.join(HERE, "trial_reg_cells_raw.csv"), index=False)

    cells = cells_of(df)
    cells.to_csv(os.path.join(HERE, "trial_reg_cells.csv"), index=False)

    rows = [
        summarise(cells[cells.task == "classification"],
                  "classification only (current ed-fig1 a/b)"),
        summarise(cells[cells.task == "regression"], "regression only"),
        summarise(cells, "classification + regression"),
    ]
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(HERE, "trial_reg_scope.csv"), index=False)
    print(res.round(4).to_string(index=False))

    print("\n=== per-dataset rho (mean over its 5 k cells) ===")
    print(cells.groupby(["task", "dataset"]).rho_all.mean().round(4).to_string())
    print("\n=== k-rank profile ===")
    print(cells.groupby(["task", "k_rank"]).rho_all.mean().unstack(0).round(4).to_string())


if __name__ == "__main__":
    main()
