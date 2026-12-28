# -*- coding: utf-8 -*-
"""analysis/fsr_acc_trend.py: random-subset task accuracy (TA) across FSR levels (nine-level FULLFSR).

Only exception to the single track: fixes 10%-90% nine levels, solely for the fig4 CAC/TA trend.
All other stats use PRIMARY FSR<=50% (first 5 levels).

Reads only the baseline cache (one file per dataset x k x downstream model) and outputs, per task x FSR,
the cross-dataset mean accuracy (acc_mean) with IQR and the mean lower/upper envelope of the 200 random
subsets: acc_mean and acc_lo/acc_hi are first computed inside each model and then averaged over the 5
models, so no single model drives the level or the band.
k levels: common.fullgrid_k_levels.
Output: results/fsr_acc_trend_fullfsr.csv (long table, level 1-9).
One CSV per function: build_fsr_acc_trend_fullfsr().
"""
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from common import (cache_dir, RES, CACHE, TASKS, real_datasets, fullgrid_k_levels,
                    REGR_ANOM_THR, nanpct, write_table)

N_THREADS = 16  # cache reads are I/O bound; 5 models x 6-11 datasets x 9 levels


def _model_paths(base_dir, task):
    """All baseline files per k, one entry per downstream model."""
    out = {}
    if not os.path.isdir(base_dir):
        return out
    for f in sorted(os.listdir(base_dir)):
        if f.startswith(task + "_k"):
            k = int(f.split("_k")[1].split("_")[0])
            out.setdefault(k, []).append(os.path.join(base_dir, f))
    return out


def _job(arg):
    """(row index, one model file, task) -> (row index, mean, min, max) over the 200 subsets."""
    idx, path, task = arg
    b = np.load(path).astype(float)
    bm = b.copy()
    # drop anomalies (only regression can produce catastrophic negatives): local NaN in stats,
    # cache and CAC/RBP keep raw values.
    if task == "regression":
        bm[bm < REGR_ANOM_THR] = np.nan
    return idx, float(np.nanmean(bm)), float(np.nanmin(bm)), float(np.nanmax(bm))


def _compute():
    """Shared computation: return (agg, detail) without writing."""
    rows, jobs = [], []
    for task in TASKS:
        for ds in real_datasets(task):
            paths = _model_paths(os.path.join(cache_dir(ds), "baseline"), task)
            ks = fullgrid_k_levels(ds, task)
            for i, k in enumerate(ks):
                idx = len(rows)
                rows.append({"task": task, "dataset": ds, "level": i + 1, "k": k,
                             "acc_mean": np.nan, "acc_lo": np.nan, "acc_hi": np.nan})
                for p in paths.get(k, []):
                    jobs.append((idx, p, task))
    if jobs:
        per = {}
        with ThreadPoolExecutor(max_workers=N_THREADS) as ex:
            for idx, mean_, lo_, hi_ in ex.map(_job, jobs):
                per.setdefault(idx, []).append((mean_, lo_, hi_))
        for idx, vals in per.items():
            rows[idx]["acc_mean"] = float(np.nanmean([v[0] for v in vals]))
            rows[idx]["acc_lo"] = float(np.nanmean([v[1] for v in vals]))
            rows[idx]["acc_hi"] = float(np.nanmean([v[2] for v in vals]))
    df = pd.DataFrame(rows)
    agg = df.groupby(["task", "level"]).agg(
        acc_mean=("acc_mean", lambda x: np.nanmean(x)),
        acc_q25=("acc_mean", lambda x: nanpct(x, 25)),
        acc_q75=("acc_mean", lambda x: nanpct(x, 75)),
        acc_lo=("acc_lo", lambda x: np.nanmean(x)),
        acc_hi=("acc_hi", lambda x: np.nanmean(x)),
        n_ds=("dataset", "nunique")).reset_index()
    return agg.sort_values(["task", "level"]).reset_index(drop=True), df


def build_fsr_acc_trend_fullfsr():
    """Write results/fsr_acc_trend_fullfsr.csv (nine levels, fig4 only)."""
    agg, _ = _compute()
    write_table(agg, "fsr_acc_trend_fullfsr.csv")
    return agg


if __name__ == "__main__":
    agg = build_fsr_acc_trend_fullfsr()
    print("fsr_acc_trend_fullfsr.csv: {} rows".format(len(agg)))
    print(agg.to_string(index=False))
