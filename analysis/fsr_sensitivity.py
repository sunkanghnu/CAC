# -*- coding: utf-8 -*-
"""analysis/fsr_sensitivity.py: fig4 CAC across FSR levels (nine-level FULLFSR).

Only exception to the single track: fixes 10%-90% nine levels to observe boundary/saturation behavior,
solely for the fig4 CAC/TA trend. All other stats use PRIMARY FSR<=50% (first 5 levels), see analysis/common.py.

k levels: common.fullgrid_k_levels (high-dim p>>n uses LOWK_GRID_V2 nine levels; others use the summary
nine levels). Per task/level: supervised/unsupervised Mean CAC with cross-dataset IQR, and random-baseline
accuracy range (baseline cache min-max amplitude, mean and IQR).

The baseline cache holds one file per (dataset, k, downstream model); the range is computed inside each
model and then averaged over the 5 models, so the number is not tied to a single model.
Output: results/fsr_sensitivity_fullfsr.csv (long table, level 1-9).
One CSV per function: build_fsr_sensitivity_fullfsr().
"""
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from common import (cache_dir, RES, CACHE, TASKS, real_datasets, is_sup,
                    fullgrid_k_levels, REGR_ANOM_THR, nanpct, write_table)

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
    """(row index, one model file, task) -> (row index, range across the 200 subsets)."""
    idx, path, task = arg
    b = np.load(path).astype(float)
    if task == "regression":
        b = b.copy()
        b[b < REGR_ANOM_THR] = np.nan
    return idx, float(np.nanmax(b) - np.nanmin(b))


def _compute():
    """Shared computation: return (agg, detail) without writing."""
    rows, jobs = [], []
    for task in TASKS:
        for ds in real_datasets(task):
            s = pd.read_csv(os.path.join(RES, ds, "summary_{}_cac.csv".format(ds)))
            paths = _model_paths(os.path.join(cache_dir(ds), "baseline"), task)
            ks = fullgrid_k_levels(ds, task)
            for i, k in enumerate(ks):
                g = s[s["k"] == k]
                cac_sup = g.loc[g["metric"].map(lambda m: is_sup(m, task)), "CACsp_mean"].mean()
                cac_uns = g.loc[~g["metric"].map(lambda m: is_sup(m, task)), "CACsp_mean"].mean()
                idx = len(rows)
                rows.append({"task": task, "dataset": ds, "level": i + 1, "k": k,
                             "cac_sup": cac_sup, "cac_uns": cac_uns, "base_range": np.nan})
                for p in paths.get(k, []):
                    jobs.append((idx, p, task))
    if jobs:
        per = {}
        with ThreadPoolExecutor(max_workers=N_THREADS) as ex:
            for idx, rng in ex.map(_job, jobs):
                per.setdefault(idx, []).append(rng)
        for idx, vals in per.items():
            rows[idx]["base_range"] = float(np.nanmean(vals))
    df = pd.DataFrame(rows)
    agg = df.groupby(["task", "level"]).agg(
        sup_mean=("cac_sup", "mean"), sup_q25=("cac_sup", lambda x: np.percentile(x, 25)),
        sup_q75=("cac_sup", lambda x: np.percentile(x, 75)),
        uns_mean=("cac_uns", "mean"), uns_q25=("cac_uns", lambda x: np.percentile(x, 25)),
        uns_q75=("cac_uns", lambda x: np.percentile(x, 75)),
        rng_mean=("base_range", lambda x: np.nanmean(x)),
        rng_q25=("base_range", lambda x: nanpct(x, 25)),
        rng_q75=("base_range", lambda x: nanpct(x, 75)),
        n_ds=("dataset", "nunique")).reset_index()
    return agg.sort_values(["task", "level"]).reset_index(drop=True), df


def build_fsr_sensitivity_fullfsr():
    """Write results/fsr_sensitivity_fullfsr.csv (nine levels, fig4 only)."""
    agg, _ = _compute()
    write_table(agg, "fsr_sensitivity_fullfsr.csv")
    return agg


if __name__ == "__main__":
    agg = build_fsr_sensitivity_fullfsr()
    print("fsr_sensitivity_fullfsr.csv: {} rows".format(len(agg)))
    print(agg.to_string(index=False))
