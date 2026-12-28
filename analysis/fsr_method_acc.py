# -*- coding: utf-8 -*-
"""analysis/fsr_method_acc.py: main-fig5b selected-subset TA across FSR (nine-level FULLFSR).

Only exception to the single track: fixes 10%-90% nine levels, solely for the fig5 CAC/TA trend.
All other stats use PRIMARY FSR<=50% (first 5 levels).

Data source: cache/<ds>/fsacc/<criterion>_<chash>_k<k>_<evalhash>_<MODEL>.npy, one scalar per
(final) model: the task accuracy of the subset selected by <criterion> at level k, evaluated by
that model. The former layout packed the five models of one selected subset into a single vector
`<criterion>_<chash>_k<k>.npy` (shape (5,)); both keys are accepted here.
Per dataset/level: mean over the five downstream models for each criterion, then mean over criteria
within the supervised / unsupervised group.
Regression applies the anomaly mask (accuracy < REGR_ANOM_THR -> NaN, same rule as
fsr_sensitivity).
k levels: common.fullgrid_k_levels.
Output: results/fsr_method_acc_fullfsr.csv (per-dataset detail)
        results/fsr_method_acc_agg_fullfsr.csv (aggregate by task x level).
One CSV per function: build_fsr_method_acc_fullfsr() / build_fsr_method_acc_agg_fullfsr().
"""
import os
import re
import sys
import numpy as np
import pandas as pd
from common import (cache_dir, RES, CACHE, TASKS, real_datasets, is_sup,
                    fullgrid_k_levels, REGR_ANOM_THR, nanpct, write_table)

# Current key:  <criterion>_<chash>_k<k>_<evalhash>_<MODEL>.npy   (one scalar per model)
# Legacy key:   <criterion>_<hash>_k<k>.npy                       (vector over the five models)
_FS_RE = re.compile(
    r"^(?P<crit>.+)_(?P<h1>[0-9a-f]{6,})_k(?P<k>\d+)"
    r"(?:_(?P<h2>[0-9a-f]{6,})_(?P<model>[A-Za-z0-9_.\-]+))?\.npy$")


def _scan(fs_dir):
    """Return {(k, criterion): [float, ...]} with one value per available model."""
    per = {}
    for fn in os.listdir(fs_dir):
        m = _FS_RE.match(fn)
        if not m:
            continue
        k = int(m.group("k"))
        crit = m.group("crit")
        v = np.load(os.path.join(fs_dir, fn)).astype(float).ravel()
        per.setdefault((k, crit), []).extend([float(x) for x in v])
    return per


def _compute():
    """Shared computation: return (detail, agg) without writing."""
    out, empty = [], []
    for task in TASKS:
        for ds in real_datasets(task):
            fs_dir = os.path.join(cache_dir(ds), "fsacc")
            per = _scan(fs_dir) if os.path.isdir(fs_dir) else {}
            if not per:
                empty.append(ds)
            ks = fullgrid_k_levels(ds, task)
            for i, k in enumerate(ks):
                sup_accs, uns_accs = [], []
                for (kk, crit), vals in per.items():
                    if kk != k:
                        continue
                    a = np.asarray(vals, dtype=float)
                    if task == "regression":
                        a[a < REGR_ANOM_THR] = np.nan
                    acc = float(np.nanmean(a)) if np.isfinite(a).any() else np.nan
                    if np.isnan(acc):
                        continue
                    (sup_accs if is_sup(crit, task) else uns_accs).append(acc)
                out.append({"task": task, "dataset": ds, "level": i + 1, "k": k,
                            "sup_acc": float(np.mean(sup_accs)) if sup_accs else np.nan,
                            "uns_acc": float(np.mean(uns_accs)) if uns_accs else np.nan,
                            "n_sup": len(sup_accs), "n_uns": len(uns_accs)})
    if empty:
        sys.stderr.write("[fsr_method_acc] WARNING: no fsacc files matched in {}\n".format(empty))
    df = pd.DataFrame(out)
    agg = df.groupby(["task", "level"]).agg(
        sup_mean=("sup_acc", lambda x: np.nanmean(x)),
        sup_q25=("sup_acc", lambda x: nanpct(x, 25)),
        sup_q75=("sup_acc", lambda x: nanpct(x, 75)),
        uns_mean=("uns_acc", lambda x: np.nanmean(x)),
        uns_q25=("uns_acc", lambda x: nanpct(x, 25)),
        uns_q75=("uns_acc", lambda x: nanpct(x, 75)),
        n_ds=("dataset", "nunique")).reset_index()
    return df, agg.sort_values(["task", "level"]).reset_index(drop=True)


def build_fsr_method_acc_fullfsr():
    """Write results/fsr_method_acc_fullfsr.csv (per-dataset detail, nine levels)."""
    df, _ = _compute()
    write_table(df, "fsr_method_acc_fullfsr.csv")
    return df


def build_fsr_method_acc_agg_fullfsr():
    """Write results/fsr_method_acc_agg_fullfsr.csv (aggregate, nine levels)."""
    _, agg = _compute()
    write_table(agg, "fsr_method_acc_agg_fullfsr.csv")
    return agg


if __name__ == "__main__":
    print("fsr_method_acc_fullfsr.csv: {} rows".format(len(build_fsr_method_acc_fullfsr())))
    print(build_fsr_method_acc_agg_fullfsr().to_string(index=False))
