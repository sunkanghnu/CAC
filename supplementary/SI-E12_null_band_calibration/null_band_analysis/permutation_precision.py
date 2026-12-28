# -*- coding: utf-8 -*-
"""how much of the cell-to-cell spread of the empirical band is noise?

`c_emp` varies between 0.132 and 0.157 across cells even though the analytic
value is 0.13895 everywhere.  Two candidate explanations: (i) the tie structure
genuinely reshapes the null distribution, (ii) the 95% quantile is estimated
from a finite number of permutations.  This script repeats a stratified
subsample of cells with a ten-fold larger permutation budget and compares both
estimates on identical cells.

Output: out/perm_precision.csv, out/perm_precision_summary.csv
"""
from __future__ import annotations

import os
import zlib

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import rankdata

import null_band_lib as C
from s3_perm_null_band import _build_tasks

N_SMALL = 1000
N_LARGE = 10000
PER_TASK = 60


def _band(t, n_perm, seed_tag):
    ds, task, objective, tag, k, model, method, crit_path, obj_path = t
    q = C.config()["q"]
    obj = C.load_vector(obj_path, q)
    crit = C.load_vector(crit_path, q)
    ra, rb = rankdata(obj), rankdata(crit)
    za = (ra - ra.mean()) / np.sqrt(((ra - ra.mean()) ** 2).sum())
    zb = (rb - rb.mean()) / np.sqrt(((rb - rb.mean()) ** 2).sum())
    seed = [int(C.config()["seed_base"]), int(zlib.crc32(
        ("%s|%s|%d|%s|%s|%s" % (ds, objective, k, model, method, seed_tag)).encode()))]
    rng = np.random.default_rng(seed)
    idx = rng.permuted(np.tile(np.arange(q, dtype=np.int32), (n_perm, 1)), axis=1)
    rho = za[idx] @ zb
    return dict(dataset=ds, task=task, objective=objective, k=int(k),
                model=model, method=method, n_perm=n_perm,
                c_emp=float(np.quantile(np.abs(rho), 0.95)),
                level=float(np.mean(np.abs(rho) > C.config()["analytic_band"])))


def run():
    cfg = C.config()
    tasks = _build_tasks()
    df = pd.DataFrame(tasks, columns=["dataset", "task", "objective", "tag",
                                      "k", "model", "method", "crit", "obj"])
    df["_r"] = np.random.default_rng(7).random(len(df))
    samp = (df.sort_values("_r")
              .groupby(["task", "objective"], as_index=False)
              .head(PER_TASK)
              .reset_index(drop=True))
    tuples = [tuple(r) for r in samp[["dataset", "task", "objective", "tag", "k",
                                     "model", "method", "crit", "obj"]].values]
    print("subsample cells: %d" % len(tuples))

    small = Parallel(n_jobs=int(cfg["jobs"]), verbose=5)(
        delayed(_band)(t, N_SMALL, "prec-small") for t in tuples)
    large = Parallel(n_jobs=int(cfg["jobs"]), verbose=5)(
        delayed(_band)(t, N_LARGE, "prec-large") for t in tuples)

    a = pd.DataFrame(small)
    b = pd.DataFrame(large)
    b = b.drop(columns=["n_perm"]).rename(columns={"c_emp": "c_emp_large",
                                                   "level": "level_large"})
    a = a.drop(columns=["n_perm"]).rename(columns={"c_emp": "c_emp_small",
                                                   "level": "level_small"})
    m = a.merge(b, on=["dataset", "task", "objective", "k", "model", "method"])
    m.to_csv(os.path.join(C.OUT, "perm_precision.csv"), index=False,
             encoding="utf-8-sig")

    summ = (m.groupby(["task", "objective"])
             .agg(cells=("k", "size"),
                  sd_small=("c_emp_small", "std"),
                  sd_large=("c_emp_large", "std"),
                  mean_small=("c_emp_small", "mean"),
                  mean_large=("c_emp_large", "mean"),
                  level_large_mean=("level_large", "mean"),
                  tie_med=("dataset", lambda s: np.nan))
             .reset_index())
    summ["sd_ratio"] = summ["sd_small"] / summ["sd_large"]
    summ["analytic"] = cfg["analytic_band"]
    summ = summ.drop(columns=["tie_med"])
    summ.to_csv(os.path.join(C.OUT, "perm_precision_summary.csv"), index=False,
                encoding="utf-8-sig")
    print(summ.round(4).to_string(index=False))
    print("\noverall sd_small %.4f  sd_large %.4f  ratio %.2f"
          % (m["c_emp_small"].std(), m["c_emp_large"].std(),
             m["c_emp_small"].std() / m["c_emp_large"].std()))
    return m


if __name__ == "__main__":
    run()
