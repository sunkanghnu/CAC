# -*- coding: utf-8 -*-
"""permutation calibration for the (dataset, level) cells whose subset
pool is structurally smaller than q = 200.

Why
---
For a few datasets the number of distinct subsets of size k is below q = 200,
so the pipeline draws q_eff = min(200, C(p, k)) subsets instead (the pooled
files carry q_eff in their name, e.g. `classification_k2_q78_s42.npy`).  Those
cells therefore have their own analytic band, 1.96 / sqrt(q_eff - 1), and they
cannot be judged against 0.139 without saying so.

What
----
For the 15 (dataset, level) combinations found in the cache, this script
recomputes the CAC of every cell from the q_eff-length vectors, checks it
against the published value, and permutes the objective to obtain

    c_emp        empirical 95% quantile of |rho*| at this q_eff
    c_analytic   1.96 / sqrt(q_eff - 1)
    r_ratio      c_emp / c_analytic (should be ~1 if the scaling is right)
    level_fixed  share of |rho*| above 0.139 (the manuscript's fixed yardstick)
    level_own    share of |rho*| above c_analytic (the cell's own band)

Only ACC is computed; the two alternative clustering objectives are out of
scope by decision.
"""
from __future__ import annotations

import glob
import os
import re
import zlib

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import rankdata

import null_band_lib as C

CFG = C.config()
CHUNK = 40
TASK_FILE = {"classification": "cac_classification.csv",
             "regression": "cac_regression.csv",
             "clustering": "cac_clustering.csv"}


def edge_levels():
    """(dataset, task, tag, k, q_eff) for every level with q_eff < 200."""
    reg = C.registry()
    out = []
    for name, info in reg.items():
        task, tag = info["task"], info["tag"]
        pub = os.path.join(C.RES, name, TASK_FILE[task])
        if not os.path.exists(pub):
            continue
        k_pub = sorted(int(x) for x in pd.read_csv(
            pub, encoding="utf-8-sig")["k"].unique())
        q_of = {}
        for f in glob.glob(os.path.join(C.CACHE, tag, "subsets",
                                        "%s_k*_q*_s42.npy" % task)):
            m = re.search(r"_k(\d+)_q(\d+)_s", os.path.basename(f))
            if m:
                q_of[int(m.group(1))] = int(m.group(2))
        for k in k_pub:
            q = q_of.get(k, int(CFG["q"]))
            if q != int(CFG["q"]):
                out.append((name, task, tag, k, q))
    return out


def cells_for(name, task, tag, k, q):
    """Every (model, criterion) cell of one (dataset, level)."""
    crits = C.metric_files(tag, task, k, q)
    tasks = []
    for (bk, model), obj_path in sorted(C.baseline_files(tag, task, q).items()):
        if bk != k:
            continue
        for method, cp in crits.items():
            tasks.append((name, task, k, q, model, method, cp, obj_path))
    return tasks


def one(t):
    ds, task, k, q, model, method, crit_path, obj_path = t
    obj = C.load_vector(obj_path, q)
    crit = C.load_vector(crit_path, q)

    ra = rankdata(obj)
    rb = rankdata(crit)
    za = (ra - ra.mean()) / np.sqrt(((ra - ra.mean()) ** 2).sum())
    zb = (rb - rb.mean()) / np.sqrt(((rb - rb.mean()) ** 2).sum())
    rho_obs = float(za @ zb)

    seed = [int(CFG["seed_base"]),
            int(zlib.crc32(("%s|%s|ACC|%d|%s|%s" %
                            (ds, task, k, model, method)).encode()))]
    rng = np.random.default_rng(seed)
    idx = rng.permuted(np.tile(np.arange(q, dtype=np.int32),
                              (int(CFG["n_perm"]), 1)), axis=1)
    rho = za[idx] @ zb

    c_analytic = 1.96 / np.sqrt(q - 1)
    _, counts = np.unique(obj, return_counts=True)
    return dict(dataset=ds, task=task, objective="ACC", k=int(k), model=model,
                method=method, q=int(q), n_perm=int(CFG["n_perm"]),
                n_unique_obj=int(counts.size),
                tie_frac_obj=float(1.0 - counts.size / q),
                rho_obs=rho_obs,
                c_emp=float(np.quantile(np.abs(rho), 1.0 - float(CFG["alpha"]))),
                c_analytic=float(c_analytic),
                r_ratio=float(np.quantile(np.abs(rho), 1.0 - float(CFG["alpha"]))
                              / c_analytic),
                level_fixed=float(np.mean(np.abs(rho) > float(CFG["analytic_band"]))),
                level_own=float(np.mean(np.abs(rho) > c_analytic)),
                p_perm=float((1 + np.sum(np.abs(rho) >= abs(rho_obs))) /
                             (int(CFG["n_perm"]) + 1)))


def _chunk(ch):
    return [one(t) for t in ch]


def run():
    levels = edge_levels()
    print("edge levels: %d" % len(levels))
    tasks = []
    for name, task, tag, k, q in levels:
        tasks.extend(cells_for(name, task, tag, k, q))
    print("edge cells: %d" % len(tasks))

    chunks = [tasks[i:i + CHUNK] for i in range(0, len(tasks), CHUNK)]
    res = Parallel(n_jobs=int(CFG["jobs"]), verbose=0)(
        delayed(_chunk)(ch) for ch in chunks)
    df = pd.DataFrame([r for part in res for r in part])

    extra = []
    for ds, g in df.groupby("dataset"):
        task = g["task"].iloc[0]
        for key, (cac, p) in C.published_cac(ds, task).items():
            if task == "clustering":
                k, model, method, metric = key
            else:
                (k, model, method), metric = key, "ACC"
            if metric != "ACC":
                continue
            extra.append((ds, int(k), model, method, metric, cac, p))
    pub = pd.DataFrame(extra, columns=["dataset", "k", "model", "method",
                                       "objective", "published_cac",
                                       "published_p"])
    df = df.merge(pub, on=["dataset", "k", "model", "method", "objective"],
                  how="left")
    df["dcac"] = df["rho_obs"].abs() - df["published_cac"]

    path = os.path.join(C.OUT, "perm_null_lowq.csv")
    df.to_csv(path, index=False, encoding="utf-8-sig")
    print("rows: %d  |dcac| max: %.3e  unmatched: %d"
          % (len(df), float(df["dcac"].abs().max()),
             int(df["published_cac"].isna().sum())))
    print(df.groupby(["dataset", "k", "q"])
            .agg(cells=("q", "size"),
                 r=("r_ratio", "median"),
                 fixed=("level_fixed", "median"),
                 own=("level_own", "median"))
            .to_string())
    return df


if __name__ == "__main__":
    run()
