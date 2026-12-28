# -*- coding: utf-8 -*-
"""per-cell permutation null band of |rho| versus the analytic 0.139.

Why this exists
---------------
The manuscript treats |CAC| < 0.139 as a no-information band, with 0.139 =
1.96 / sqrt(q - 1) and q = 200.  That limit is the 95% two-sided quantile of the
Spearman rho null distribution *for a continuous statistic*.  Every objective
used here is not continuous: classification accuracy is `correct / n_test`, so a
length-200 vector can hold at most n_test + 1 distinct values and, on the small
test sets, collapses to a few dozen.  Ties change the null distribution of a
rank correlation, so the analytic number cannot be assumed to hold verbatim.

What is computed
----------------
For each cell (dataset, objective, k, model, criterion) the pairing between the
objective vector and the criterion vector is destroyed by permuting the
objective, and |rho| is recomputed n_perm times.  Two outputs per cell:

  c_emp     the 95% quantile of |rho*| (the honest band for this cell)
  level     the share of |rho*| exceeding 0.139 (the actual size of the
            analytic band on this cell)

plus a permutation p-value for the observed |rho|, which needs no normality
assumption at all.

Exactly reproduces `compute_cac`: Spearman rho on average ranks, so ties are
handled as scipy does.  Permutation seeds are derived per cell from a seed base
that is independent of the experiment seed 42.
"""
from __future__ import annotations

import os
import zlib

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import rankdata

import null_band_lib as C

CHUNK = 60
CFG = C.config()


def _cell(t):
    ds, task, objective, tag, k, model, method, crit_path, obj_path = t
    q, n_perm, alpha = CFG["q"], int(CFG["n_perm"]), float(CFG["alpha"])

    obj = C.load_vector(obj_path, q)
    crit = C.load_vector(crit_path, q)

    ra = rankdata(obj)
    rb = rankdata(crit)
    za = (ra - ra.mean()) / np.sqrt(((ra - ra.mean()) ** 2).sum())
    zb = (rb - rb.mean()) / np.sqrt(((rb - rb.mean()) ** 2).sum())
    rho_obs = float(za @ zb)

    seed = [int(CFG["seed_base"]),
            int(zlib.crc32(("%s|%s|%s|%d|%s|%s"
                             % (ds, task, objective, k, model, method)).encode()))]
    rng = np.random.default_rng(seed)
    idx = rng.permuted(np.tile(np.arange(q, dtype=np.int32), (n_perm, 1)), axis=1)
    rho = za[idx] @ zb

    _, counts = np.unique(obj, return_counts=True)
    return dict(
        dataset=ds, task=task, objective=objective, k=int(k), model=model,
        method=method, q=q, n_perm=n_perm,
        n_unique_obj=int(counts.size),
        tie_frac_obj=float(1.0 - counts.size / q),
        rho_obs=rho_obs,
        c_emp=float(np.quantile(np.abs(rho), 1.0 - alpha)),
        level=float(np.mean(np.abs(rho) > CFG["analytic_band"])),
        p_perm=float((1 + np.sum(np.abs(rho) >= abs(rho_obs))) / (n_perm + 1)),
    )


def _build_tasks():
    q = CFG["q"]
    reg = C.registry()
    out = []
    for name, info in reg.items():
        task, tag = info["task"], info["tag"]
        crit_by_k = {}
        for (k, model), path in C.baseline_files(tag, task, q).items():
            objectives = {"ACC": path}
            if task == "clustering":
                for metric in ("ari", "nmi"):
                    p = os.path.join(C.OUT, "objvec",
                                     "%s__%s_k%d_%s.npy" % (name, metric, k, model))
                    if os.path.exists(p):
                        objectives[metric.upper()] = p
            crits = crit_by_k.setdefault(k, C.metric_files(tag, task, k, q))
            for metric, objp in objectives.items():
                for method, cp in crits.items():
                    out.append((name, task, metric, tag, k, model, method, cp, objp))
    return out


def _chunk(ch):
    return [_cell(t) for t in ch]


def _published_frame(df, cfg):
    recs = []
    for name in df["dataset"].unique():
        task = df.loc[df["dataset"] == name, "task"].iloc[0]
        for key, (cac, p) in C.published_cac(name, task).items():
            if task == "clustering":
                k, model, method, metric = key
            else:
                (k, model, method), metric = key, "ACC"
            recs.append((name, int(k), model, method, metric, cac, p))
    return pd.DataFrame(recs, columns=["dataset", "k", "model", "method",
                                       "objective", "published_cac",
                                       "published_p"])


def run():
    cfg = CFG
    os.makedirs(C.OUT, exist_ok=True)
    tasks = _build_tasks()
    print("cells: %d" % len(tasks))
    chunks = [tasks[i:i + CHUNK] for i in range(0, len(tasks), CHUNK)]
    res = Parallel(n_jobs=int(cfg["jobs"]), verbose=5)(
        delayed(_chunk)(ch) for ch in chunks)

    df = pd.DataFrame([r for part in res for r in part])
    pub = _published_frame(df, cfg)
    df = df.merge(pub, on=["dataset", "k", "model", "method", "objective"],
                  how="left")
    df["dcac"] = df["rho_obs"].abs() - df["published_cac"]
    df["band_analytic"] = df["rho_obs"].abs() > cfg["analytic_band"]
    df["band_emp"] = df["rho_obs"].abs() > df["c_emp"]
    df["c_ratio"] = df["c_emp"] / cfg["analytic_band"]

    df.to_csv(os.path.join(C.OUT, "perm_null_cells.csv"), index=False,
              encoding="utf-8-sig")
    print("rows: %d  |dcac| max: %.3e  unmatched published: %d"
          % (len(df), df["dcac"].abs().max(), int(df["published_cac"].isna().sum())))

    summ = (df.groupby(["task", "objective"])
              .agg(cells=("k", "size"),
                   c_emp_median=("c_emp", "median"),
                   c_emp_min=("c_emp", "min"),
                   c_emp_max=("c_emp", "max"),
                   level_median=("level", "median"),
                   level_max=("level", "max"),
                   tie_frac_median=("tie_frac_obj", "median"),
                   decl_analytic=("band_analytic", "sum"),
                   decl_emp=("band_emp", "sum"))
              .reset_index())
    summ["c_ratio"] = summ["c_emp_median"] / cfg["analytic_band"]
    summ.to_csv(os.path.join(C.OUT, "perm_null_summary.csv"), index=False,
                encoding="utf-8-sig")
    print(summ.to_string(index=False))
    return df


if __name__ == "__main__":
    run()
