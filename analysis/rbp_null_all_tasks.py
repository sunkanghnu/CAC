# -*- coding: utf-8 -*-
"""Exact Monte-Carlo null calibration of the PAPER's RBP group means.

Matches analysis/rbp.py exactly: real datasets only (synthetic excluded),
PRIMARY FSR<=50% first five k levels, RBP_mean over models -> over k ->
over datasets (L3, per method) -> over methods within a supervised group (L4).

H0: a method-selected subset is exchangeable with the q random subsets, so a
null pseudo-method is one random subset drawn per (dataset, k). The q baseline
accuracies are converted to mid-rank percentiles, which is exactly the RBP
definition used in production.

Reports, for each (task, supervised group): the null L4 band and the empirical
two-sided p of the observed group mean from results/rbp_summary.csv.
"""
from __future__ import annotations

import os
import sys
import glob
import numpy as np
import pandas as pd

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
sys.path.insert(0, os.path.join(ROOT, "analysis"))
sys.path.insert(0, ROOT)

from common import (TASKS, real_datasets, k_levels, SUPERSETS, ID2DISP,  # noqa: E402
                    cache_dir)

CACHE = os.path.join(ROOT, "cache")
RES = os.path.join(ROOT, "results")
OUT = os.path.join(HERE, "rbp_null_all_tasks.csv")
B = int(os.environ.get("NULL_B", "1500"))
rng = np.random.default_rng(20261112)


def midrank(ds, task, k):
    pat = os.path.join(cache_dir(ds), "baseline", "%s_k%d_q*_s42_*.npy" % (task, k))
    fs = sorted(f for f in glob.glob(pat) if f.endswith(".npy"))
    if not fs:
        raise FileNotFoundError(pat)
    # The cache stores one (q,) array per model (<task>_k<k>_q<q>_s42_<hash>_<MODEL>.npy),
    # so all model files for this (dataset, k) have to be stacked into (q, n_models).
    A = np.column_stack([np.load(f, allow_pickle=False).reshape(-1) for f in fs])
    q, nm = A.shape
    mid = np.empty_like(A, dtype=float)
    for c in range(nm):
        col = np.sort(A[:, c])
        less = np.searchsorted(col, A[:, c], side="left")
        leq = np.searchsorted(col, A[:, c], side="right")
        mid[:, c] = 100.0 * (less + 0.5 * (leq - less)) / q
    return mid


def n_methods(task, sup):
    vals = pd.read_csv(os.path.join(RES, "rbp_values.csv"))
    sub = vals[(vals.task == task) & (vals.supervised == sup)]
    return sub["method"].nunique()


def main():
    summ = pd.read_csv(os.path.join(RES, "rbp_summary.csv"))
    rows = []
    for task in TASKS:
        dss = real_datasets(task)
        by_ds = {}
        for ds in dss:
            for k in k_levels(ds, task):
                by_ds.setdefault(ds, []).append(midrank(ds, task, k))
        ncells = sum(len(v) for v in by_ds.values())
        print("[%s] datasets=%d cells=%d q=%d models=%d" %
              (task, len(dss), ncells, by_ds[dss[0]][0].shape[0],
               by_ds[dss[0]][0].shape[1]), flush=True)
        for sup in sorted(summ[summ.task == task]["supervised"].unique(), reverse=True):
            obs = float(summ[(summ.task == task) &
                             (summ.supervised == sup)]["mean"].iloc[0])
            nm = n_methods(task, sup)
            # Two dependence assumptions. "independent": a fresh random subset
            # per (dataset, k). "shared": ONE random subset index per dataset
            # reused across all k, i.e. maximal positive dependence across FSR
            # levels (a conservative upper bound on the null variance).
            for mode in ("independent", "shared"):
                l3, l4 = [], []
                for _ in range(B):
                    per_method = []
                    for _m in range(nm):
                        per_ds = []
                        for ds, mids in by_ds.items():
                            shared_idx = rng.integers(0, mids[0].shape[0])
                            v = [float(mid[shared_idx if mode == "shared"
                                        else rng.integers(0, mid.shape[0]), :].mean())
                                 for mid in mids]
                            per_ds.append(float(np.mean(v)))
                        per_method.append(float(np.mean(per_ds)))
                    l3.extend(per_method)
                    l4.append(float(np.mean(per_method)))
                l3 = np.asarray(l3)
                l4 = np.asarray(l4)
                p = 2.0 * min((l4 <= obs).mean(), (l4 >= obs).mean())
                rows.append({"task": task, "supervised": int(sup),
                             "null_mode": mode,
                             "n_datasets": len(dss), "n_methods": nm,
                             "observed_mean": obs,
                             "L3_sd": l3.std(),
                             "L3_band_lo": np.percentile(l3, 2.5),
                             "L3_band_hi": np.percentile(l3, 97.5),
                             "L4_sd": l4.std(),
                             "L4_band_lo": np.percentile(l4, 2.5),
                             "L4_band_hi": np.percentile(l4, 97.5),
                             "p_two_sided": p})
                print("  sup=%d n=%d obs=%.3f %-11s | L3 [%.2f,%.2f] | "
                      "L4 sd=%.3f [%.2f,%.2f] | p=%.4g" %
                      (sup, nm, obs, mode,
                       np.percentile(l3, 2.5), np.percentile(l3, 97.5),
                       l4.std(), np.percentile(l4, 2.5),
                       np.percentile(l4, 97.5), p), flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False)
    print("\nwrote", OUT)


if __name__ == "__main__":
    main()
