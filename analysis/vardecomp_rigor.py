# -*- coding: utf-8 -*-
"""analysis/vardecomp_rigor.py: three rigour checks for the 4-way decomposition.

Module R1  block permutation: method labels permuted jointly across the 25 (band, model)
           cells *within one dataset*, so a method keeps its within-dataset cross-condition
           profile; only cross-dataset comparability is destroyed. Strict complement of the
           per-cell permutation in vardecomp_mech.py (which destroys A x D / A x R / A x M).
Module R2  per-dataset 3-way decomposition (A x R x M) of CAC and ACC: turns "the TA method
           signal is swamped" from a pooled claim into a per-dataset distribution.
Module R3  omega^2 (df-corrected effect size) next to the plain SS share, because A has 30
           (16) levels while D has 10 (6): SS shares are not df-neutral.

Scope identical to vardecomp_mech.py: PRIMARY FSR<=50%, first five levels, 22 real datasets.
Output: results/vardecomp_blockperm.csv, vardecomp_perdataset.csv, vardecomp_omega2.csv.
"""
import numpy as np
import pandas as pd

from common import TASKS, write_table
from vardecomp_mech import main_effect_ss, four_way, _units

N_PERM = 500
RNG = np.random.default_rng(20261201)


# ---------------------------------------------------------------- helpers
def _ss(values, labels, grand, n_levels):
    """SS of a marginal main effect from parallel value/label arrays."""
    ss = 0.0
    for lv in range(n_levels):
        sel = values[labels == lv]
        if sel.size:
            ss += sel.size * (sel.mean() - grand) ** 2
    return ss


def _encode(Y):
    """Encode a unit dict into parallel arrays (values, A, D, R, M codes)."""
    keys = sorted(Y)
    vals = np.array([Y[k] for k in keys], float)
    codes = {}
    for axis, name in enumerate(["A", "D", "R", "M"]):
        levels = sorted({k[axis] for k in keys})
        codes[name] = (np.array([levels.index(k[axis]) for k in keys]), len(levels))
    return keys, vals, codes


# ---------------------------------------------------------------- R1 block permutation
def block_perm(Y, n=N_PERM):
    """Permute method labels jointly across all (band, model) cells of one dataset."""
    keys, vals, codes = _encode(Y)
    a_code, a_lv = codes["A"]
    grand = vals.mean()
    ss_tot = float(((vals - grand) ** 2).sum())

    # Per dataset: index list per (band, model) cell, ordered by method code (keys sorted).
    cells_by_ds = {}
    for i, k in enumerate(keys):
        cells_by_ds.setdefault(k[1], {}).setdefault((k[2], k[3]), []).append(i)
    idx_by_ds = {d: [np.array(v) for v in cells.values()]
                 for d, cells in cells_by_ds.items()}

    perms = np.empty(n)
    for it in range(n):
        sh = vals.copy()
        for _d, cell_list in idx_by_ds.items():
            perm = RNG.permutation(a_lv)
            for pos in cell_list:
                sh[pos] = vals[pos][perm]
        perms[it] = 100.0 * _ss(sh, a_code, grand, a_lv) / ss_tot
    return perms


def build_blockperm():
    c4, a4, _ = _units()
    rows = []
    for task in TASKS:
        for name, Y in [("CAC", c4[task]), ("ACC", a4[task])]:
            obs = four_way(Y)["method"]
            perm = block_perm(Y)
            p99 = float(np.percentile(perm, 99))
            rows.append({
                "task": task, "metric": name,
                "obs_method_pct": obs,
                "block_p50": float(np.percentile(perm, 50)),
                "block_p95": float(np.percentile(perm, 95)),
                "block_p99": p99,
                "block_max": float(perm.max()),
                "p_block": float((1 + (perm >= obs).sum()) / (1 + len(perm))),
                "ratio_to_p99": obs / p99,
            })
    df = pd.DataFrame(rows)
    write_table(df, "vardecomp_blockperm.csv")
    return df


# ---------------------------------------------------------------- R2 per-dataset 3-way
def build_perdataset():
    c4, a4, _ = _units()
    rows = []
    for task in TASKS:
        for name, Y in [("CAC", c4[task]), ("ACC", a4[task])]:
            for ds in sorted({k[1] for k in Y}):
                sub = {k: v for k, v in Y.items() if k[1] == ds}
                keys = sorted(sub)
                vals = np.array([sub[k] for k in keys], float)
                grand = vals.mean()
                ss_tot = float(((vals - grand) ** 2).sum())
                shares = {}
                for axis, fname in [(0, "method"), (2, "fsr"), (3, "model")]:
                    levels = sorted({k[axis] for k in keys})
                    code = np.array([levels.index(k[axis]) for k in keys])
                    shares[fname] = 100.0 * _ss(vals, code, grand, len(levels)) / ss_tot
                shares["interaction"] = 100.0 - sum(shares.values())
                shares.update({"task": task, "metric": name, "dataset": ds,
                               "n_cells": len(keys)})
                rows.append(shares)
    df = pd.DataFrame(rows)[["task", "metric", "dataset", "n_cells", "method",
                             "fsr", "model", "interaction"]]
    write_table(df, "vardecomp_perdataset.csv")
    return df


# ---------------------------------------------------------------- R3 omega^2
def omega2(Y):
    """df-corrected omega^2 per factor, with the interaction SS as the error term."""
    keys, vals, codes = _encode(Y)
    n = vals.size
    grand = vals.mean()
    ss_tot = float(((vals - grand) ** 2).sum())
    out = {}
    ss_main = 0.0
    df_main = 0
    for name in ["A", "D", "R", "M"]:
        code, lv = codes[name]
        ss = _ss(vals, code, grand, lv)
        ss_main += ss
        df_main += lv - 1
        out[name] = (ss, lv - 1)
    ss_res = ss_tot - ss_main
    df_res = n - 1 - df_main
    ms_res = ss_res / df_res
    res = {"ss_tot": ss_tot, "ss_res": ss_res, "df_res": df_res, "ms_res": ms_res}
    for name, (ss, df) in out.items():
        ms = ss / df
        w = (ss - df * ms_res) / (ss_tot + ms_res)   # fixed-effects omega^2
        res[name] = {"ss_pct": 100.0 * ss / ss_tot, "omega2_pct": 100.0 * w,
                     "ms_over_res": ms / ms_res, "df": df}
    return res


def build_omega2():
    c4, a4, r4 = _units()
    rows = []
    for task in TASKS:
        for name, Y in [("CAC", c4[task]), ("ACC", a4[task]), ("RBP", r4[task])]:
            res = omega2(Y)
            row = {"task": task, "metric": name,
                   "df_res": res["df_res"], "ms_res": res["ms_res"]}
            for f in ["A", "D", "R", "M"]:
                row[f + "_ss_pct"] = res[f]["ss_pct"]
                row[f + "_omega2_pct"] = res[f]["omega2_pct"]
                row[f + "_F_vs_inter"] = res[f]["ms_over_res"]
            rows.append(row)
    df = pd.DataFrame(rows)
    write_table(df, "vardecomp_omega2.csv")
    return df


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    bp = build_blockperm()
    print("=== R1 block permutation (method labels permuted within dataset) ===")
    print(bp.round(3).to_string(index=False))
    pds = build_perdataset()
    print("\n=== R2 per-dataset 3-way (A x R x M): method-share summary ===")
    sm = (pds.groupby(["task", "metric"])["method"]
              .agg(["min", "median", "max", "mean"]).round(2))
    print(sm.to_string())
    print("\nper-dataset method share:")
    print(pds.pivot_table(index=["task", "dataset"], columns="metric",
                          values="method").round(2).to_string())
    om = build_omega2()
    print("\n=== R3 omega^2 (df-corrected) vs plain SS share ===")
    print(om.round(2).to_string(index=False))
