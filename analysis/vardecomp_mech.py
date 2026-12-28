# -*- coding: utf-8 -*-
"""analysis/vardecomp_mech.py: Experiment 3 supplementary "mechanism" stats (no plotting).

Module 1  pairwise interaction decomposition: method x dataset / fsr / model,
          splitting the residual interaction on top of the 4-way main effects (vardecomp.py).
Module 2a within-condition method-label permutation test: shuffle labels within (ds, FSR, model),
          recompute the 4-way method main effect N_PERM times for a null distribution, test observed significance.
Module 2b accuracy "within-condition ranking" control: rank acc_raw within (ds, FSR, model), then
          rerun the 4-way decomposition to test whether "unit reconstruction" explains the collapse of the dataset main effect.
Module 2c RBP 4-way decomposition control: same 4-way on per-unit rbp values.
Module 3  response surface: random-baseline accuracy range vs cross-method accuracy/CAC range.

Scope: all modules use PRIMARY FSR<=50% (first 5 levels). Nine-level FULLFSR is only for
       the fig4 CAC/TA trend (fsr_*.py), not here.
Output: results/vardecomp_mech_*.csv, results/resp_surface.csv.
One CSV per function: each build_*() writes only its own table.
"""
import os
from functools import lru_cache
import numpy as np
import pandas as pd
from common import (cache_dir, RES, CACHE, TASKS, real_datasets, k_cap_set, k_levels,                     REGR_ANOM_THR, write_table)

N_PERM = 500
RNG = np.random.default_rng(20261021)


# ---------------------------------------------------------------- load unit values
def load_units():
    """PRIMARY evaluation units {task: (c4, a4, r4)}, keyed by (method, ds, band, model)."""
    out = {}
    for task in TASKS:
        c4, a4, r4 = {}, {}, {}
        for ds in real_datasets(task):
            keep = k_cap_set(ds, task)
            cac = pd.read_csv(os.path.join(RES, ds, "cac_{}.csv".format(task)))
            rbp = pd.read_csv(os.path.join(RES, ds, "rbp_{}.csv".format(task)))
            cac = cac[cac["k"].isin(keep)]
            rbp = rbp[rbp["k"].isin(keep)]
            bands = {k: i + 1 for i, k in enumerate(sorted(cac["k"].unique()))}
            for (m, k, mo), g in cac.groupby(["metric", "k", "model"]):
                c4[(m, ds, bands[k], mo)] = float(g["cac_spearman"].mean())
            for (m, k, mo), g in rbp.groupby(["method", "k", "model"]):
                a4[(m, ds, bands[k], mo)] = float(g["acc_raw"].mean())
                r4[(m, ds, bands[k], mo)] = float(g["rbp"].mean())
        out[task] = (c4, a4, r4)
    return out


@lru_cache(maxsize=1)
def _units():
    """Load PRIMARY units once; shared by several build_* functions."""
    units = load_units()
    return ({t: units[t][0] for t in TASKS},
            {t: units[t][1] for t in TASKS},
            {t: units[t][2] for t in TASKS})


# ---------------------------------------------------------------- variance decomposition
def ss_of(values):
    v = np.asarray(list(values.values()), float)
    return float(((v - v.mean()) ** 2).sum())


def main_effect_ss(Y, axis):
    """Single-factor main-effect SS (same marginal method as vardecomp.py)."""
    grand = float(np.mean(list(Y.values())))
    ss = 0.0
    for lv in sorted({k[axis] for k in Y}):
        grp = np.array([Y[k] for k in Y if k[axis] == lv], float)
        ss += len(grp) * (grp.mean() - grand) ** 2
    return ss


def four_way(Y):
    """4-way main-effect shares + residual interaction; return dict (percent)."""
    ss_tot = ss_of(Y)
    out = {}
    for i, name in enumerate(["method", "dataset", "fsr", "model"]):
        out[name] = 100.0 * main_effect_ss(Y, i) / ss_tot
    out["interaction"] = 100.0 - sum(out[n] for n in ["method", "dataset", "fsr", "model"])
    return out


def pair_interaction_ss(Y, i, j):
    """SS of pairwise (i,j) cell means minus the two main effects = pairwise interaction SS."""
    grand = float(np.mean(list(Y.values())))
    s_pair = 0.0
    for key in sorted({(k[i], k[j]) for k in Y}):
        grp = np.array([Y[k] for k in Y if k[i] == key[0] and k[j] == key[1]], float)
        s_pair += len(grp) * (grp.mean() - grand) ** 2
    return s_pair - main_effect_ss(Y, i) - main_effect_ss(Y, j)


def four_way_with_pairs(Y):
    """Main effects + pairwise interactions + higher-order residual (percent)."""
    ss_tot = ss_of(Y)
    me = {n: main_effect_ss(Y, i) for i, n in enumerate(["method", "dataset", "fsr", "model"])}
    pairs = {}
    for (i, j), name in [((0, 1), "md"), ((0, 2), "mf"), ((0, 3), "mm")]:
        pairs[name] = pair_interaction_ss(Y, i, j)
    high = ss_tot - sum(me.values()) - sum(pairs.values())
    out = {n: 100.0 * s / ss_tot for n, s in me.items()}
    out.update({n: 100.0 * s / ss_tot for n, s in pairs.items()})
    out["high_order"] = 100.0 * high / ss_tot
    return out


def four_way_with_pairs_full(Y):
    """Full pairwise: all 6 pairwise interactions (supplementary)."""
    ss_tot = ss_of(Y)
    me = {n: main_effect_ss(Y, i) for i, n in enumerate(["method", "dataset", "fsr", "model"])}
    pairs = {}
    for (i, j), name in [((0, 1), "md"), ((0, 2), "mf"), ((0, 3), "mm"),
                         ((1, 2), "df"), ((1, 3), "dm"), ((2, 3), "fm")]:
        pairs[name] = pair_interaction_ss(Y, i, j)
    high = ss_tot - sum(me.values()) - sum(pairs.values())
    out = {n: 100.0 * s / ss_tot for n, s in me.items()}
    out.update({n: 100.0 * s / ss_tot for n, s in pairs.items()})
    out["high_order"] = 100.0 * high / ss_tot
    return out


# ---------------------------------------------------------------- Module 1
def _pairs(full=False):
    c4m, a4m, _ = _units()
    fn = four_way_with_pairs_full if full else four_way_with_pairs
    rows = []
    for task in TASKS:
        for name, Y in [("CAC", c4m[task]), ("ACC", a4m[task])]:
            r = fn(Y)
            row = {"task": task, "metric": name,
                   "method_pct": r["method"], "dataset_pct": r["dataset"],
                   "fsr_pct": r["fsr"], "model_pct": r["model"],
                   "md_pct": r["md"], "mf_pct": r["mf"], "mm_pct": r["mm"]}
            if full:
                row.update({"df_pct": r["df"], "dm_pct": r["dm"], "fm_pct": r["fm"]})
            row["high_order_pct"] = r["high_order"]
            rows.append(row)
    return pd.DataFrame(rows)


def build_vardecomp_mech_pairs():
    """Write results/vardecomp_mech_pairs.csv (3 pairwise interactions)."""
    df = _pairs(full=False)
    write_table(df, "vardecomp_mech_pairs.csv")
    return df


def build_vardecomp_mech_pairs_full():
    """Write results/vardecomp_mech_pairs_full.csv (6 pairwise interactions, supplementary)."""
    df = _pairs(full=True)
    write_table(df, "vardecomp_mech_pairs_full.csv")
    return df


# ---------------------------------------------------------------- Module 2a
def permuted_method_pct(Y, n=N_PERM):
    """Shuffle method labels within (ds, FSR, model) and recompute the method main-effect share."""
    keys = sorted(Y)
    methods = sorted({k[0] for k in keys})
    cond_of = {k: (k[1], k[2], k[3]) for k in keys}
    vals = np.array([Y[k] for k in keys], float)
    grand = vals.mean()
    ss_tot = float(((vals - grand) ** 2).sum())
    perms = np.empty(n)
    cond_keys = sorted(set(cond_of.values()))
    idx_by_cond = {c: [i for i, k in enumerate(keys) if cond_of[k] == c]
                   for c in cond_keys}
    masks = {m: np.array([k[0] == m for k in keys], bool) for m in methods}
    for it in range(n):
        shuffled = vals.copy()
        for c in cond_keys:
            pos = idx_by_cond[c]
            shuffled[pos] = RNG.permutation(vals[pos])
        ss_m = 0.0
        for m in methods:
            sel = shuffled[masks[m]]
            ss_m += len(sel) * (sel.mean() - grand) ** 2
        perms[it] = 100.0 * ss_m / ss_tot
    return perms


@lru_cache(maxsize=1)
def _perm_results():
    """Run the permutation test once; two tables share the same null distribution."""
    c4m, a4m, _ = _units()
    rows, dist_rows = [], []
    for task in TASKS:
        for name, Y in [("CAC", c4m[task]), ("ACC", a4m[task])]:
            obs = four_way(Y)["method"]
            perm = permuted_method_pct(Y)
            rows.append({"task": task, "metric": name, "obs_method_pct": obs,
                         "perm_p50": float(np.percentile(perm, 50)),
                         "perm_p95": float(np.percentile(perm, 95)),
                         "perm_p99": float(np.percentile(perm, 99)),
                         "perm_max": float(perm.max()),
                         "p_value": float((perm >= obs).mean())})
            for i, v in enumerate(perm):
                dist_rows.append({"task": task, "metric": name, "iter": i,
                                  "perm_method_pct": float(v)})
    return pd.DataFrame(rows), pd.DataFrame(dist_rows)


def build_vardecomp_mech_perm():
    """Write results/vardecomp_mech_perm.csv (permutation test summary)."""
    df, _ = _perm_results()
    write_table(df, "vardecomp_mech_perm.csv")
    return df


def build_vardecomp_mech_perm_dist():
    """Write results/vardecomp_mech_perm_dist.csv (null distribution detail)."""
    _, dist = _perm_results()
    write_table(dist, "vardecomp_mech_perm_dist.csv")
    return dist


# ---------------------------------------------------------------- Module 2b
def rank_within_condition(a4):
    """Average rank of method acc_raw within (ds, FSR, model); return a new dict."""
    out = {}
    groups = {}
    for k, v in a4.items():
        groups.setdefault((k[1], k[2], k[3]), {})[k[0]] = v
    for cond, mvals in groups.items():
        items = sorted(mvals.items())
        arr = np.array([v for _, v in items], float)
        ranks = pd.Series(arr).rank(method="average").to_numpy()
        for (m, _), rk in zip(items, ranks):
            out[(m, cond[0], cond[1], cond[2])] = float(rk)
    return out


def build_vardecomp_mech_ranked():
    """Write results/vardecomp_mech_ranked.csv (accuracy within-condition ranking control)."""
    _, a4m, _ = _units()
    rows = []
    for task in TASKS:
        ranked = rank_within_condition(a4m[task])
        r_orig = four_way(a4m[task])
        r_rk = four_way(ranked)
        rows.append({"task": task, "metric": "ACC", "dataset_pct": r_orig["dataset"],
                     "method_pct": r_orig["method"], "interaction_pct": r_orig["interaction"]})
        rows.append({"task": task, "metric": "ACC_ranked",
                     "dataset_pct": r_rk["dataset"], "method_pct": r_rk["method"],
                     "interaction_pct": r_rk["interaction"]})
    df = pd.DataFrame(rows)
    write_table(df, "vardecomp_mech_ranked.csv")
    return df


# ---------------------------------------------------------------- Module 2c
def build_vardecomp_mech_rbp4way():
    """Write results/vardecomp_mech_rbp4way.csv (RBP 4-way decomposition)."""
    _, _, r4m = _units()
    rows = []
    for task in TASKS:
        r = four_way(r4m[task])
        rows.append({"task": task, "metric": "RBP", "method_pct": r["method"],
                     "dataset_pct": r["dataset"], "fsr_pct": r["fsr"],
                     "model_pct": r["model"], "interaction_pct": r["interaction"]})
    df = pd.DataFrame(rows)
    write_table(df, "vardecomp_mech_rbp4way.csv")
    return df


# ---------------------------------------------------------------- Module 3
def _rng_by_level(task):
    """Random-baseline accuracy range over the first 5 PRIMARY levels (cross-dataset nanmean); self-contained."""
    per_level = {}
    for ds in real_datasets(task):
        base_dir = os.path.join(cache_dir(ds), "baseline")
        files = {}
        if os.path.isdir(base_dir):
            files = {int(f.split("_k")[1].split("_")[0]): f for f in
                     os.listdir(base_dir) if f.startswith(task + "_k")}
        for j, k in enumerate(k_levels(ds, task), start=1):
            if k not in files:
                continue
            b = np.load(os.path.join(base_dir, files[k])).astype(float)
            bm = b.copy()
            if task == "regression":
                bm[bm < REGR_ANOM_THR] = np.nan
            per_level.setdefault(j, []).append(
                float(np.nanmean(np.nanmax(bm, axis=0) - np.nanmin(bm, axis=0))))
    return {j: float(np.nanmean(v)) for j, v in per_level.items()}


def build_resp_surface():
    """Write results/resp_surface.csv (PRIMARY response surface: random-baseline vs cross-method range)."""
    c4a, a4a, _ = _units()
    rows = []
    for task in TASKS:
        Yc, Ya = c4a[task], a4a[task]
        for ds in real_datasets(task):
            for band in sorted({k[2] for k in Yc if k[1] == ds}):
                cac_m, acc_m = {}, {}
                for k, v in Yc.items():
                    if k[1] == ds and k[2] == band:
                        cac_m.setdefault(k[0], []).append(v)
                for k, v in Ya.items():
                    if k[1] == ds and k[2] == band:
                        acc_m.setdefault(k[0], []).append(v)
                cac = np.array([np.mean(v) for v in cac_m.values()])
                acc = np.array([np.mean(v) for v in acc_m.values()])
                rows.append({"task": task, "dataset": ds, "level": band,
                             "cac_range": float(cac.max() - cac.min()),
                             "acc_range": float(acc.max() - acc.min()),
                             "cac_sd": float(cac.std())})
    rs = pd.DataFrame(rows)
    agg = rs.groupby(["task", "level"]).agg(
        acc_range_mean=("acc_range", "mean"),
        acc_range_q25=("acc_range", lambda x: np.percentile(x, 25)),
        acc_range_q75=("acc_range", lambda x: np.percentile(x, 75)),
        cac_range_mean=("cac_range", "mean"), cac_sd_mean=("cac_sd", "mean"),
        n_ds=("dataset", "nunique")).reset_index()
    rng_rows = [{"task": task, "level": lev, "rng_mean": v}
                for task in TASKS for lev, v in _rng_by_level(task).items()]
    agg = agg.merge(pd.DataFrame(rng_rows), on=["task", "level"], how="left")
    agg = agg.sort_values(["task", "level"]).reset_index(drop=True)
    write_table(agg, "resp_surface.csv")
    return agg


if __name__ == "__main__":
    for fn in (build_vardecomp_mech_pairs, build_vardecomp_mech_pairs_full,
               build_vardecomp_mech_perm, build_vardecomp_mech_perm_dist,
               build_vardecomp_mech_ranked, build_vardecomp_mech_rbp4way,
               build_resp_surface):
        df = fn()
        print("{}: {} rows".format(fn.__name__, len(df)))
