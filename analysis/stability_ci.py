# -*- coding: utf-8 -*-
"""Cluster-bootstrap uncertainty for stability comparisons and Spearman-Kendall CAC.

Resampling unit is the dataset, because dataset-level stability summaries are
averaged across datasets and observations within a dataset are not independent.
All point estimates reproduce results/stability_summary.csv (MC / RC; same
N_METHODS convention as analysis/stability.py).

Outputs
-------
results/stability_ci.csv
    MC / RC: dataset cluster-bootstrap 95% intervals.
    DC: delete-one-dataset jackknife intervals (normal approximation),
    because bootstrapping datasets with replacement duplicates raters in
    Kendall's W and inflates concordance.
    Columns: task, metric, mean, lo, hi, diff_cac_minus_ta, diff_lo, diff_hi,
    n_datasets.
results/stability_direction.csv
    per-dataset MC values used in the paired comparison
results/stability_spearman_kendall_ci.csv
    mean Spearman-CAC, mean Kendall-CAC, paired difference and absolute
    difference with cluster-bootstrap 95% intervals, overall and by task.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, kendalltau

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import common  # noqa: E402
from common import (RES, TASKS, PRIMARY_CAP, real_datasets, k_cap_set, k_levels,
                    kendall_w, rank_of, write_table)  # noqa: E402

N_BOOT = 5000
SEED = 20261221
# Kept identical to analysis/stability.py so point estimates match the current
# Supplementary Information S4 values.
N_METHODS = {"classification": 29, "regression": 29, "clustering": 16}

# S4 uses the full benchmark including the two synthetic datasets.
SPEARMAN_DATASETS = {
    "classification": [
        "heart_disease", "sonar", "spambase", "student_success", "creditcard",
        "tox_171", "prostate", "gisette", "ovarian", "newsgroups20_tfidf",
        "syn_cls",
    ],
    "regression": [
        "automobile", "communities_crime", "wine_quality", "water_quality",
        "traffic", "riboflavin", "syn_reg",
    ],
    "clustering": [
        "bankruptcy", "obesity", "parkinsons", "ionosphere", "yeast", "coil20",
    ],
}


def percentile_ci(x):
    return float(np.nanpercentile(x, 2.5)), float(np.nanpercentile(x, 97.5))


def per_dataset(task):
    """Return dict dataset -> (MC_cac, MC_acc, RC_cac, RC_acc)."""
    out = {}
    std_unif = np.sqrt((N_METHODS[task] ** 2 - 1) / 12.0)
    for ds in real_datasets(task):
        keep = k_cap_set(ds, task)

        kw = pd.read_csv(os.path.join(RES, ds, f"kendall_w_{task}.csv"))
        kw = kw[kw["k"].isin(keep)]
        mc_c = float(kw["kendall_w"].mean())

        rbp = pd.read_csv(os.path.join(RES, ds, f"rbp_{task}.csv"))
        rbp = rbp[rbp["k"].isin(keep)]

        wa = []
        for k, g in rbp.groupby("k"):
            mat = g.pivot_table(index="method", columns="model",
                                values="acc_raw").values
            if mat.shape[0] >= 8 and mat.shape[1] >= 5:
                wa.append(kendall_w(rank_of(mat.T).T))
        mc_a = float(np.mean(wa)) if wa else np.nan

        sc = []
        for model in rbp["model"].unique():
            sub = rbp[rbp["model"] == model].pivot_table(
                index="method", columns="k", values="acc_raw")
            sc.append(sub.rank(axis=0).std(axis=1).mean())
        rc_a = float(1 - np.mean(sc) / std_unif) if sc else np.nan

        sdf = pd.read_csv(os.path.join(RES, ds, f"summary_{ds}_cac.csv"))
        sdf = sdf[sdf["k"].isin(keep)]
        cv = sdf.pivot_table(index="metric", columns="k", values="CACsp_mean")
        if cv.shape[0] >= 3 and cv.shape[1] >= 3:
            rc_c = float(1 - cv.rank(ascending=False, method="average").T.std().mean()
                         / std_unif)
        else:
            rc_c = np.nan
        out[ds] = (mc_c, mc_a, rc_c, rc_a)
    return out


def bootstrap_stability(rng):
    rows, direction = [], []
    for task in TASKS:
        vals = per_dataset(task)
        dss = sorted(vals)
        arr = np.array([vals[d] for d in dss], dtype=float)  # n_ds x 4
        n = len(dss)
        boot = np.empty((N_BOOT, 4), dtype=float)
        bdiff_mc = np.empty(N_BOOT, dtype=float)
        bdiff_rc = np.empty(N_BOOT, dtype=float)
        for b in range(N_BOOT):
            pick = rng.integers(0, n, n)
            sample = arr[pick]
            boot[b] = np.nanmean(sample, axis=0)
            bdiff_mc[b] = np.nanmean(sample[:, 0]) - np.nanmean(sample[:, 1])
            bdiff_rc[b] = np.nanmean(sample[:, 2]) - np.nanmean(sample[:, 3])

        obs = np.nanmean(arr, axis=0)
        names = ["MC_cac", "MC_acc", "RC_cac", "RC_acc"]
        for j, name in enumerate(names):
            lo, hi = percentile_ci(boot[:, j])
            if name.startswith("MC"):
                dlo, dhi = percentile_ci(bdiff_mc)
                diff = obs[0] - obs[1]
            elif name.startswith("RC"):
                dlo, dhi = percentile_ci(bdiff_rc)
                diff = obs[2] - obs[3]
            else:
                diff = dlo = dhi = np.nan
            rows.append({
                "task": task, "metric": name,
                "mean": obs[j], "lo": lo, "hi": hi,
                "diff_cac_minus_ta": diff,
                "diff_lo": dlo, "diff_hi": dhi,
                "n_datasets": n,
            })

        for i, ds in enumerate(dss):
            direction.append({
                "task": task, "dataset": ds,
                "MC_cac": arr[i, 0], "MC_acc": arr[i, 1],
                "cac_gt_ta": int(np.nan_to_num(arr[i, 0], nan=-1) >
                                 np.nan_to_num(arr[i, 1], nan=1)),
            })
    return pd.DataFrame(rows), pd.DataFrame(direction)


def _dc_blocks(task):
    """Preload per-FSR-level CAC and TA series by dataset, as in stability.py."""
    dss = real_datasets(task)
    blocks = {j: {"cac": {}, "acc": {}} for j in range(PRIMARY_CAP)}
    for ds in dss:
        ks = sorted(k_levels(ds, task))
        keep = k_cap_set(ds, task)
        rbp = pd.read_csv(os.path.join(RES, ds, f"rbp_{task}.csv"))
        rbp = rbp[rbp["k"].isin(keep)]
        sdf = pd.read_csv(os.path.join(RES, ds, f"summary_{ds}_cac.csv"))
        sdf = sdf[sdf["k"].isin(keep)]
        g = rbp.groupby(["k", "method"])["acc_raw"].mean().reset_index()
        for j in range(min(PRIMARY_CAP, len(ks))):
            kv = ks[j]
            blocks[j]["cac"][ds] = sdf[sdf["k"] == kv].set_index("metric")["CACsp_mean"]
            blocks[j]["acc"][ds] = g[g["k"] == kv].set_index("method")["acc_raw"]
    return dss, blocks


def _dc_value(blocks, dss, kind, omit=None):
    """Mean Kendall's W across the first PRIMARY_CAP FSR levels."""
    vals = []
    for j in range(PRIMARY_CAP):
        d = {ds: blocks[j][kind][ds] for ds in dss
             if ds != omit and ds in blocks[j][kind]}
        if len(d) < 3:
            continue
        M = pd.DataFrame(d).T.dropna(axis=1, how="any")
        if M.shape[0] >= 3 and M.shape[1] >= 3:
            vals.append(kendall_w(rank_of(M).T))
    return float(np.mean(vals))


def jackknife_dc():
    """Delete-one-dataset jackknife intervals for DC (CAC, TA and paired gap)."""
    rows = []
    for task in TASKS:
        dss, blocks = _dc_blocks(task)
        n = len(dss)
        pt_c = _dc_value(blocks, dss, "cac")
        pt_a = _dc_value(blocks, dss, "acc")
        loo_c = np.array([_dc_value(blocks, dss, "cac", omit=ds) for ds in dss])
        loo_a = np.array([_dc_value(blocks, dss, "acc", omit=ds) for ds in dss])

        def ci(pt, loo):
            se = np.sqrt((n - 1) / n * np.sum((loo - loo.mean()) ** 2))
            return float(pt - 1.96 * se), float(pt + 1.96 * se)

        lo, hi = ci(pt_c, loo_c)
        alo, ahi = ci(pt_a, loo_a)
        diff = pt_c - pt_a
        dlo, dhi = ci(diff, loo_c - loo_a)
        rows.append({
            "task": task, "metric": "DC_cac",
            "mean": pt_c, "lo": lo, "hi": hi,
            "diff_cac_minus_ta": diff, "diff_lo": dlo, "diff_hi": dhi,
            "n_datasets": n,
        })
        rows.append({
            "task": task, "metric": "DC_acc",
            "mean": pt_a, "lo": alo, "hi": ahi,
            "diff_cac_minus_ta": diff, "diff_lo": dlo, "diff_hi": dhi,
            "n_datasets": n,
        })
    return pd.DataFrame(rows)


def _task_pair_arrays(task):
    out = []
    for ds in SPEARMAN_DATASETS[task]:
        df = pd.read_csv(os.path.join(RES, ds, f"cac_{task}.csv"))
        keep = k_cap_set(ds, task)
        df = df[df["k"].isin(keep)]
        g = df.groupby("metric")[["cac_spearman", "cac_kendall"]].mean()
        out.append(g.to_numpy(dtype=float))
    return out


def _pair_stats(sp, kd, rng, n_ds_for_boot):
    """Point estimates plus cluster bootstrap over datasets within task."""
    sp = np.asarray(sp, float)
    kd = np.asarray(kd, float)
    d = sp - kd
    ad = np.abs(d)
    point = {
        "n_pairs": int(len(sp)),
        "mean_spearman": float(sp.mean()),
        "mean_kendall": float(kd.mean()),
        "mean_diff": float(d.mean()),
        "mean_abs_diff": float(ad.mean()),
        "median_diff": float(np.median(d)),
        "median_abs_diff": float(np.median(ad)),
        "max_abs_diff": float(ad.max()),
        "corr_spearman": float(spearmanr(sp, kd).statistic),
        "corr_kendall": float(kendalltau(sp, kd).statistic),
    }
    # Caller supplies resampled concatenated arrays in the same order.
    return point


def bootstrap_spearman_kendall(rng):
    per_task = {t: _task_pair_arrays(t) for t in TASKS}
    rows = []
    for group in list(TASKS) + ["all"]:
        if group == "all":
            sp = np.concatenate([a[:, 0] for t in TASKS for a in per_task[t]])
            kd = np.concatenate([a[:, 1] for t in TASKS for a in per_task[t]])
        else:
            sp = np.concatenate([a[:, 0] for a in per_task[group]])
            kd = np.concatenate([a[:, 1] for a in per_task[group]])
        point = _pair_stats(sp, kd, rng, None)

        bm, bma = [], []
        for _ in range(N_BOOT):
            if group == "all":
                sp_b, kd_b = [], []
                for t in TASKS:
                    arrs = per_task[t]
                    pick = rng.integers(0, len(arrs), len(arrs))
                    for i in pick:
                        sp_b.append(arrs[i][:, 0])
                        kd_b.append(arrs[i][:, 1])
                sp_b = np.concatenate(sp_b)
                kd_b = np.concatenate(kd_b)
            else:
                arrs = per_task[group]
                pick = rng.integers(0, len(arrs), len(arrs))
                sp_b = np.concatenate([arrs[i][:, 0] for i in pick])
                kd_b = np.concatenate([arrs[i][:, 1] for i in pick])
            bm.append(float(np.mean(sp_b - kd_b)))
            bma.append(float(np.mean(np.abs(sp_b - kd_b))))
        dlo, dhi = percentile_ci(bm)
        alo, ahi = percentile_ci(bma)
        rows.append({
            "group": group,
            "n_datasets": sum(len(SPEARMAN_DATASETS[t]) for t in TASKS)
            if group == "all" else len(SPEARMAN_DATASETS[group]),
            **point,
            "diff_lo": dlo, "diff_hi": dhi,
            "abs_diff_lo": alo, "abs_diff_hi": ahi,
        })
    return pd.DataFrame(rows)


def main():
    rng = np.random.default_rng(SEED)
    stab, direction = bootstrap_stability(rng)
    stab = pd.concat([stab, jackknife_dc()], ignore_index=True)
    metric_order = {"MC_cac": 0, "MC_acc": 1, "RC_cac": 2, "RC_acc": 3,
                    "DC_cac": 4, "DC_acc": 5}
    task_order = {t: i for i, t in enumerate(TASKS)}
    stab["_task"] = stab["task"].map(task_order)
    stab["_metric"] = stab["metric"].map(metric_order)
    stab = stab.sort_values(["_task", "_metric"]).drop(columns=["_task", "_metric"])
    write_table(stab, "stability_ci.csv")
    write_table(direction, "stability_direction.csv")

    sk = bootstrap_spearman_kendall(rng)
    write_table(sk, "stability_spearman_kendall_ci.csv")

    print("\nStability point estimates and 95% CIs (MC/RC cluster bootstrap; DC jackknife)")
    print(stab.round(3).to_string(index=False))

    print("\nSpearman vs Kendall CAC")
    cols = ["group", "n_pairs", "mean_spearman", "mean_kendall",
            "mean_diff", "diff_lo", "diff_hi", "mean_abs_diff",
            "abs_diff_lo", "abs_diff_hi", "median_abs_diff",
            "max_abs_diff", "corr_spearman", "corr_kendall"]
    print(sk[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()