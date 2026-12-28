# -*- coding: utf-8 -*-
"""analysis/pool_perturb.py: method-pool perturbation analysis (no plotting).

Question: conclusions of traditional "accuracy comparison" (which reduce to a ranking) depend heavily on the
comparison method pool, whereas the CAC unit (rank correlation of criterion score and task accuracy over random
subsets) is pool-independent. Sampling sub-pools without replacement, we recompute three evaluations (raw acc,
within-condition ranked acc, CAC) and quantify: (1) ranking stability vs the full pool (Kendall tau);
(2) supervised-unsupervised group mean difference and sign-flip rate vs pool composition;
(3) Friedman test p-value (datasets as blocks, methods as treatments) vs pool.
Also numerically verify CAC/acc unit values are pool-independent (max abs deviation = 0).

Scope: cap=5 (PRIMARY FSR<=50%, as in Experiment 3); N_SUB=200 sub-pool draws, m in {10,15,20,25};
stratified: each sub-pool has >=2 supervised and >=2 unsupervised methods (redraw otherwise).
Regression supervised method = RReliefF (as in the text).
Output: results/pool_perturb_summary.csv (aggregate)
        results/pool_perturb_detail.csv (per-draw detail, supplementary)
        results/pool_perturb_indiv.csv (per-method drift)
        results/pool_perturb_unit_dev.csv (verification that unit values are pool-independent).
Scope: PRIMARY FSR<=50% (first 5 levels).
One CSV per function: build_pool_perturb_*().
"""
import os
from functools import lru_cache
import numpy as np
import pandas as pd
from scipy import stats
from common import RES, TASKS, real_datasets, is_sup, write_table
from vardecomp_mech import load_units, rank_within_condition

N_SUB = 200
POOL_SIZES = [10, 15, 20, 25]
MIN_GROUP = 2
RNG = np.random.default_rng(20261022)


def method_of(unit_dict):
    """Sorted set of methods appearing in an evaluation-unit dict."""
    return sorted({k[0] for k in unit_dict})


def cond_mean(unit_dict, methods):
    """Mean unit value per method over (ds, band, model); return {method: mean}."""
    agg = {}
    for k, v in unit_dict.items():
        agg.setdefault(k[0], []).append(v)
    return {m: float(np.mean(agg[m])) for m in methods if m in agg}


def condition_rank_mean(unit_dict, methods):
    """Mean within-(ds, band, model) rank (ranked inside the sub-pool), averaged over conditions."""
    sub = {k: v for k, v in unit_dict.items() if k[0] in methods}
    ranked = rank_within_condition(sub)
    agg = {}
    for k, v in ranked.items():
        agg.setdefault(k[0], []).append(v)
    return {m: float(np.mean(agg[m])) for m in methods if m in agg}


def group_diff(vals, task):
    """Supervised mean - unsupervised mean; nan if either group is empty."""
    s = [v for m, v in vals.items() if is_sup(m, task)]
    u = [v for m, v in vals.items() if not is_sup(m, task)]
    if not s or not u:
        return float("nan")
    return float(np.mean(s) - np.mean(u))


def friedman_p(unit_dict, ds_list, methods):
    """Friedman test: blocks = datasets, treatments = methods, observation = method
    mean over (band, model) on that dataset; returns p-value."""
    agg = {ds: {m: [] for m in methods} for ds in ds_list}
    for (m, ds, _b, _mo), v in unit_dict.items():
        if ds in agg and m in agg[ds]:
            agg[ds][m].append(v)
    rows = []
    for ds in ds_list:
        row = [float(np.mean(agg[ds][m])) if agg[ds][m] else np.nan
               for m in methods]
        if np.isnan(row).any():
            return float("nan")
        rows.append(row)
    arr = np.asarray(rows, float).T          # methods x datasets
    if arr.shape[0] < 2 or arr.shape[1] < 3:
        return float("nan")
    return float(stats.friedmanchisquare(*[arr[i] for i in range(arr.shape[0])]).pvalue)


def sample_pool(methods, pool_size, task):
    """Stratified pool sampling: when both groups exist each needs >= MIN_GROUP (redraw otherwise);
    when only one group exists (e.g. clustering), require pool size == pool_size."""
    sup = [m for m in methods if is_sup(m, task)]
    uns = [m for m in methods if not is_sup(m, task)]
    has_both = bool(sup) and bool(uns)
    for _ in range(1000):
        pool = list(RNG.choice(len(methods), size=pool_size, replace=False))
        pm = [methods[i] for i in pool]
        n_s = sum(1 for m in pm if is_sup(m, task))
        ok = (n_s >= MIN_GROUP and pool_size - n_s >= MIN_GROUP) if has_both else True
        if ok:
            return pm, n_s, pool_size - n_s
    raise RuntimeError("cannot satisfy group constraint for m=%d" % pool_size)


def run_task(task, c4, a4, ds_list):
    """Run all sub-pool perturbations for one task; return (summary_rows, detail_rows, indiv_rows, dev).

    indiv_rows: per-method results; each (unit, method, pool_size) records the
    normalized rank distribution (norm rank = rank_in_pool / m) across N_SUB sub-pools,
    and mean absolute drift (MAD), sd, P5-P95 band and big-flip rate
    (fraction of sub-pools with drift >= 0.2 rank span) vs full-pool rank (full_rank / N_full).
    """
    methods = sorted(set(method_of(c4) + method_of(a4)))
    # ---- full-pool baseline ----
    acc_full = cond_mean(a4, methods)
    cac_full = cond_mean(c4, methods)
    rnk_full = condition_rank_mean(a4, methods)
    base = {"acc": acc_full, "ranked": rnk_full, "cac": cac_full}

    def full_rank(vals):
        order = sorted(vals, key=lambda m: -vals[m])
        return {m: i + 1 for i, m in enumerate(order)}, len(order)

    full_map = {u: full_rank(base[u])[0] for u in base}
    n_full = len(methods)
    full_diff = {u: group_diff(base[u], task) for u in base}
    full_p = {u: friedman_p(a4 if u != "cac" else c4, ds_list, methods)
              for u in base}
    # ---- verify unit values are pool-independent (5 random sub-pools per size, max deviation) ----
    dev_acc, dev_cac = 0.0, 0.0
    rows_s, rows_d = [], []
    indiv_agg = {}                       # (unit, method, pool_size) -> list[norm rank]
    for m in POOL_SIZES:
        if m > len(methods):
            continue                       # pool size cannot exceed total methods (clustering has 16)
        for _ in range(5):
            pm, _, _ = sample_pool(methods, m, task)
            sub_acc = cond_mean(a4, pm)
            sub_cac = cond_mean(c4, pm)
            dev_acc = max(dev_acc, max(abs(sub_acc[x] - acc_full[x]) for x in pm))
            dev_cac = max(dev_cac, max(abs(sub_cac[x] - cac_full[x]) for x in pm))
        for it in range(N_SUB):
            pm, n_s, n_u = sample_pool(methods, m, task)
            sub_acc = cond_mean(a4, pm)
            sub_cac = cond_mean(c4, pm)
            sub_rnk = condition_rank_mean(a4, pm)
            for unit, sub in [("acc", sub_acc), ("ranked", sub_rnk),
                              ("cac", sub_cac)]:
                # Kendall tau between sub-pool ranking and full-pool subsequence
                x = np.array([sub[u] for u in pm], float)
                y = np.array([base[unit][u] for u in pm], float)
                tau = float(stats.kendalltau(x, y).statistic)
                diff = group_diff(sub, task)
                p = friedman_p(a4 if unit != "cac" else c4, ds_list, pm)
                rows_d.append({"task": task, "pool_size": m, "iter": it,
                               "unit": unit, "n_sup": n_s, "n_unsup": n_u,
                               "rank_tau": tau, "sup_minus_unsup": diff,
                               "friedman_p": p})
                # per-method: normalized rank within sub-pool (rank/m)
                order = sorted(pm, key=lambda u: -sub[u])
                for rk, u in enumerate(order, start=1):
                    indiv_agg.setdefault((unit, u, m), []).append(rk / m)
        # aggregate
        dd = pd.DataFrame([r for r in rows_d if r["pool_size"] == m])
        for unit in ["acc", "ranked", "cac"]:
            g = dd[dd["unit"] == unit]
            diff_vals = g["sup_minus_unsup"].dropna()
            if np.isfinite(full_diff[unit]) and abs(full_diff[unit]) > 0:
                sgn = np.sign(g["sup_minus_unsup"])
                flip = float((sgn * np.sign(full_diff[unit]) < 0).mean())
            else:
                flip = float("nan")
            rows_s.append({
                "task": task, "pool_size": m, "unit": unit,
                "rank_tau_mean": float(g["rank_tau"].mean()),
                "rank_tau_q05": float(np.percentile(g["rank_tau"], 5)),
                "rank_tau_q95": float(np.percentile(g["rank_tau"], 95)),
                "diff_mean": float(diff_vals.mean()) if len(diff_vals) else np.nan,
                "diff_q05": float(np.percentile(diff_vals, 5)) if len(diff_vals) else np.nan,
                "diff_q95": float(np.percentile(diff_vals, 95)) if len(diff_vals) else np.nan,
                "diff_flip_rate": flip,
                "friedman_p_median": float(np.nanmedian(g["friedman_p"])),
                "friedman_p_q05": float(np.nanpercentile(g["friedman_p"], 5)),
                "friedman_p_q95": float(np.nanpercentile(g["friedman_p"], 95)),
                "friedman_signif_rate": float((g["friedman_p"] < 0.05).mean()),
                "full_pool_diff": full_diff[unit],
                "full_pool_friedman_p": full_p[unit],
            })
    # ---- aggregate per-method results (method x pool size x unit) ----
    rows_i = []
    for (unit, u, m), vlist in sorted(indiv_agg.items()):
        v = np.asarray(vlist, float)
        p_full = full_map[unit][u] / n_full
        rows_i.append({
            "task": task, "unit": unit, "method": u, "pool_size": m,
            "full_rank": full_map[unit][u], "n_full": n_full,
            "full_norm_rank": round(float(p_full), 6),
            "mad": float(np.mean(np.abs(v - p_full))),
            "sd": float(np.std(v)),
            "norm_rank_p05": float(np.percentile(v, 5)),
            "norm_rank_p50": float(np.percentile(v, 50)),
            "norm_rank_p95": float(np.percentile(v, 95)),
            "big_flip_rate": float(np.mean(np.abs(v - p_full) >= 0.2)),
        })
    return rows_s, rows_d, rows_i, {"dev_acc": dev_acc, "dev_cac": dev_cac}


@lru_cache(maxsize=1)
def _run_all():
    """Run sub-pool sampling once; four tables share the same results (fixes RNG state)."""
    units = load_units()                 # {task: (c4, a4, r4)}
    summary, detail, indiv, dev = [], [], [], {}
    for task in TASKS:
        c4, a4, _ = units[task]
        ds_list = real_datasets(task)
        s, d, i, dv = run_task(task, c4, a4, ds_list)
        summary.extend(s)
        detail.extend(d)
        indiv.extend(i)
        dev[task] = dv
    df_s = pd.DataFrame(summary)
    df_d = pd.DataFrame(detail)
    df_i = pd.DataFrame(indiv)
    df_dev = pd.DataFrame(
        [{"task": t, "unit": "acc", "max_abs_deviation": dev[t]["dev_acc"],
          "note": "0 means unit values are independent of the pool"}
         for t in TASKS] +
        [{"task": t, "unit": "cac", "max_abs_deviation": dev[t]["dev_cac"],
          "note": "0 means unit values are independent of the pool"}
         for t in TASKS])
    return df_s, df_d, df_i, df_dev, dev


def build_pool_perturb_summary():
    """Write results/pool_perturb_summary.csv."""
    df, _, _, _, _ = _run_all()
    write_table(df, "pool_perturb_summary.csv")
    return df


def build_pool_perturb_detail():
    """Write results/pool_perturb_detail.csv (per-draw detail)."""
    _, df, _, _, _ = _run_all()
    write_table(df, "pool_perturb_detail.csv")
    return df


def build_pool_perturb_indiv():
    """Write results/pool_perturb_indiv.csv (per-method drift)."""
    _, _, df, _, _ = _run_all()
    write_table(df, "pool_perturb_indiv.csv")
    return df


def build_pool_perturb_unit_dev():
    """Write results/pool_perturb_unit_dev.csv (verify unit values are pool-independent)."""
    _, _, _, df, _ = _run_all()
    write_table(df, "pool_perturb_unit_dev.csv")
    return df


def main():
    df_s, _, df_i, _, dev = _run_all()
    print("Verify unit values are pool-independent (max abs deviation over 5 random sub-pools; should be 0):")
    for t in TASKS:
        print("  %-14s acc_dev=%.3e  cac_dev=%.3e"
              % (t, dev[t]["dev_acc"], dev[t]["dev_cac"]))
    print("\nAggregate summary (PRIMARY):")
    cols = ["task", "pool_size", "unit", "rank_tau_mean", "diff_mean",
            "diff_flip_rate", "friedman_p_median", "friedman_signif_rate"]
    print(df_s[cols].to_string(index=False))
    print("\nPer-method drift MAD (averaged by task/unit):")
    print(df_i.groupby(["task", "unit"])["mad"].mean().reset_index().to_string(index=False))
    return 0


if __name__ == "__main__":
    for fn in (build_pool_perturb_summary, build_pool_perturb_detail,
               build_pool_perturb_indiv, build_pool_perturb_unit_dev):
        print("{}: {} rows".format(fn.__name__, len(fn())))
    raise SystemExit(main())
