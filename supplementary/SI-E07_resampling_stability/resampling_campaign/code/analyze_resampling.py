"""Collect the 2026-12-09 campaign into the S6 numbers (unit-level, 16 replicates).

Unit = (method, k).  Axes: 16 splits (re-labelled rows of the fixed dataset),
16 candidate pools (200 subsets drawn from the same feature matrix).  The
crossed grid is 3 splits x 4 pools, the fourth pool being the production pool
whose cells coincide with the split-axis runs.
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
KS = [6, 12, 18]
BAND = 1.96 / np.sqrt(199.0)


def load_split(ds):
    fs = glob.glob(os.path.join(ROOT, "data", "%s_split" % ds, "*", "cac_replicate_*.csv"))
    df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    return df[df["k"].isin(KS)]


def load_pool(ds):
    fs = glob.glob(os.path.join(ROOT, "data", "%s_pool" % ds, "*", "cac_pool_axis_%s.csv" % ds))
    df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    return df[df["k"].isin(KS)]


def load_cross(ds):
    fs = glob.glob(os.path.join(ROOT, "data", "cross", ds, "*", "cac_cross_%s.csv" % ds))
    df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    return df[df["k"].isin(KS)]


def wide(df, key):
    v = df.pivot_table(index=["method", "k"], columns=key, values="cac_sp_mean")
    return v


def axis_stats(df, key):
    """Unit sd and per-k level motion for one axis."""
    v = wide(df, key)
    n = v.notna().sum(axis=1)
    sd = v.std(axis=1, ddof=1)
    out = {"n_rep": int(n.min()), "unit_sd_median": float(sd.median()),
           "unit_sd_mean": float(sd.mean()), "unit_sd_p90": float(sd.quantile(0.9)),
           "unit_sd_max": float(sd.max()), "per_k": {}}
    for k in KS:
        s = sd.xs(k, level="k")
        out["per_k"][k] = {"median": float(s.median()), "min": float(s.min()), "max": float(s.max())}
    out["level_per_k"] = {k: float(v.xs(k, level="k").mean(axis=0).std(ddof=1)) for k in KS}
    out["level_range"] = [min(out["level_per_k"].values()), max(out["level_per_k"].values())]
    return out, v, sd


def cross_stats(ds, sp, po, px):
    """3 x 4 grid: joint sd, marginal sds, quadrature, ratio, two-way shares."""
    splits = sorted(px["split"].unique())
    pools = sorted(px["pool"].unique())
    ms = sorted(px["method"].unique())
    Yc = {(int(r.split), int(r.pool), int(r.k), r.method): r.cac_sp_mean
          for r in px.itertuples()}
    for r in sp.itertuples():
        if int(r.seed) in splits:
            Yc[(int(r.seed), 42, int(r.k), r.method)] = r.cac_sp_mean
    for r in po.itertuples():
        if int(r.pool) in pools:
            Yc[(42, int(r.pool), int(r.k), r.method)] = r.cac_sp_mean
    grid_pools = [42] + pools
    miss = [(s, p, k, m) for s in splits for p in grid_pools for k in KS for m in ms
            if (s, p, k, m) not in Yc]
    rows = []
    for k in KS:
        for m in ms:
            A = np.array([[Yc[(s, p, k, m)] for p in grid_pools] for s in splits], dtype=float)
            joint = A.std(ddof=1)
            Sr, Sc = A.shape
            ms_s, ms_p, g = A.mean(axis=1), A.mean(axis=0), A.mean()
            sS_in = ms_s.std(ddof=1)
            sP_in = ms_p.std(ddof=1)
            SS_S = Sc * ((ms_s - g) ** 2).sum()
            SS_P = Sr * ((ms_p - g) ** 2).sum()
            SS_R = ((A - ms_s[:, None] - ms_p[None, :] + g) ** 2).sum()
            dS, dP, dR = Sr - 1, Sc - 1, (Sr - 1) * (Sc - 1)
            vS = max(0.0, (SS_S / dS - SS_R / dR) / Sc)
            vP = max(0.0, (SS_P / dP - SS_R / dR) / Sr)
            vR = SS_R / dR
            tot = vS + vP + vR
            rows.append({"k": k, "method": m, "joint": joint,
                         "sS_in": sS_in, "sP_in": sP_in,
                         "quad_in": float(np.hypot(sS_in, sP_in)),
                         "sS": float(np.sqrt(vS)), "sP": float(np.sqrt(vP)),
                         "sSP": float(np.sqrt(vR)),
                         "shareP": float(vP / tot) if tot > 0 else np.nan,
                         "inband": float((np.abs(A) > BAND).mean())})
    R = pd.DataFrame(rows)
    out = {"splits": splits, "pools": grid_pools, "n_missing": len(miss),
           "unit_sd_median": float(R["joint"].median()),
           "quadrature_median": float(R["quad_in"].median()),
           "quadrature_mean": float(R["quad_in"].mean()),
           "ratio_median": float((R["joint"] / R["quad_in"]).median()),
           "frac_below_08": float((R["joint"] < 0.8 * R["quad_in"]).mean()),
           "frac_above_quad": float((R["joint"] > R["quad_in"]).mean()),
           "per_k_joint": {int(k): float(g["joint"].median()) for k, g in R.groupby("k")},
           "per_k_quad": {int(k): float(g["quad_in"].median()) for k, g in R.groupby("k")},
           "shareP_median": float(R["shareP"].median())}
    return out, R


def order_stability(v, axis="columns"):
    """Mean pairwise Spearman across replicate columns, per k."""
    out = {}
    A = v.values
    for k in KS:
        idx = [i for i, (m, kk) in enumerate(v.index) if kk == k]
        sub = A[idx, :]
        cols = [c for c in range(sub.shape[1]) if np.all(np.isfinite(sub[:, c]))]
        cors = []
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                cors.append(spearmanr(sub[:, cols[i]], sub[:, cols[j]]).statistic)
        out[k] = [float(np.min(cors)), float(np.max(cors)), float(np.mean(cors))]
    return out


def main():
    res = {}
    for ds in ("sonar", "spambase"):
        sp, po, px = load_split(ds), load_pool(ds), load_cross(ds)
        print("%s: split rows %d (seeds %s), pool rows %d (pools %s), cross rows %d"
              % (ds, len(sp), sorted(sp["seed"].unique()), len(po), sorted(po["pool"].unique()), len(px)))
        a_sp, v_sp, sd_sp = axis_stats(sp, "seed")
        a_po, v_po, sd_po = axis_stats(po, "pool")
        c, R = cross_stats(ds, sp, po, px)
        res[ds] = {"split": a_sp, "pool": a_po, "cross": c,
                   "split_order": order_stability(v_sp), "pool_order": order_stability(v_po),
                   "band_over_split": float(BAND / a_sp["unit_sd_median"]),
                   "band_over_pool": float(BAND / a_po["unit_sd_median"]),
                   "band_over_joint": float(BAND / c["unit_sd_median"]),
                   "unit_sd_ratio_pool_over_split": float(a_po["unit_sd_median"] / a_sp["unit_sd_median"])}

        print("\n== %s ==" % ds)
        print("split axis: unit sd median %.4f (mean %.4f, p90 %.4f, max %.4f)  n_rep=%d"
              % (a_sp["unit_sd_median"], a_sp["unit_sd_mean"], a_sp["unit_sd_p90"],
                 a_sp["unit_sd_max"], a_sp["n_rep"]))
        print("           per-k median %s ; level motion %s"
              % ({k: round(v["median"], 4) for k, v in a_sp["per_k"].items()}, a_sp["level_per_k"]))
        print("pool  axis: unit sd median %.4f (mean %.4f, p90 %.4f, max %.4f)"
              % (a_po["unit_sd_median"], a_po["unit_sd_mean"], a_po["unit_sd_p90"], a_po["unit_sd_max"]))
        print("           per-k median %s ; level motion %s"
              % ({k: round(v["median"], 4) for k, v in a_po["per_k"].items()}, a_po["level_per_k"]))
        print("cross 3x4 (pools %s): joint median %.4f, quadrature %.4f, ratio %.3f, below0.8 %.0f%%, above %.0f%%"
              % (c["pools"], c["unit_sd_median"], c["quadrature_median"], c["ratio_median"],
                 100 * c["frac_below_08"], 100 * c["frac_above_quad"]))
        print("  per-k joint %s vs quad %s ; pool share median %.2f ; missing cells %d"
              % (c["per_k_joint"], c["per_k_quad"], c["shareP_median"], c["n_missing"]))
        print("band 0.139 / split %.2f, / pool %.2f, / joint %.2f"
              % (res[ds]["band_over_split"], res[ds]["band_over_pool"], res[ds]["band_over_joint"]))
        print("order stability split %s" % {k: [round(x, 3) for x in v] for k, v in res[ds]["split_order"].items()})
        print("order stability pool  %s" % {k: [round(x, 3) for x in v] for k, v in res[ds]["pool_order"].items()})

        # criterion-specific spread at k=6
        s6 = sd_sp.xs(6, level="k")
        print("k=6 unit sd spread: min %s %.4f, max %s %.4f"
              % (s6.idxmin(), s6.min(), s6.idxmax(), s6.max()))

    # cross-dataset same-k comparison
    print("\n== sonar vs spambase, same k ==")
    for k in KS:
        r = (res["sonar"]["split"]["per_k"][k]["median"], res["spambase"]["split"]["per_k"][k]["median"],
             res["sonar"]["pool"]["per_k"][k]["median"], res["spambase"]["pool"]["per_k"][k]["median"])
        print("k=%2d split %.4f / %.4f (ratio %.2f)   pool %.4f / %.4f (ratio %.2f)"
              % (k, r[0], r[1], r[0] / r[1], r[2], r[3], r[2] / r[3]))

    with open(os.path.join(ROOT, "resampling_numbers.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=2, default=float)
    print("\nwrote", os.path.join(ROOT, "resampling_numbers.json"))


if __name__ == "__main__":
    main()
