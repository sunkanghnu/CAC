# -*- coding: utf-8 -*-
"""merge the q = 200 and q < 200 strata, build the SI table and figure.

Output
------
out/null_band_full_cells.csv     one row per cell, both strata, unified columns
out/null_band_full_summary.csv   per task family
out/null_band_by_q.csv           per subset-pool size
tables/si-table26.csv     the SI table, one row per pool size
figures/si-fig13.png/svg  the SI figure, two panels
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple
from matplotlib.patches import Patch, Rectangle
from scipy.stats import spearmanr

import null_band_lib as C
import style as st

TNAMES = {"classification": "Classification", "regression": "Regression",
          "clustering": "Clustering"}
ORDER = ["classification", "regression", "clustering"]

BINS = [0.0, 0.05, 0.20, 0.40, 0.60, 0.80, 0.90, 1.001]
BIN_LABS = ["0\u20135", "5\u201320", "20\u201340", "40\u201360",
            "60\u201380", "80\u201390", "90\u2013100"]

UNS = {"variance", "sim_entropy", "rep_entropy", "laplacian_score",
       "spectrum", "mutual_correlation", "mici", "mdcm",
       "linear_dependency", "mpmr", "mcfs", "rspca", "ndfs", "inf_fs",
       "fsmwk", "concrete_ae"}

# Criterion direction d_f (taken from the per-method tables): +1 if a larger
# criterion value is better, -1 if smaller is better.  CAC = d_f * rho.
DIR = {"concrete_ae": -1, "erfs": -1, "laplacian_score": -1, "mcfs": -1,
       "mpmr": -1, "rep_entropy": -1, "rspca": -1, "spectrum": -1}

# Feature count p of the four datasets that carry a reduced pool, verified by
# C(p, k) = q_eff (water/wine 11, heart 13, obesity 16).
P_FEATURES = {"water_quality": 11, "wine_quality": 11,
              "heart_disease": 13, "obesity": 16}


def signed_cac(df):
    """CAC as reported in the paper: Spearman rho multiplied by d_f."""
    return df["rho_obs"] * df["method"].map(lambda m: DIR.get(m, 1))


def bh(p, alpha=0.05):
    """Benjamini-Hochberg rejections, implemented locally."""
    p = np.asarray(p, dtype=float)
    n = p.size
    s = np.sort(p)
    thr = alpha * np.arange(1, n + 1) / n
    passed = s <= thr
    if not passed.any():
        return np.zeros(n, dtype=bool)
    kmax = np.max(np.where(passed)[0])
    cut = s[kmax]
    return p <= cut


def load():
    cfg = C.config()
    base = float(cfg["analytic_band"])

    q200 = pd.read_csv(os.path.join(C.OUT, "perm_null_cells.csv"),
                       encoding="utf-8-sig")
    q200 = q200[q200["objective"] == "ACC"].copy()
    q200 = q200.rename(columns={"level": "level_fixed"})
    q200["c_analytic"] = base
    q200["level_own"] = q200["level_fixed"]

    low = pd.read_csv(os.path.join(C.OUT, "perm_null_lowq.csv"),
                      encoding="utf-8-sig")

    cols = ["dataset", "task", "objective", "k", "model", "method", "q",
            "tie_frac_obj", "rho_obs", "c_emp", "c_analytic",
            "level_fixed", "level_own", "p_perm", "published_cac"]
    df = pd.concat([q200[cols], low[cols]], ignore_index=True)
    df["r_ratio"] = df["c_emp"] / df["c_analytic"]
    df["decl_fixed"] = df["rho_obs"].abs() > base
    df["decl_own"] = df["rho_obs"].abs() > df["c_analytic"]
    df["bh_fixed"] = False
    for task, g in df.groupby("task"):
        df.loc[g.index, "bh_fixed"] = bh(g["p_perm"].values)
    return df, base


def summarise(df):
    def agg(g, label):
        p = g["r_ratio"].values
        return dict(
            Task=label, Cells=len(g),
            Q_min=int(g["q"].min()), Q_max=int(g["q"].max()),
            TieMedian=round(float(g["tie_frac_obj"].median()), 4),
            RMedian=round(float(np.median(p)), 4),
            RP05=round(float(np.quantile(p, 0.05)), 4),
            RP95=round(float(np.quantile(p, 0.95)), 4),
            Declarations=int(g["decl_fixed"].sum()),
            DeclarationsOwn=int(g["decl_own"].sum()),
            InsideFixedPct=round(100 * float((~g["decl_fixed"]).mean()), 1),
            RetainedBH=int(g["bh_fixed"].sum()),
        )

    rows = [agg(df[df["task"] == t], TNAMES[t]) for t in ORDER]
    rows.append(agg(df, "All tasks"))
    return pd.DataFrame(rows)


def by_pool(df):
    g = (df.groupby("q")
           .agg(Cells=("q", "size"),
                Analytic=("c_analytic", "median"),
                Emp=("c_emp", "median"),
                EmpP5=("c_emp", lambda s: np.quantile(s, 0.05)),
                EmpP95=("c_emp", lambda s: np.quantile(s, 0.95)),
                Ratio=("r_ratio", "median"),
                Decl139=("decl_fixed", "sum"),
                DeclOwn=("decl_own", "sum"))
           .reset_index())
    g["Rate139"] = g["Decl139"] / g["Cells"]
    allrow = pd.DataFrame([{
        "q": "All", "Cells": len(df), "Analytic": float("nan"),
        "Emp": float(df["c_emp"].median()),
        "EmpP5": float(np.quantile(df["c_emp"], 0.05)),
        "EmpP95": float(np.quantile(df["c_emp"], 0.95)),
        "Ratio": float(df["r_ratio"].median()),
        "Decl139": int(df["decl_fixed"].sum()),
        "DeclOwn": int(df["decl_own"].sum()),
        "Rate139": float(df["decl_fixed"].mean()),
    }])
    return pd.concat([g, allrow], ignore_index=True)


def si_table(g, df, path):
    rev = g["Decl139"] - g["DeclOwn"]
    out = pd.DataFrame({
        "q": g["q"].astype(str),
        "Cells": g["Cells"],
        "Analytic band": g["Analytic"].round(4),
        "Cells declared at 0.139": g["Decl139"],
        "Cells declared at analytic band": g["DeclOwn"],
        "Declarations revoked": rev,
    })

    # ---- revoked declarations split by the feature-subset ratio k/p ------
    # Only the reduced pools hold cells whose FSR is defined; the q = 200
    # stratum has no revocations, so both splits are zero there.
    low = df[df["q"] < 200].copy()
    low["fsr"] = low["k"] / low["dataset"].map(P_FEATURES)
    low = low[low["fsr"].notna()]
    low["revoked"] = low["decl_fixed"] & ~low["decl_own"]
    lo = low[low["fsr"] <= 0.5].groupby("q")["revoked"].sum()
    hi = low[low["fsr"] > 0.5].groupby("q")["revoked"].sum()
    out["Revoked, FSR \u226450%"] = out["q"].map(
        lambda s: int(lo.get(int(s), 0)) if s.isdigit() else 0)
    out["Revoked, FSR > 50%"] = out["q"].map(
        lambda s: int(hi.get(int(s), 0)) if s.isdigit() else 0)
    out.loc[out["q"] == "All",
            "Revoked, FSR \u226450%"] = int(low[low["fsr"] <= 0.5]["revoked"].sum())
    out.loc[out["q"] == "All",
            "Revoked, FSR > 50%"] = int(low[low["fsr"] > 0.5]["revoked"].sum())
    out.to_csv(path, index=False, encoding="utf-8")
    return out


def figure(df, g):
    st.init()
    fig = st.new_fig(84, width="full")
    gs = fig.add_gridspec(1, 2, left=0.078, right=0.985, bottom=0.175,
                          top=0.845, wspace=0.26)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    # ---- a: |CAC| of supervised and unsupervised methods by pool size -----
    e = df[df["q"] < 200].copy()
    e["sup"] = ~e["method"].isin(UNS)
    e["cac"] = signed_cac(e)
    qs = sorted(int(v) for v in e["q"].unique())
    rng = np.random.default_rng(7)

    ax_a.axhline(0.139, color=st.C_GREY, lw=0.7, ls=(0, (1, 2)), zorder=1)
    ax_a.axhline(-0.139, color=st.C_GREY, lw=0.7, ls=(0, (1, 2)), zorder=1)
    for i, qv in enumerate(qs):
        band = 1.96 / np.sqrt(qv - 1.0)
        ax_a.add_patch(Rectangle((i - 0.44, -band), 0.88, 2 * band,
                                 facecolor=st.C_GREY, alpha=0.28,
                                 edgecolor="none", lw=0, zorder=0.6))
        for off, flag, col in ((-0.22, True, st.C_SUPER),
                               (0.22, False, st.C_UNSUP)):
            s = e[(e["q"] == qv) & (e["sup"] == flag)]
            if s.empty:
                continue
            jx = i + off + rng.uniform(-0.10, 0.10, len(s))
            ax_a.scatter(jx, s["cac"], s=1.6, c=col, alpha=0.45,
                         linewidths=0, zorder=2)
    ax_a.set_xlim(-0.62, len(qs) - 0.38)
    ax_a.set_ylim(-0.90, 1.03)
    ax_a.set_yticks([-0.8, -0.4, 0.0, 0.4, 0.8])
    ax_a.set_xticks(range(len(qs)))
    ax_a.set_xticklabels([str(v) for v in qs], fontsize=st.FS["micro"])
    ax_a.set_xlabel("Subset pool size q")
    ax_a.set_ylabel("CAC")
    st.clean(ax_a, grid="y")

    handles = [
        Line2D([], [], color=st.C_SUPER, marker="o", ms=3.0, lw=0, alpha=0.6),
        Line2D([], [], color=st.C_UNSUP, marker="o", ms=3.0, lw=0, alpha=0.6),
        Patch(facecolor=st.C_GREY, alpha=0.28, edgecolor="none"),
        Line2D([], [], color=st.C_GREY, lw=0.7, ls=(0, (1, 2))),
    ]
    ax_a.legend(handles=handles,
                labels=["supervised criterion", "unsupervised criterion",
                        r"null band of that pool, $|\mathrm{CAC}|\leq1.96/\sqrt{q-1}$",
                        r"$\pm$0.139, fixed null band"],
                loc="lower left", bbox_to_anchor=(0.0, 1.005, 1.0, 0.02),
                ncol=2, frameon=False, handlelength=1.3, labelspacing=0.35,
                handletextpad=0.5, columnspacing=1.6,
                fontsize=st.FS["micro"], borderaxespad=0.0)

    # ---- b: does the tie fraction move that critical value? --------------
    lab = pd.cut(df["tie_frac_obj"], BINS, right=False, labels=BIN_LABS)
    grp = df.groupby(lab, observed=True)["r_ratio"]
    xs2 = np.arange(len(grp.groups))
    med = grp.median().values
    q1 = grp.quantile(0.25).values
    q3 = grp.quantile(0.75).values

    ax_b.axhline(1.0, color=st.C_REF, lw=0.9, ls=(0, (3, 2)), zorder=1)
    ax_b.errorbar(xs2, med, yerr=[med - q1, q3 - med], fmt="o", ms=3.2,
                  mfc=st.C_ACC, mec="none", ecolor=st.C_MUTE,
                  elinewidth=0.8, capsize=0, lw=0, zorder=3)
    ax_b.set_xticks(xs2)
    ax_b.set_xticklabels(BIN_LABS)
    ax_b.set_xlim(-0.6, len(xs2) - 0.4)
    ax_b.set_ylim(0.60, 1.20)
    ax_b.set_yticks([0.6, 0.8, 1.0, 1.2])
    ax_b.set_xlabel("Tie fraction of the TA vector, %")
    ax_b.set_ylabel("Empirical / analytic critical value")
    rs = spearmanr(df["tie_frac_obj"], df["r_ratio"])[0]
    ax_b.text(0.04, 0.055, "$\\rho_s$ = %.3f" % rs, transform=ax_b.transAxes,
              ha="left", va="bottom", fontsize=st.FS["micro"],
              color=st.C_INK)
    st.clean(ax_b, grid="y")

    handles_b = [
        (Line2D([], [], color=st.C_ACC, marker="o", ms=3.2, lw=0,
                label="median per bin"),
         Line2D([], [], color=st.C_MUTE, marker="|", ms=6.0, lw=0,
                markeredgewidth=0.8)),
        Line2D([], [], color=st.C_REF, lw=0.9, ls=(0, (3, 2)),
               label="1.0, exact agreement"),
    ]
    ax_b.legend(handles=handles_b,
                labels=["median per bin, with IQR across cells",
                        "1.0, exact agreement"],
                loc="lower right", frameon=False,
                borderaxespad=0.3, labelspacing=0.5, handlelength=1.4,
                handletextpad=0.6, fontsize=st.FS["micro"],
                handler_map={tuple: HandlerTuple(ndivide=1)})

    for ax, ch in ((ax_a, "a"), (ax_b, "b")):
        ax.text(1.005, 1.015, ch, transform=ax.transAxes, ha="right",
                va="bottom", fontsize=st.FS["panel"], weight="bold",
                color=st.C_INK, zorder=20, clip_on=False)
    return st.save(fig, "si-fig18")


def run():
    df, base = load()
    df.to_csv(os.path.join(C.OUT, "null_band_full_cells.csv"), index=False,
              encoding="utf-8-sig")
    print("merged cells: %d  (q=200: %d, q<200: %d)"
          % (len(df), int((df["q"] == 200).sum()),
             int((df["q"] < 200).sum())))

    summary = summarise(df)
    summary.to_csv(os.path.join(C.OUT, "null_band_full_summary.csv"), index=False,
                   encoding="utf-8")
    print(summary.to_string(index=False))

    g = by_pool(df)
    g.to_csv(os.path.join(C.OUT, "null_band_by_q.csv"), index=False,
             encoding="utf-8")
    tab = si_table(g, df, os.path.join(st.TABLEDIR, "Supplementary-Table 4.csv"))
    print("\n" + tab.to_string(index=False))

    return figure(df, g)


if __name__ == "__main__":
    run()
