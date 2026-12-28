"""Three-dataset first-tier composite figure with selectable geometric functional
(silhouette / Calinski-Harabasz / Davies-Bouldin).

Layout: top row 30-criterion scatter (x: CAC, y: Spearman between criterion and geometric
        functional); bottom row CAC-tier-aggregated percentile curves (boundaries fixed at
        CAC>=0.6 / 0.139-0.6 / <0.139).
The x axis is always the subset's geometric percentile among the 200 same-size random subsets,
so both functionals share one coordinate and differ only in their definition of separability.
"""
from __future__ import annotations

import os
import sys
import argparse

import numpy as np
import pandas as pd
from scipy.stats import kruskal, spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from geo_scatter import load_sil, load_metrics, load_rand, pct, kern, OUT
from geo_band import band_of, COL
from fseval.config import Config

HI, LO = 0.6, 0.139
SPEC = [("spambase", 6), ("ovarian", 10), ("creditcard", 3)]
GRID = np.linspace(1.0, 99.0, 99)

MET = {
    "sil": ("silhouette", "silhouette", lambda ds, k: load_sil(ds, k), 1.0, ""),
    "ch": ("Calinski\u2013Harabasz", "CH", lambda ds, k: load_rand("ch", ds, k), 1.0,
        "CH: Calinski\u2013Harabasz variance-ratio index (higher = more separable)"),
    "db": ("Davies\u2013Bouldin", "DB", lambda ds, k: load_rand("db", ds, k), -1.0,
        "DB: Davies\u2013Bouldin index, sign-reversed (higher = more separable)"),
}


def build(cfg, ds, k, metric):
    """Return CAC, direction and rho for the 30 criteria (for the selected functional)."""
    d = pd.read_csv(os.path.join("results", ds, "cac_classification.csv"))
    g = d[d.k == k].groupby("metric").agg(
        cac=("cac_spearman", "mean"), dirn=("direction", "first")).reset_index()
    ids = {cfg.methods[m]["display"]: m for m in cfg.methods}
    g["id"] = g.metric.map(ids)
    met = load_metrics(ds, k)
    s = MET[metric][3] * MET[metric][2](ds, k)
    rows = []
    for _, r in g.iterrows():
        if r.id not in met:
            continue
        v = float(r.dirn) * met[r.id]
        rho, p = spearmanr(v, s)
        rows.append({"k": k, "id": r.id, "metric": r.metric, "cac": float(r.cac),
                     "dirn": int(r.dirn), "rho": float(rho), "p": float(p)})
    df = pd.DataFrame(rows).sort_values("cac", ascending=False)
    df["band"] = df.cac.map(lambda c: band_of(c, HI, LO))
    return df, s, met


def scatter(ax, df, ds, k):
    ax.axhline(0, color="0.85", lw=0.8, zorder=0)
    ax.axvline(0, color="0.85", lw=0.8, zorder=0)
    ax.scatter(df.cac, df.rho, s=9, c="#4a6fa5", alpha=0.85, lw=0, zorder=3)
    r, _ = spearmanr(df.cac, df.rho)
    ax.text(0.02, 0.965, f"$\\rho_{{\\mathrm{{CAC}}}}$ = {r:+.2f}", transform=ax.transAxes,
            fontsize=8.0, color="0.25", va="top")
    ax.set_xlim(-0.45, 1.0)
    ax.set_ylim(-0.35, 0.95)
    ax.set_xticks([-0.4, 0.0, 0.4, 0.8])
    ax.set_yticks([-0.2, 0.0, 0.2, 0.4, 0.6, 0.8])
    ax.set_title(f"{ds}   k = {k}", loc="left", fontsize=8.5, pad=4)


def make_curves(df, s, met):
    x = pct(s)
    out = {}
    for _, r in df.iterrows():
        yv = pct(float(r.dirn) * met[r.id])
        _, mu, _, _ = kern(x, yv, grid=GRID)
        out[r.id] = mu
    return out


def curves_panel(ax, df, cur):
    for _, mu in cur.items():
        ax.plot(GRID, mu, color="0.62", lw=0.4, alpha=0.5, zorder=1)
    ax.plot([0, 100], [0, 100], ls="--", lw=0.8, color="0.45", zorder=2)
    ax.plot([0, 100], [50, 50], ls=":", lw=0.8, color="0.8", zorder=2)
    for j, b in enumerate(("high", "mid", "low")):
        g = df[df.band == b]
        M = np.vstack([cur[i] for i in g.id])
        mu = M.mean(axis=0)
        lo_q, hi_q = np.quantile(M, 0.25, axis=0), np.quantile(M, 0.75, axis=0)
        ax.fill_between(GRID, lo_q, hi_q, color=COL[b], alpha=0.14, lw=0, zorder=3)
        ax.plot(GRID, mu, color=COL[b], lw=1.5, zorder=4)
        ax.text(0.035, 0.965 - j * 0.075, f"$\\rho$ = {g.rho.mean():+.2f}",
                transform=ax.transAxes, fontsize=8.0, color=COL[b], va="top")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xticks([0, 50, 100])
    ax.set_yticks([0, 50, 100])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric", default="sil", choices=list(MET))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = Config()
    lab, short, note = MET[a.metric][0], MET[a.metric][1], MET[a.metric][4]
    out = a.out or os.path.join(OUT, f"fig_geo_three_{a.metric}")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                         "axes.labelsize": 8, "axes.linewidth": 0.8,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.15), dpi=600)

    for col, (ds, k) in enumerate(SPEC):
        df, s, met = build(cfg, ds, k, a.metric)
        cur = make_curves(df, s, met)
        df = df[df.id.isin(cur)]
        deltas = {}
        for b in ("high", "mid", "low"):
            g = df[df.band == b]
            M = np.vstack([cur[i] for i in g.id])
            deltas[b] = M[:, GRID > 80].mean(axis=1) - M[:, GRID < 20].mean(axis=1)
        h = kruskal(deltas["high"], deltas["mid"], deltas["low"])
        print(f"[{ds} k={k}] {a.metric} n={len(df)}  "
              + "  ".join(f"{b}:{df[df.band==b].rho.mean():+.3f}"
                         f"(n={int((df.band==b).sum())})" for b in ("high", "mid", "low"))
              + f"  KW p={h.pvalue:.2e}"
              + f"  rho_CAC={spearmanr(df.cac, df.rho)[0]:+.3f}")
        scatter(axes[0, col], df, ds, k)
        curves_panel(axes[1, col], df, cur)

    for c in range(3):
        axes[0, c].tick_params(labelsize=8.0, width=0.8, length=2.5, pad=2)
        axes[1, c].tick_params(labelsize=8.0, width=0.8, length=2.5, pad=2)
        for r in range(2):
            for sp in ("top", "right"):
                axes[r, c].spines[sp].set_visible(False)

    axes[0, 0].set_ylabel("Spearman $\\rho$\n(criterion vs "
                         + ("$-\\mathrm{DB}$" if a.metric == "db" else lab) + ")",
                         labelpad=1.5)
    axes[1, 0].set_ylabel("Criterion percentile rank\n(band mean)", labelpad=1.5)
    for c in range(3):
        axes[0, c].set_xlabel("CAC (mean over 5 models)", labelpad=1.5)
        axes[1, c].set_xlabel(f"Subset {short} percentile", labelpad=1.5)

    for i, tag in enumerate("abcdef"):
        axes[i // 3, i % 3].text(0.995, 1.018, tag, transform=axes[i // 3, i % 3].transAxes,
                                fontsize=8, va="bottom", ha="right", fontweight="bold")

    handles = [plt.Line2D([], [], color=COL["high"], lw=1.5),
               plt.Line2D([], [], color=COL["mid"], lw=1.5),
               plt.Line2D([], [], color=COL["low"], lw=1.5)]
    leg_y = 0.058 if note else 0.012
    fig.legend(handles, ["CAC $\\geq$ 0.6", "0.139 $\\leq$ CAC < 0.6", "CAC < 0.139"],
               loc="lower center", ncol=3, fontsize=8.0, frameon=False,
               handlelength=1.5, columnspacing=2.2, bbox_to_anchor=(0.5, leg_y))
    if note:
        fig.text(0.090, 0.010, note, fontsize=8.0, color="0.30")
    fig.subplots_adjust(left=0.090, right=0.958, bottom=0.205 if note else 0.165,
                        top=0.900, wspace=0.30, hspace=0.40)
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=600)
        print("saved", f"{out}.{ext}")


if __name__ == "__main__":
    main()
