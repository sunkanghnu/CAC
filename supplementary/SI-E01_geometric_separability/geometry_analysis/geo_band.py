"""Aggregate by CAC tier: 30 criteria -> three representative bands.

Grouping is determined only by CAC (not by any geometric quantity):
  high : CAC >= 0.65
  mid  : 0.25 <= CAC < 0.65
  low  : CAC < 0.25
Each tier curve is the pointwise mean of its member criteria's percentile-rank curves.
The percentile transform makes each criterion's marginal distribution uniform, so
averaging across criteria is well defined in that space.
Shading is the 25-75% envelope of member curves (descriptive spread, not a confidence
interval: members are highly collinear).
"""
from __future__ import annotations

import os
import argparse
import numpy as np
import pandas as pd
from scipy.stats import kruskal
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geo_scatter import (load_sil, load_metrics, pct, table, kern, draw_scatter, OUT)


CUTS = {"user": (0.65, 0.25), "tertile": (0.742, 0.131)}
COL = {"high": "#c0392b", "mid": "#d98324", "low": "#7a5195"}
NAME = {"high": "high", "mid": "mid", "low": "low"}


def band_of(c, hi, lo):
    return "high" if c >= hi else ("mid" if c >= lo else "low")


def curves(df, sil, met, grid):
    x = pct(sil)
    out = {}
    for _, r in df.iterrows():
        if r.id not in met:
            continue
        yv = pct(float(r.dirn) * met[r.id])
        _, mu, _, _ = kern(x, yv, grid=grid)
        out[r.id] = mu
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="spambase")
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--scheme", default="user", choices=list(CUTS) + ["custom"])
    ap.add_argument("--hi", type=float, default=None)
    ap.add_argument("--lo", type=float, default=None)
    a = ap.parse_args()
    if a.scheme == "custom" or a.hi is not None:
        hi, lo = a.hi, a.lo
    else:
        hi, lo = CUTS[a.scheme]

    cfg = __import__("fseval.config", fromlist=["Config"]).Config()
    df, rep = table(cfg, a.dataset, a.k)
    df["band"] = df.cac.map(lambda c: band_of(c, hi, lo))

    sil = load_sil(a.dataset, a.k)
    met = load_metrics(a.dataset, a.k)
    grid = np.linspace(1.0, 99.0, 99)
    cur = curves(df, sil, met, grid)
    df = df[df.id.isin(cur)]

    print(f"scheme={a.scheme}  cuts: high>={hi}, mid>={lo}")
    delta = {}
    for b in ("high", "mid", "low"):
        g = df[df.band == b]
        M = np.vstack([cur[i] for i in g.id])
        d = float(M[:, grid > 80].mean() - M[:, grid < 20].mean())
        delta[b] = M[:, grid > 80].mean(axis=1) - M[:, grid < 20].mean(axis=1)
        print(f"[{b}] n={len(g):2d}  mean_rho={g.rho.mean():+.3f}  "
              f"mean_delta={d:+5.1f}  members: {', '.join(g.metric)}")
    h = kruskal(delta["high"], delta["mid"], delta["low"])
    print(f"Kruskal-Wallis on delta: H={h.statistic:.2f}  p={h.pvalue:.2e}")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                         "axes.labelsize": 8, "axes.linewidth": 0.8,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.95), dpi=600)
    draw_scatter(axes[0], df, None)
    ax = axes[1]

    for i, mu in cur.items():
        ax.plot(grid, mu, color="0.62", lw=0.45, alpha=0.55, zorder=1)

    ax.plot([0, 100], [0, 100], ls="--", lw=0.9, color="0.45", zorder=2)
    ax.plot([0, 100], [50, 50], ls=":", lw=0.9, color="0.8", zorder=2)

    for b in ("high", "mid", "low"):
        g = df[df.band == b]
        M = np.vstack([cur[i] for i in g.id])
        mu = M.mean(axis=0)
        lo_q, hi_q = np.quantile(M, 0.25, axis=0), np.quantile(M, 0.75, axis=0)
        rng = {"high": f"$\\geq$ {hi}", "mid": f"{lo}–{hi}", "low": f"< {lo}"}[b]
        lab = f"{rng}   n={len(g)}   $\\rho$={g.rho.mean():+.2f}"
        ax.fill_between(grid, lo_q, hi_q, color=COL[b], alpha=0.16, lw=0, zorder=3)
        ax.plot(grid, mu, color=COL[b], lw=1.6, zorder=4, label=lab)

    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.tick_params(labelsize=8.0, width=0.8, length=2.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="upper left", fontsize=8.0, frameon=False, handlelength=1.5,
              labelspacing=0.32, borderaxespad=0.5, title="CAC band",
              title_fontsize=8.0)

    axes[0].set_xlabel("CAC (mean over 5 models)", labelpad=1.5)
    axes[0].set_ylabel("Spearman $\\rho$ (criterion vs silhouette)", labelpad=1.5)
    ax.set_xlabel("Subset silhouette percentile", labelpad=1.5)
    ax.set_ylabel("Mean criterion percentile rank", labelpad=1.5)
    axes[0].text(0.02, 0.96, a.dataset, transform=axes[0].transAxes, fontsize=8.5,
                 va="top", ha="left", fontweight="bold")
    axes[0].text(0.02, 0.885, f"k = {a.k}", transform=axes[0].transAxes, fontsize=8.0,
                 va="top", ha="left", color="0.35")
    for axx, tag in zip(axes, ("a", "b")):
        axx.text(1.0, 1.02, tag, transform=axx.transAxes, fontsize=8,
                 va="bottom", ha="right", fontweight="bold")
    fig.subplots_adjust(left=0.105, right=0.975, bottom=0.145, top=0.92, wspace=0.36)

    out = os.path.join(OUT, f"fig_geo_band_{a.dataset}_k{a.k}")
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=600)
        print("saved", f"{out}.{ext}")


if __name__ == "__main__":
    main()
