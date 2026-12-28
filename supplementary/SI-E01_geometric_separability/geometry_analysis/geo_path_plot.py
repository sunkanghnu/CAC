"""Trajectory version: z(k) = (silhouette(selected subset) - random mean at k) / random SD at k.

Why z rather than percentile or excess:
  percentiles fail at high FSR (the reference distribution collapses to 0.006-0.010 and
  the 95th percentile is not meaningful);
  excess is an absolute quantity and is not comparable across k or datasets;
  z uses the fluctuation attainable by random subsets at that size as its scale, is
  dimensionless, and can therefore be plotted across k.
"""
from __future__ import annotations

import os
import sys
import argparse

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ORDER = ["disr", "mrmr", "anova_f", "fcbf", "relieff", "ndfs"]
COLORS = {"disr": "#12467f", "mrmr": "#c0392b", "anova_f": "#1e7a4f",
          "fcbf": "#2a9d8f", "relieff": "#d98324", "ndfs": "#7a5195"}
LABEL = {"disr": "DISR", "mrmr": "mRMR", "anova_f": "ANOVA F",
         "fcbf": "FCBF", "relieff": "ReliefF", "ndfs": "NDFS"}


def draw(ax, df, title, tag):
    ax.axvspan(0.80, 1.0, color="0.93", zorder=0, lw=0)
    ax.axhline(0.0, ls="--", lw=0.9, color="0.45", zorder=1)
    ax.axhline(1.0, ls=":", lw=0.9, color="0.75", zorder=1)
    for m in ORDER:
        g = df[df.method == m].sort_values("fsr")
        if g.empty:
            continue
        ax.plot(g.fsr, g.z, color=COLORS[m], lw=1.5, marker="o", ms=2.6,
                mfc="white", mew=0.9, zorder=3, clip_on=False)
    ax.set_xlim(0.05, 0.95)
    ax.set_ylim(-4.2, 5.2)
    ax.set_xticks([0.1, 0.3, 0.5, 0.7, 0.9])
    ax.set_yticks([-4, -2, 0, 2, 4])
    ax.tick_params(labelsize=8, width=0.8, length=2.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.text(0.02, 0.975, title, transform=ax.transAxes, fontsize=8.5,
            va="top", ha="left", fontweight="bold")
    ax.text(0.875, 0.95, "convergence", transform=ax.transAxes, fontsize=8,
            va="top", ha="center", color="0.45")
    ax.text(1.0, 1.015, tag, transform=ax.transAxes, fontsize=8,
            va="bottom", ha="right", fontweight="bold")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(
        "results", "geometry_analysis", "fig_geo_path_z"))
    a = ap.parse_args()
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8,
        "axes.labelsize": 8, "axes.linewidth": 0.8,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.15), dpi=600, sharey=True)
    for ax, (ds, tag) in zip(axes, [("spambase", "a"), ("student_success", "b")]):
        df = pd.read_csv(os.path.join("results", "geometry_analysis", f"pk_{ds}.csv"))
        draw(ax, df, ds, tag)
        print(f"[{ds}]")
        print(df.pivot(index="fsr", columns="method", values="z").round(2)[ORDER].to_string())
    axes[0].set_ylabel("Selected subset geometry,\nz-score vs same-size random", labelpad=1.5,
                       linespacing=1.35)
    for ax in axes:
        ax.set_xlabel("FSR", labelpad=1.5)
    handles = [Line2D([], [], color=COLORS[m], lw=1.5, marker="o", ms=2.6,
                      mfc="white", mew=0.9, label=LABEL[m]) for m in ORDER]
    handles += [Line2D([], [], color="0.45", ls="--", lw=0.9, label="Random median (z = 0)"),
                Line2D([], [], color="0.75", ls=":", lw=0.9, label="One random s.d. (z = 1)")]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=8,
               frameon=False, handlelength=1.4, columnspacing=1.4,
               handletextpad=0.5, bbox_to_anchor=(0.5, 0.005))
    fig.subplots_adjust(left=0.105, right=0.985, bottom=0.285, top=0.925, wspace=0.10)
    for ext in ("png", "pdf"):
        p = f"{a.out}.{ext}"
        fig.savefig(p, dpi=600)
        print("saved", p)


if __name__ == "__main__":
    main()
