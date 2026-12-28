"""Main figure for SI S9: 2 rows (geometric functionals) x 3 columns (datasets), six panels.

Each panel shows the CAC-tier-aggregated criterion percentile curves and within-tier mean rho
at the first k tier of that dataset. Top row silhouette, bottom row Calinski-Harabasz;
tier boundaries are fixed at CAC>=0.6 / 0.139-0.6 / <0.139.

Colours, fonts, font sizes and widths come from analysis/plot_style.py (consistent with the
main text and other SI figures).
"""
from __future__ import annotations

import os
import sys
import argparse

import numpy as np
from scipy.stats import kruskal, spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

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
PROJECT_ROOT = _find_experiment_root(HERE)
ROOT = PROJECT_ROOT
os.chdir(ROOT)                     # geometry modules read results/ and cache/ from the root
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "analysis"))
sys.path.insert(0, ROOT)

from geo_three import SPEC, GRID, MET, build, make_curves      # noqa: E402
from geo_scatter import OUT                                    # noqa: E402
from fseval.config import Config                               # noqa: E402
import plot_style as PS                                        # noqa: E402


def _default_out():
    for cand in (os.path.join(ROOT, "paper", "final_assets", "figures"),
                 os.path.join(ROOT, "analysis", "figures", "out", "figures")):
        if os.path.isdir(cand):
            return os.path.join(cand, "si-fig1")
    return os.path.join(OUT, "si-fig1")

ROWS = ["sil", "ch"]

# teal-bronze-grey family shared with the main figures (dark = strong, grey = no coupling)
C_HIGH, C_MID, C_LOW = "#005F56", "#B47824", "#8C8C8C"
BAND_COL = {"high": C_HIGH, "mid": C_MID, "low": C_LOW}
BAND_LAB = {"high": "CAC $\\geq$ 0.6",
            "mid": "0.139 $\\leq$ CAC < 0.6",
            "low": "CAC < 0.139"}
DS_TITLE = {"spambase": "Spambase", "ovarian": "Ovarian",
            "creditcard": "Creditcard"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=_default_out())
    a = ap.parse_args()
    cfg = Config()

    PS.init_rc()
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(2, 3, figsize=(PS.COL2, 105 * PS.MM), dpi=300)

    for r, m in enumerate(ROWS):
        for c, (ds, k) in enumerate(SPEC):
            ax = axes[r, c]
            df, s, met = build(cfg, ds, k, m)
            cur = make_curves(df, s, met)
            df = df[df.id.isin(cur)]
            deltas, rhos = {}, {}
            for b in ("high", "mid", "low"):
                g = df[df.band == b]
                M = np.vstack([cur[i] for i in g.id])
                mu = M.mean(axis=0)
                q1, q3 = np.quantile(M, 0.25, axis=0), np.quantile(M, 0.75, axis=0)
                deltas[b] = M[:, GRID > 80].mean(axis=1) - M[:, GRID < 20].mean(axis=1)
                rhos[b] = g.rho.mean()
                ax.fill_between(GRID, q1, q3, color=BAND_COL[b], alpha=0.12, lw=0,
                                zorder=3)
                ax.plot(GRID, mu, color=BAND_COL[b], lw=1.6, zorder=4)
            h = kruskal(deltas["high"], deltas["mid"], deltas["low"])
            rcac = spearmanr(df.cac, df.rho)[0]
            print(f"[{ds} k={k} {m}] high {rhos['high']:+.3f} mid {rhos['mid']:+.3f} "
                  f"low {rhos['low']:+.3f} rho_CAC {rcac:+.3f} p {h.pvalue:.2e}")

            for _, mu in cur.items():                    # individual criteria, backdrop
                ax.plot(GRID, mu, color="#B8B8B8", lw=0.35, alpha=0.45, zorder=1)
            ax.plot([0, 100], [0, 100], ls="--", lw=0.8, color="#8C8C8C", zorder=2)
            ax.plot([0, 100], [50, 50], ls=":", lw=0.8, color="#CCCCCC", zorder=2)

            for j, b in enumerate(("high", "mid", "low")):
                ax.text(0.04, 0.955 - j * 0.072, f"$\\rho$ = {rhos[b]:+.2f}",
                        transform=ax.transAxes, fontsize=PS.ANNOT_FS,
                        color=BAND_COL[b], va="top", ha="left", zorder=6)
            ax.text(0.955, 0.045, f"$\\rho_{{\\mathrm{{CAC}}}}$ = {rcac:+.2f}",
                    transform=ax.transAxes, fontsize=PS.ANNOT_FS, color="#555555",
                    va="bottom", ha="right", zorder=6)

            ax.set_xlim(0, 100)
            ax.set_ylim(0, 100)
            ax.set_xticks([0, 20, 40, 60, 80, 100])
            ax.set_yticks([0, 20, 40, 60, 80, 100])
            ax.xaxis.set_minor_locator(MultipleLocator(5))
            ax.yaxis.set_minor_locator(MultipleLocator(5))
            PS.apply_ax(ax, grid="y")
            ax.tick_params(which="minor", length=1.4, width=0.4, color="#777777",
                           labelsize=0)
            if r == 0:
                ax.set_title(f"{DS_TITLE[ds]}   k = {k}", loc="center", pad=4,
                             fontsize=9.5, fontweight="bold")
            if c == 0:
                ax.set_ylabel("Criterion rank (percentile)", labelpad=2)
            ax.set_xlabel(f"Subset {MET[m][1]} percentile", labelpad=2)

    for i, tag in enumerate("abcdef"):
        ax = axes[i // 3, i % 3]
        ax.text(0.995, 1.03, tag, transform=ax.transAxes, fontsize=PS.ANNOT_FS,
                va="bottom", ha="right", fontweight="bold")

    handles = [plt.Line2D([], [], color=BAND_COL[b], lw=1.6)
               for b in ("high", "mid", "low")]
    fig.legend(handles, [BAND_LAB[b] for b in ("high", "mid", "low")],
               loc="lower center", ncol=3, fontsize=PS.LEGEND_FS, frameon=False,
               handlelength=1.6, columnspacing=2.6, bbox_to_anchor=(0.5, 0.018))
    fig.subplots_adjust(left=0.092, right=0.984, bottom=0.175, top=0.915,
                        wspace=0.24, hspace=0.34)
    for ext in ("png", "pdf", "svg"):
        dpi = 300 if ext == "png" else None
        fig.savefig(f"{a.out}.{ext}", dpi=dpi)
        print("saved", f"{a.out}.{ext}")


if __name__ == "__main__":
    main()
