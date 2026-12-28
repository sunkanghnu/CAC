"""Monotonicity plot: criterion score versus geometric separability (silhouette) percentile.

x = silhouette percentile of the random subset among 200 subsets (0-100)
y = percentile of the criterion score (sign-corrected by selector.descending, 0-100)
A perfect proxy gives y = x along the diagonal; no information gives y = 50.
"""
from __future__ import annotations

import os
import sys
import glob
import argparse

import numpy as np
from scipy.stats import rankdata, spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fseval.config import Config
from fseval.methods import build_selectors
from geometry_analysis import geo_metrics as G

COLORS = {"bahsic": "#12467f", "fcbf": "#1e7a4f",
          "relieff": "#d98324", "ndfs": "#7a5195"}
LABEL = {"bahsic": "BAS-SIC", "fcbf": "FCBF", "relieff": "ReliefF", "ndfs": "NDFS"}
ALIAS = {"bahsic": "bassic"}
CRIT = ["bahsic", "fcbf", "relieff", "ndfs"]
NB = 12


def load_metrics(ds, k):
    pat = os.path.join("cache", f"{ds}__rawtrain-v1", "metrics",
                       f"metric_*_classification_k{k}_q200_s42.npy")
    out = {}
    for f in sorted(glob.glob(pat)):
        core = os.path.basename(f)[len("metric_"):-len(f"_classification_k{k}_q200_s42.npy")]
        v = np.load(f)
        if np.ndim(v) == 1 and len(v) == 200:
            out[core.rsplit("_", 1)[0]] = v
    return out


def pct(v):
    r = rankdata(v, method="average")
    return 100.0 * (r - 1) / (len(v) - 1)


def binned(x, y, nb=NB):
    edges = np.quantile(x, np.linspace(0, 1, nb + 1))
    idx = np.clip(np.digitize(x, edges[1:-1]), 0, nb - 1)
    cx, med, lo, hi = [], [], [], []
    for b in range(nb):
        m = idx == b
        if m.sum() < 2:
            continue
        cx.append(np.median(x[m]))
        med.append(np.median(y[m]))
        lo.append(np.quantile(y[m], 0.25))
        hi.append(np.quantile(y[m], 0.75))
    return map(np.asarray, (cx, med, lo, hi))


def panel_data(cfg, ds, k):
    sil = np.load(os.path.join("results", "geometry_analysis", f"sil_rand_{ds}_k{k}.npy"))
    metrics = load_metrics(ds, k)
    sels = {s.name: s for s in build_selectors(cfg, "classification", CRIT)}
    _, _, _, X_tr, y_tr, X_org, _ = G.load_dataset(cfg, ds)
    hd = cfg.experiment["highdim"]
    ncl = len(np.unique(y_tr))
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import StandardScaler

    out = {"x": pct(sil), "curves": {}, "sel_pct": {}}
    for m, sel in sels.items():
        key = m if m in metrics else ALIAS[m]
        d = 1.0 if sel.descending else -1.0
        v = d * metrics[key]
        r, p = spearmanr(v, sil)
        out["curves"][m] = (pct(v), float(r), float(p))
        idx = G.selected_indices(sel, X_tr, y_tr, X_org, k, hd, ncl)
        Z = StandardScaler().fit_transform(X_tr[:, idx])
        s = float(silhouette_score(Z, y_tr))
        out["sel_pct"][m] = 100.0 * (np.sum(sil < s) + 0.5 * np.sum(sil == s)) / len(sil)
    return out


def draw(ax, dat, title, sub, tag):
    x = dat["x"]
    ax.plot([0, 100], [0, 100], ls="--", lw=0.9, color="0.5", zorder=1)
    ax.plot([0, 100], [50, 50], ls=":", lw=0.9, color="0.8", zorder=1)
    ax.plot([0, 100], [7.0, 7.0], color="0.9", lw=0.6, zorder=0)
    for m in CRIT:
        y, r, p = dat["curves"][m]
        cx, med, lo, hi = binned(x, y)
        c = COLORS[m]
        ax.fill_between(cx, lo, hi, color=c, alpha=0.10, lw=0, zorder=2)
        ax.plot(cx, med, color=c, lw=1.5, zorder=3)
        sp = dat["sel_pct"][m]
        ax.plot([sp, sp], [4.2, 9.8], color=c, lw=2.0, zorder=4, solid_capstyle="butt")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.tick_params(labelsize=8, width=0.8, length=2.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.text(0.02, 0.975, title, transform=ax.transAxes, fontsize=8.5,
            va="top", ha="left", fontweight="bold")
    ax.text(0.02, 0.900, sub, transform=ax.transAxes, fontsize=8,
            va="top", ha="left", color="0.35")
    ax.text(0.995, 1.015, tag, transform=ax.transAxes, fontsize=8,
            va="bottom", ha="right", fontweight="bold")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(
        "results", "geometry_analysis", "fig_geo_monotone"))
    a = ap.parse_args()
    cfg = Config()

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8,
        "axes.labelsize": 8, "axes.linewidth": 0.8,
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.6), dpi=600)
    specs = [("spambase", 6, "spambase", "k = 6, FSR = 0.11", "a"),
             ("student_success", 4, "student_success", "k = 4, FSR = 0.11", "b")]
    handles = [Line2D([], [], color=COLORS[m], lw=1.5, label=LABEL[m]) for m in CRIT]
    for ax, (ds, k, title, sub, tag) in zip(axes, specs):
        dat = panel_data(cfg, ds, k)
        print(f"[{ds}] k={k} sel_pct={ {m: round(v,1) for m, v in dat['sel_pct'].items()} }")
        for m, (y, r, p) in dat["curves"].items():
            print(f"   {m:8s} rho={r:+.3f}  p={p:.2e}")
        draw(ax, dat, title, sub, tag)
    axes[0].set_ylabel("Criterion percentile rank", labelpad=1.5)
    for ax in axes:
        ax.set_xlabel("Subset silhouette percentile", labelpad=1.5)

    handles += [
        Line2D([], [], color="0.5", ls="--", lw=0.9, label="Perfect proxy (y = x)"),
        Line2D([], [], color="0.8", ls=":", lw=0.9, label="No information (y = 50)"),
        Line2D([], [], color="0.35", lw=2.0, label="Selected top-k (color-coded)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=8,
               frameon=False, handlelength=1.4, columnspacing=1.6,
               handletextpad=0.5, bbox_to_anchor=(0.5, 0.005))
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.305, top=0.925, wspace=0.16)
    for ext in ("png", "pdf"):
        p = f"{a.out}.{ext}"
        fig.savefig(p, dpi=600)
        print("saved", p)


if __name__ == "__main__":
    main()
