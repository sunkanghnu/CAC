"""CAC and geometric proxy ability: all-criterion scatter plus three representative tier curves.

x (scatter) = CAC at that k (main experiment, mean across five models); used only for grouping
y (scatter) = Spearman between criterion score and subset silhouette (n=200 same-size random
              subsets, sign-corrected by the main-experiment direction)

Representatives are chosen mechanically from CAC (without reference to rho):
  high = closest to 0.9; mid = closest to 0.5; low = smallest |CAC| (no ability by CAC)
"""
from __future__ import annotations

import os
import sys
import glob
import argparse

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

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
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from fseval.config import Config

OUT = os.path.join(os.path.dirname(HERE), "results", "geometry_analysis")
PRECOMPUTED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "precomputed")


def load_rand(kind, ds, k):
    name = f"{kind}_rand_{ds}_k{k}.npy"
    for p in (os.path.join(OUT, name), os.path.join(PRECOMPUTED, name)):
        if os.path.exists(p):
            return np.load(p)
    raise FileNotFoundError(name)


def load_sil(ds, k):
    return load_rand("sil", ds, k)


def load_metrics(ds, k):
    pats = [
        os.path.join("cache", f"{ds}__rawtrain-v1", "metrics",
                     f"metric_*_classification_k{k}_q200_s42.npy"),
        os.path.join(PRECOMPUTED, f"{ds}__rawtrain-v1", "metrics",
                     f"metric_*_classification_k{k}_q200_s42.npy"),
    ]
    out = {}
    for f in sorted(x for pat in pats for x in glob.glob(pat)):
        core = os.path.basename(f)[len("metric_"):-len(f"_classification_k{k}_q200_s42.npy")]
        v = np.load(f)
        if np.ndim(v) == 1 and len(v) == 200:
            out[core.rsplit("_", 1)[0]] = v
    return out


def pct(v):
    r = rankdata(v, method="average")
    return 100.0 * (r - 1) / (len(v) - 1)


def table(cfg, ds, k):
    d = pd.read_csv(os.path.join("results", ds, "cac_classification.csv"))
    g = d[d.k == k].groupby("metric").agg(
        cac=("cac_spearman", "mean"), dirn=("direction", "first")).reset_index()
    ids = {cfg.methods[m]["display"]: m for m in cfg.methods}
    g["id"] = g.metric.map(ids)
    sil = load_sil(ds, k)
    met = load_metrics(ds, k)
    rows = []
    for _, r in g.iterrows():
        if r.id not in met:
            continue
        v = float(r.dirn) * met[r.id]
        rho, p = spearmanr(v, sil)
        rows.append({"dataset": ds, "k": k, "id": r.id, "metric": r.metric,
                     "cac": round(float(r.cac), 4), "dirn": int(r.dirn),
                     "rho": round(float(rho), 4), "p": float(p)})
    df = pd.DataFrame(rows).sort_values("cac", ascending=False)
    df.to_csv(os.path.join(OUT, f"crit_cac_rho_{ds}_k{k}.csv"),
              index=False, encoding="utf-8-sig")

    def pick(target):
        return df.iloc[(df.cac - target).abs().argsort()[:1]].iloc[0]

    rep = {"high": df.iloc[df.cac.values.argmax()],
           "mid": pick(df.cac.mean())}
    fwd = df[df.dirn == 1]
    rep["low"] = fwd.iloc[fwd.cac.values.argmin()]
    return df, rep


def draw_scatter(ax, df, rep):
    ax.axhline(0.0, color="0.8", lw=0.8, zorder=0)
    ax.axvline(0.0, color="0.8", lw=0.8, zorder=0)
    x, y = df.cac.values, df.rho.values
    ax.scatter(x, y, s=11, c="#4a6fa5", alpha=0.85, lw=0, zorder=3)
    offs = {"high": (-8, 9, "right"), "mid": (7, -3, "left"), "low": (7, -3, "left")}
    for tag, col in ([] if rep is None else
                     [("high", "#c0392b"), ("mid", "#d98324"), ("low", "#7a5195")]):
        r = rep[tag]
        ax.scatter([r.cac], [r.rho], s=42, facecolors="none", edgecolors=col,
                   lw=1.4, zorder=4)
        dx, dy, ha = offs[tag]
        ax.annotate(r.metric, (r.cac, r.rho), textcoords="offset points",
                    xytext=(dx, dy), fontsize=8.0, color=col, ha=ha)
    r_s, p_s = spearmanr(df.cac, df.rho)
    ax.text(0.03, 0.05, f"Spearman $\\rho$ = {r_s:+.2f}  (n = {len(df)})",
            transform=ax.transAxes, fontsize=8.0, color="0.25")
    ax.set_xlim(-0.45, 1.0)
    ax.set_ylim(-0.35, 0.95)
    ax.set_xticks([-0.4, -0.2, 0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticks([-0.2, 0, 0.2, 0.4, 0.6, 0.8])
    ax.tick_params(labelsize=8.0, width=0.8, length=2.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    return r_s


def draw_curves(ax, dat, rep):
    cols = {"high": "#c0392b", "mid": "#d98324", "low": "#7a5195"}
    ax.plot([0, 100], [0, 100], ls="--", lw=0.9, color="0.5", zorder=1)
    ax.plot([0, 100], [50, 50], ls=":", lw=0.9, color="0.8", zorder=1)
    for tag in ("high", "mid", "low"):
        y = dat[tag]
        cx, med = y["x"], y["med"]
        ax.fill_between(cx, y["lo"], y["hi"], color=cols[tag], alpha=0.09, lw=0, zorder=2)
        ax.plot(cx, med, color=cols[tag], lw=1.5, zorder=3,
                label=f"{rep[tag].metric}  CAC {rep[tag].cac:+.2f}")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.tick_params(labelsize=8.0, width=0.8, length=2.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="upper left", fontsize=8.0, frameon=False, handlelength=1.4,
              labelspacing=0.28, borderaxespad=0.6)


def kern(x, y, h=24.0, grid=None):
    """Tricube local weighting: mean plus 25/75 quantiles; h is the bandwidth in percentile units."""
    if grid is None:
        grid = np.linspace(1.0, 99.0, 99)
    mu, lo, hi = [], [], []
    for g in grid:
        u = np.abs(x - g) / h
        w = np.clip(1.0 - u ** 3, 0.0, None) ** 3
        s = w.sum()
        if s <= 0:
            mu.append(np.nan); lo.append(np.nan); hi.append(np.nan); continue
        wn = w / s
        mu.append(float((wn * y).sum()))
        o = np.argsort(y)
        ys, cw = y[o], np.cumsum(wn[o])
        lo.append(float(np.interp(0.25, cw, ys)))
        hi.append(float(np.interp(0.75, cw, ys)))
    return grid, np.asarray(mu), np.asarray(lo), np.asarray(hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="spambase")
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--out", default=os.path.join(OUT, "fig_geo_cac"))
    a = ap.parse_args()
    cfg = Config()
    df, rep = table(cfg, a.dataset, a.k)
    print(df.round(3).to_string(index=False))
    print("\nrepresentatives:")
    for t in ("high", "mid", "low"):
        r = rep[t]
        print(f"  {t:5s} {r.metric:14s} CAC={r.cac:+.3f}  rho={r.rho:+.3f}")

    sil = load_sil(a.dataset, a.k)
    met = load_metrics(a.dataset, a.k)
    x = pct(sil)
    dat = {}
    for t in ("high", "mid", "low"):
        r = rep[t]
        v = float(r.dirn) * met[r.id]
        yv = pct(v) if t != "low" else pct(v)
        cx, med, lo, hi = kern(x, yv)
        dat[t] = {"x": cx, "med": med, "lo": lo, "hi": hi}

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                         "axes.labelsize": 8, "axes.linewidth": 0.8,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.95), dpi=600)
    r_s = draw_scatter(axes[0], df, rep)
    draw_curves(axes[1], dat, rep)
    axes[0].set_xlabel("CAC (mean over 5 models)", labelpad=1.5)
    axes[0].set_ylabel("Spearman $\\rho$ (criterion vs silhouette)", labelpad=1.5)
    axes[1].set_xlabel("Subset silhouette percentile", labelpad=1.5)
    axes[1].set_ylabel("Criterion percentile rank", labelpad=1.5)
    axes[0].text(0.02, 0.96, a.dataset, transform=axes[0].transAxes, fontsize=8.5,
                 va="top", ha="left", fontweight="bold")
    axes[0].text(0.02, 0.885, f"k = {a.k}", transform=axes[0].transAxes, fontsize=8.0,
                 va="top", ha="left", color="0.35")
    for ax, tag in zip(axes, ("a", "b")):
        ax.text(1.0, 1.02, tag, transform=ax.transAxes, fontsize=8,
                va="bottom", ha="right", fontweight="bold")
    fig.subplots_adjust(left=0.105, right=0.975, bottom=0.145, top=0.92, wspace=0.36)
    for ext in ("png", "pdf"):
        p = f"{a.out}.{ext}"
        fig.savefig(p, dpi=600)
        print("saved", p)


if __name__ == "__main__":
    main()


