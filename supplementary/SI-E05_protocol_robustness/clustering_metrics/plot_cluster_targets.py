# -*- coding: utf-8 -*-
"""Clustering CAC under three task targets (ACC / ARI / NMI), primary caliber.

Statistics use the first five FSR levels (PRIMARY, FSR <= 50%) of every
clustering dataset, matching the main-text tables.  Two panels of identical
axis width:
  a  16 criteria x 3 targets, pooled mean CAC
  b  5 datasets (plus pooled) x 3 targets, mean CAC
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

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
sys.path.insert(0, os.path.join(ROOT, "analysis"))
STYLE_DIR = None
for _cand in (os.path.join(ROOT, "paper", "final_assets"),
              os.path.join(ROOT, "analysis", "figures")):
    if os.path.isfile(os.path.join(_cand, "style.py")):
        STYLE_DIR = _cand
        break
if STYLE_DIR is None:
    raise RuntimeError("style.py not found under %s" % ROOT)
sys.path.insert(0, STYLE_DIR)

import common as C  # noqa: E402
import style as S  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

SRC = os.path.join(os.path.dirname(HERE), "results", "clustering_metrics", "all_unit.csv")
TAB = S.TABLEDIR
BAND = 0.139
TG = ["ACC", "ARI", "NMI"]
COL = {"ACC": S.C_ACC, "ARI": S.C_CAC, "NMI": S.C_REF}
MK = {"ACC": "o", "ARI": "s", "NMI": "^"}
DS_ORDER = ["bankruptcy", "coil20", "ionosphere", "obesity", "parkinsons"]
DS_DISP = {"bankruptcy": "Bankruptcy", "coil20": "COIL20",
           "ionosphere": "Ionosphere", "obesity": "Obesity",
           "parkinsons": "Parkinsons"}

S.init()
raw = pd.read_csv(SRC, encoding="utf-8-sig")
# PRIMARY caliber: first five FSR levels per dataset
pair = []
for ds in sorted(raw.dataset.unique()):
    pair += [(ds, k) for k in C.k_levels(ds, "clustering")]
raw["pair"] = list(zip(raw.dataset, raw.k))
d = raw[raw.pair.isin(set(pair))].copy()

crit = d.groupby(["method", "metric"]).cac.mean().unstack()[TG]
crit["avg"] = crit.mean(axis=1)
crit = crit.sort_values("avg", ascending=False)

dsm = d.groupby(["dataset", "metric"]).cac.mean().unstack()[TG]
pool = d.groupby("metric").cac.mean()[TG]

fig = S.new_fig(78, "full")
H, B = 0.738, 0.128          # axes height / bottom, in figure fractions
ax_a = fig.add_axes([0.175, B, 0.325, H])
ax_b = fig.add_axes([0.660, B, 0.325, H])

XL = (-0.30, 0.30)
for ax, nrow in ((ax_a, len(crit)), (ax_b, len(DS_ORDER) + 1)):
    ax.axvspan(-BAND, BAND, color="#D9D9D9", alpha=0.42, lw=0, zorder=0)
    ax.axvline(0, color="#8A8A8A", lw=0.5, ls=(0, (2.0, 2.0)), zorder=1)
    ax.set_xlim(*XL)
    ax.set_ylim(nrow - 0.55, -0.45)
    ax.set_yticks(range(nrow))
    S.clean(ax, grid="x")
    ax.set_xticks([-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3])

# ---------------- panel a ----------------
ax_a.set_yticklabels(crit.index, fontsize=S.FS["tick"])
for i, (name, row) in enumerate(crit.iterrows()):
    v = [row[t] for t in TG]
    ax_a.plot([min(v), max(v)], [i, i], color="#B0B0B0", lw=0.5, zorder=2)
    for t in TG:
        ax_a.scatter(row[t], i, s=11, marker=MK[t], color=COL[t],
                     linewidths=0.35, edgecolors="white", zorder=4)
ax_a.set_xlabel("CAC")
ax_a.tick_params(axis="y", length=0, pad=2)
ax_a.set_title("Mean CAC per criterion", pad=3.0)

# ---------------- panel b ----------------
labs = [DS_DISP[x] for x in DS_ORDER] + ["Pooled"]
ax_b.set_yticklabels(labs, fontsize=S.FS["tick"])
for i, name in enumerate(DS_ORDER):
    row = dsm.loc[name]
    v = [row[t] for t in TG]
    ax_b.plot([min(v), max(v)], [i, i], color="#B0B0B0", lw=0.5, zorder=2)
    for t in TG:
        ax_b.scatter(row[t], i, s=13, marker=MK[t], color=COL[t],
                     linewidths=0.35, edgecolors="white", zorder=4)
i = len(DS_ORDER)
v = [pool[t] for t in TG]
ax_b.plot([min(v), max(v)], [i, i], color="#B0B0B0", lw=0.6, zorder=2)
for t in TG:
    ax_b.scatter(pool[t], i, s=16, marker=MK[t], color=COL[t],
                 linewidths=0.35, edgecolors="white", zorder=4)
ax_b.axhline(len(DS_ORDER) - 0.5, color="#E0E0E0", lw=0.5, zorder=1)
ax_b.set_xlabel("CAC")
ax_b.tick_params(axis="y", length=0, pad=2)
ax_b.set_title("Mean CAC per dataset", pad=3.0)

# legend above panel a
handles = [plt.Line2D([], [], marker=MK[t], color=COL[t], ls="", ms=3.8,
                      markeredgecolor="white", markeredgewidth=0.35,
                      label=t) for t in TG]
ax_a.legend(handles=handles, ncol=3, frameon=False, loc="lower left",
            bbox_to_anchor=(0.02, 1.06), handletextpad=0.35,
            columnspacing=1.4, borderaxespad=0.0)

# panel letters on the title line, outside the axes
S.panel_title(ax_a, "a", pad=2.5)
S.panel_title(ax_b, "b", pad=2.5)

paths = S.save(fig, "si-fig8")

# ---------------- SI table ----------------
rows = []
for t in TG:
    s = d[d.metric == t]
    mm = s.groupby("method").cac.mean().sort_values(ascending=False)
    band = round(float((s.cac.abs() <= BAND).mean() * 100), 1)
    pos = round(float((s.cac > BAND).mean() * 100), 1)
    neg_exact = float((s.cac < -BAND).mean() * 100)
    neg = round(100.0 - band - pos, 1)
    print("%s  band %.2f  neg %.2f  pos %.2f  exact sum %.2f"
          % (t, float((s.cac.abs() <= BAND).mean() * 100),
             neg_exact, float((s.cac > BAND).mean() * 100),
             float((s.cac.abs() <= BAND).mean() * 100) + neg_exact
             + float((s.cac > BAND).mean() * 100)))
    rows.append({
        "Target": t,
        "FSR levels": "10-50%",
        "Cells": len(s),
        "Mean CAC": round(s.cac.mean(), 4),
        "Median CAC": round(s.cac.median(), 4),
        "Share |CAC| <= 0.139, %": band,
        "Share CAC < -0.139, %": neg,
        "Share CAC > 0.139, %": pos,
        "Highest criterion (mean CAC)": "%s (%.3f)" % (mm.index[0], mm.iloc[0]),
    })
tab = pd.DataFrame(rows)
os.makedirs(TAB, exist_ok=True)
tp = os.path.join(TAB, "Supplementary-Table 2.csv")
tab.to_csv(tp, index=False, encoding="utf-8-sig")
print(tab.to_string(index=False))
print("rank agreement", {a + "-" + b: round(spearmanr(crit[a], crit[b])[0], 3)
                         for a, b in (("ACC", "ARI"), ("ACC", "NMI"), ("ARI", "NMI"))})
print(paths)


