# -*- coding: utf-8 -*-
"""Publication figure for the wrapper/embedded F6 experiment.

Two equal-width panels on the 180 mm full-width canvas.
  a  CAC by criterion type: Wrapper diagonal / off-diagonal,
     Embedded c* / c*/10 (cell-level boxes with faint points).
  b  CAC by dataset: Wrapper diagonal, Embedded c* / c*/10 (means over k).
Both panels mark the q=200 null band |CAC| <= 0.139.
"""
import os
import sys

import numpy as np
import pandas as pd

EXP = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(EXP, "paper", "final_assets"))
sys.path.insert(0, os.path.join(EXP, "supplementary", "SI-E11_wrapper_embedded", "wrapper_embedded_analysis"))

import style as S  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

BAND = 0.139
CAC_CSV = os.path.join(EXP, "supplementary", "SI-E11_wrapper_embedded", "wrapper_embedded_analysis", "out", "cac",
                       "cac_cells.csv")
SI_CSV = os.path.join(EXP, "supplementary", "SI-E11_wrapper_embedded", "wrapper_embedded_analysis", "out", "cac",
                      "si_table.csv")

C_WRAP = S.C_CAC            # deep teal family for wrapper
C_EMB = S.C_ACC             # dark brown family for embedded
C_WRAP_LT = S.tint(C_WRAP, 0.45)
C_EMB_LT = S.tint(C_EMB, 0.45)

S.init()
df = pd.read_csv(CAC_CSV, encoding="utf-8-sig")
w = df[df.kind == "wrapper"].copy()
w["diag"] = w.eval_model == w.criterion
e = df[df.kind == "embedded"].copy()
cstar = e.criterion.isin(["embedded_c0.5", "embedded_c0.2"])
groups = [
    ("Wrapper\ndiagonal", w[w.diag].cac_spearman, C_WRAP),
    ("Wrapper\noff-diagonal", w[~w.diag].cac_spearman, C_WRAP_LT),
    ("Embedded\nc*", e[cstar].cac_spearman, C_EMB),
    ("Embedded\nc*/10", e[~cstar].cac_spearman, C_EMB_LT),
]

si = pd.read_csv(SI_CSV, encoding="utf-8-sig")
order = ["spambase", "student_success", "ovarian", "traffic", "communities_crime"]
disp = {"spambase": "Spambase", "student_success": "Student\nsuccess",
        "ovarian": "Ovarian", "traffic": "Traffic",
        "communities_crime": "Crime"}

fig = S.new_fig(74, "full")
ax_a = fig.add_axes([0.12, 0.16, 0.40, 0.74])
ax_b = fig.add_axes([0.62, 0.16, 0.36, 0.74])

# ---------------- panel a: boxes by criterion type ----------------
rng = np.random.default_rng(0)
for i, (lab, vals, col) in enumerate(groups):
    v = np.asarray(vals, dtype=float)
    bp = ax_a.boxplot(v, positions=[i], widths=0.62, patch_artist=True,
                      showfliers=False,
                      medianprops=dict(color="white", lw=1.0),
                      boxprops=dict(facecolor=col, edgecolor="black", lw=0.5),
                      whiskerprops=dict(color=col, lw=0.6),
                      capprops=dict(color=col, lw=0.6))
    jx = rng.normal(i, 0.10, size=len(v))
    ax_a.scatter(jx, v, s=2.0, color=col, alpha=0.10, linewidths=0, zorder=3)
ax_a.axhspan(-BAND, BAND, color="#C9C9C9", alpha=0.45, lw=0, zorder=0)
ax_a.axhline(0, color="#7A7A7A", lw=0.5, ls=(0, (2, 2)), zorder=1)
ax_a.set_xticks(range(4))
ax_a.set_xticklabels([g[0] for g in groups], fontsize=S.FS["tick"])
ax_a.set_ylim(-0.5, 1.05)
ax_a.set_ylabel("CAC")
ax_a.set_title("By criterion type", pad=3.0)
ax_a.tick_params(axis="x", length=0)
S.clean(ax_a)

# ---------------- panel b: by dataset ----------------
x = np.arange(len(order))
wd = 0.26
series = [
    ("wrapper_diag_mean", "Wrapper\ndiagonal", C_WRAP),
    ("embedded_cstar_mean", "Embedded c*", C_EMB),
    ("embedded_low_mean", "Embedded c*/10", C_EMB_LT),
]
for j, (col, lab, colr) in enumerate(series):
    vals = [float(si.loc[si.dataset == d, col].iloc[0]) for d in order]
    ax_b.bar(x + (j - 1) * wd, vals, wd, color=colr, edgecolor="black",
             linewidth=0.4, label=lab.replace("\n", " "))
ax_b.axhspan(-BAND, BAND, color="#C9C9C9", alpha=0.45, lw=0, zorder=0)
ax_b.axhline(0, color="#7A7A7A", lw=0.5, ls=(0, (2, 2)), zorder=1)
ax_b.set_xticks(x)
ax_b.set_xticklabels([disp[d] for d in order], fontsize=S.FS["tick"])
ax_b.set_ylim(-0.15, 1.05)
ax_b.set_ylabel("CAC")
ax_b.set_title("By dataset", pad=3.0)
ax_b.tick_params(axis="x", length=0)
S.clean(ax_b)
ax_b.legend(frameon=False, loc="upper right", handlelength=1.0,
            columnspacing=1.0, borderaxespad=0.0)

for ax, ch in ((ax_a, "a"), (ax_b, "b")):
    S.panel_title(ax, ch, pad=2.5)

paths = S.save(fig, "si-fig-f6-wrapper-embedded")
print(paths)
