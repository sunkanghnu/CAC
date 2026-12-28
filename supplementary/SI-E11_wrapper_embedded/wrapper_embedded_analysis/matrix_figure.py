# -*- coding: utf-8 -*-
"""F6 supplementary figure: wrapper criteria on classification tasks.

Three 5x5 CAC matrices, one per classification dataset: rows are the criterion
(inner) learner, columns the evaluation learner, cells hold the mean Spearman
CAC over the five subset sizes.  The regression / embedded part is written as
Supplementary Table 3 and is not drawn.
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import TwoSlopeNorm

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
STYLE_DIR = None
for _cand in (os.path.join(ROOT, "paper", "final_assets"),
              os.path.join(ROOT, "analysis", "figures")):
    if os.path.isfile(os.path.join(_cand, "style.py")):
        STYLE_DIR = _cand
        break
if STYLE_DIR is None:
    raise RuntimeError("style.py not found under %s" % ROOT)
if STYLE_DIR not in sys.path:
    sys.path.insert(0, STYLE_DIR)
import style as st  # noqa: E402

SRC = os.path.join(HERE, "out", "cac",
                   "cac_cells.csv")
ITEM = "si-fig17"

CLS = ["SVM", "RFC", "LRC", "KNN", "DST"]
LAB_CLS = {"SVM": "SVM", "RFC": "RF", "LRC": "LR", "KNN": "KNN", "DST": "DT"}
CLS_DS = ["spambase", "student_success", "ovarian"]

st.init()
df = pd.read_csv(SRC, encoding="utf-8-sig")
w = df[(df.kind == "wrapper") & (df.task == "classification")]


def matrix(ds):
    g = w[w.dataset == ds]
    m = g.groupby(["criterion", "eval_model"])["cac_spearman"].mean().unstack()
    return m.reindex(index=CLS, columns=CLS)


mats = {ds: matrix(ds) for ds in CLS_DS}

# ---- canvas ----------------------------------------------------------------
W, H = 180.0, 64.0
fig = st.new_fig(H, "full")


def axm(x, y, ww, hh):
    return fig.add_axes([x / W, y / H, ww / W, hh / H])


# colour: the 11-class BrBG palette card (palette.py brbg) used end to end.
# The observed range of the three matrices is mapped linearly onto the whole
# ramp, warm brown at the low end through the neutral midpoint to deep teal.
_allv = np.concatenate([m.values.ravel() for m in mats.values()]).astype(float)
VMIN = float(np.floor(_allv.min() * 100.0) / 100.0)
VMAX = float(np.ceil(_allv.max() * 100.0) / 100.0)
NORM = matplotlib.colors.Normalize(vmin=VMIN, vmax=VMAX)
CM = st.CMAP_DIV


def hexc(v):
    return matplotlib.colors.to_hex(CM(NORM(v)))


def heat(ax, m, labels_c, labels_r, show_y):
    vals = m.values.astype(float)
    nr, nc = vals.shape
    xx, yy = np.meshgrid(np.arange(nc + 1), np.arange(nr + 1))
    ax.pcolormesh(xx, yy, vals, cmap=CM, norm=NORM,
                  edgecolors="white", linewidth=0.6)
    ax.set_xlim(0, nc)
    ax.set_ylim(0, nr)
    ax.invert_yaxis()
    for i in range(nr):
        for j in range(nc):
            v = vals[i, j]
            ink = st.text_on(hexc(v))
            ax.text(j + 0.5, i + 0.5, f"{v:.2f}", ha="center", va="center",
                    fontsize=st.FS["micro"],
                    color="white" if ink == "white" else st.C_INK)
    ax.set_xticks(np.arange(nc) + 0.5)
    ax.set_xticklabels(labels_c, rotation=45, ha="right",
                       rotation_mode="anchor")
    ax.set_yticks(np.arange(nr) + 0.5)
    ax.set_yticklabels(labels_r if show_y else [])
    ax.tick_params(length=0, pad=2.0)
    for s in ax.spines.values():
        s.set_linewidth(0.6)
        s.set_color("#666666")


X0, SZ, GAP = 24.0, 42.0, 6.0
Y1 = 15.0
first = None
for k, ds in enumerate(CLS_DS):
    ax = axm(X0 + k * (SZ + GAP), Y1, SZ, SZ)
    heat(ax, mats[ds], [LAB_CLS[c] for c in CLS], [LAB_CLS[c] for c in CLS], k == 0)
    ax.set_title(st.DS_DISPLAY[ds], pad=2.5)
    st.panel_title(ax, "abc"[k], pad=2.5)
    vv = mats[ds].values
    for d in range(5):
        ec = "white" if st.text_on(hexc(vv[d, d])) == "white" else st.C_INK
        ax.add_patch(Rectangle((d, d), 1, 1, fill=False, ec=ec, lw=1.1, zorder=5))
    if k == 0:
        first = ax
first.set_ylabel("Criterion learner", labelpad=3)
fig.text((X0 + 1.5 * (SZ + GAP)) / W, (Y1 - 10.0) / H, "Evaluation learner",
         ha="center", va="center", fontsize=st.FS["label"])

# ---- colour bar ------------------------------------------------------------
cax = axm(168.0, Y1, 2.6, SZ)
cb = fig.colorbar(plt.cm.ScalarMappable(norm=NORM, cmap=CM), cax=cax)
ticks = [round(v, 2) for v in np.arange(np.ceil(VMIN * 10.0) / 10.0, VMAX + 1e-9, 0.1)]
cb.set_ticks(ticks)
cb.set_label("Mean CAC", labelpad=3)
cb.ax.tick_params(length=1.8, width=0.5, labelsize=st.FS["tick"])
cb.outline.set_linewidth(0.6)
cb.outline.set_edgecolor("#666666")

st.save(fig, ITEM)
print("saved", ITEM)

# ---- Supplementary Table 3: embedded criteria on regression tasks ----------
DATASET_LABEL = {"traffic": "Traffic", "communities_crime": "Communities Crime"}
PENALTY_LABEL = {"embedded_c0.2": "c = 0.2 (c*)",
                 "embedded_c0.02": "c = 0.02 (c*/10)"}
COL_MAP = {"LNR": "Linear", "RDR": "Ridge", "LSR": "Lasso",
           "GBR": "Gradient boosting", "GFR": "Random forest"}
COLS = ["Linear", "Ridge", "Lasso", "Gradient boosting", "Random forest"]

e = df[(df.kind == "embedded") & (df.task == "regression")]
rows = []
for ds in ("traffic", "communities_crime"):
    for crit in ("embedded_c0.2", "embedded_c0.02"):
        g = e[(e.dataset == ds) & (e.criterion == crit)]
        if g.empty:
            continue
        means = g.groupby("eval_model")["cac_spearman"].mean()
        raw = {label: float(means[code]) for code, label in COL_MAP.items()}
        row = {"Dataset": DATASET_LABEL[ds],
               "Penalty level": PENALTY_LABEL[crit]}
        row.update({c: round(raw[c], 3) for c in COLS})
        row["Linear learners mean"] = round(
            sum(raw[c] for c in ("Linear", "Ridge", "Lasso")) / 3.0, 3)
        row["Tree ensembles mean"] = round(
            (raw["Gradient boosting"] + raw["Random forest"]) / 2.0, 3)
        rows.append(row)
tab = pd.DataFrame(rows)
tp = os.path.join(st.TABLEDIR, "Supplementary-Table 3.csv")
tab.to_csv(tp, index=False, encoding="utf-8")
print("saved", tp)
print(tab.to_string(index=False))
