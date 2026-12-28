# -*- coding: utf-8 -*-
"""Null-band figure: is the analytic 0.139 band the right band?

(a) empirical 95% critical |rho| per task x objective, with the analytic value
    and a ten-fold permutation budget overlaid to separate signal from noise;
(b) realised size of the 0.139 band against the tie fraction of the objective,
    which is the quantity the band is suspected to depend on.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import null_band_lib as C
import style as st

GROUPS = [("classification", "ACC", "Cls ACC"),
          ("clustering", "ACC", "Clu ACC"),
          ("clustering", "ARI", "Clu ARI"),
          ("clustering", "NMI", "Clu NMI"),
          ("regression", "ACC", "Reg ACC")]


def _group_labels(df):
    key = df["task"] + "|" + df["objective"]
    order = [t + "|" + o for t, o, _ in GROUPS]
    return key, order


def run():
    cfg = C.config()
    band = float(cfg["analytic_band"])
    cells = pd.read_csv(os.path.join(C.OUT, "perm_null_cells.csv"),
                        encoding="utf-8-sig")
    prec = pd.read_csv(os.path.join(C.OUT, "perm_precision.csv"),
                       encoding="utf-8-sig")

    st.init()
    fig = st.new_fig(62, width="full")
    gs = fig.add_gridspec(1, 2, left=0.062, right=0.988, bottom=0.175,
                          top=0.925, wspace=0.235)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    # ---- (a) -------------------------------------------------------------
    key, order = _group_labels(cells)
    pos = {k: i + 1 for i, k in enumerate(order)}
    data, cols = [], []
    for k in order:
        s = cells.loc[key == k, "c_emp"].to_numpy()
        data.append(s)
        cols.append(st.TASK_COLS[k.split("|")[0]])
    bp = ax_a.boxplot(data, positions=[pos[k] for k in order], widths=0.62,
                      whis=(5, 95), showfliers=False, patch_artist=True,
                      medianprops=dict(color=st.C_INK, lw=0.9),
                      whiskerprops=dict(color=st.C_MUTE, lw=0.6),
                      capprops=dict(color=st.C_MUTE, lw=0.6),
                      boxprops=dict(lw=0.6))
    for b, c in zip(bp["boxes"], cols):
        b.set_facecolor(st.tint(c, 0.55))
        b.set_edgecolor(c)

    keyp, _ = _group_labels(prec)
    rng = np.random.default_rng(3)
    for k in order:
        s = prec.loc[keyp == k, "c_emp_large"].to_numpy()
        ax_a.scatter(pos[k] + rng.uniform(-0.16, 0.16, s.size), s, s=2.2,
                     facecolors="none", edgecolors=st.C_INK, linewidths=0.4,
                     zorder=3, alpha=0.75)

    ax_a.axhline(band, color=st.C_REF, lw=0.9, ls=(0, (3, 2)), zorder=1)
    ax_a.text(0.985, 0.965, "dashed: 1.96/√(q−1) = %.3f" % band,
              transform=ax_a.transAxes, ha="right", va="top",
              fontsize=st.FS["micro"], color=st.C_REF)
    ax_a.text(0.012, 0.018, "B = 1000 per cell (boxes, %d cells);  "
              "open circles: B = 10000, %d-cell subsample"
              % (len(cells), len(prec)),
              transform=ax_a.transAxes, ha="left", va="bottom",
              fontsize=st.FS["micro"], color=st.C_MUTE)
    ax_a.set_xticks([pos[k] for k in order])
    ax_a.set_xticklabels([lab for _, _, lab in GROUPS], fontsize=st.FS["micro"])
    ax_a.set_ylabel("Empirical 95% critical $|\\rho|$")
    ax_a.set_xlim(0.4, len(order) + 0.6)
    ax_a.set_ylim(0.122, 0.160)
    st.clean(ax_a, grid="y")

    # ---- (b) -------------------------------------------------------------
    for task in C.TASKS:
        s = cells[cells["task"] == task]
        ax_b.scatter(s["tie_frac_obj"], s["level"], s=1.5, alpha=0.35,
                     color=st.TASK_COLS[task], linewidths=0, rasterized=True,
                     label=st.TSHORT[C.TASKS.index(task)])
    ax_b.axhline(0.05, color=st.C_REF, lw=0.9, ls=(0, (3, 2)), zorder=1)
    r = spearmanr(cells["tie_frac_obj"], cells["level"])[0]
    ax_b.text(0.985, 0.05, "nominal 0.05", transform=
              ax_b.get_yaxis_transform(), ha="right", va="bottom",
              fontsize=st.FS["micro"], color=st.C_REF, bbox=st.WHITE_BOX)
    ax_b.text(0.985, 0.975, "$\\rho_s$(tie fraction, band size) = %.3f" % r,
              transform=ax_b.transAxes, ha="right", va="top",
              fontsize=st.FS["micro"], color=st.C_INK)
    ax_b.set_xlabel("Tie fraction of the objective vector")
    ax_b.set_ylabel("Realised size of the 0.139 band")
    ax_b.set_xlim(-0.02, 1.02)
    ax_b.set_ylim(0.0, 0.095)
    ax_b.legend(loc="lower left", frameon=False, handletextpad=0.3,
                markerscale=3.0, ncol=3, columnspacing=0.8,
                borderaxespad=0.15, bbox_to_anchor=(0.0, -0.005))
    st.clean(ax_b, grid="y")

    st.panel(ax_a, "a")
    st.panel(ax_b, "b")

    png = os.path.join(C.OUT, "perm_null_band.png")
    st.normalize(fig)
    fig.savefig(png, dpi=st.DPI, facecolor=st.C_BG)
    import matplotlib.pyplot as plt
    plt.close(fig)
    print("-> %s" % png)
    return png


if __name__ == "__main__":
    run()
