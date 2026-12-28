# -*- coding: utf-8 -*-
"""Figure drawers for final_assets.

One function per figure.  Every draw_* function ONLY reads the plot-ready CSV
produced by the matching prep_* function: no aggregation, no statistics, no
ranking, no derived quantities.  Each writes <item>.svg + <item>.png at a fixed
180 mm canvas into figures/.

Any single figure can be rebuilt independently:
    python build.py main-fig3
"""
from __future__ import annotations

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib import ticker
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle, Polygon
from matplotlib.legend_handler import HandlerTuple, HandlerBase

import style as S
import prep as P

S.init()
FS = S.FS
C_INK, C_MUTE, C_GRID = S.C_INK, S.C_MUTE, S.C_GRID
C_SUPER, C_UNSUP = S.C_SUPER, S.C_UNSUP
C_ACC, C_CAC = S.C_ACC, S.C_CAC
C_GREY, C_RAND = S.C_GREY, S.C_RAND
C_REF = S.C_REF
C_CAC_LT, C_ACC_LT = S.C_CAC_LT, S.C_ACC_LT
WHITE_BOX = S.WHITE_BOX

ROLE = {"super": C_SUPER, "unsup": C_UNSUP, "cac": C_CAC,
        "acc": C_ACC, "neutral": C_GREY, "ink": C_INK}


def D(item, part=None):
    return P.read(os.path.join(S.DATADIR, P.data_name(item, part)))


class _RidgeHandler(HandlerBase):
    """Legend glyph for a ridgeline: a small filled density bump."""

    def create_artists(self, legend, orig_handle, xd, yd, width, height,
                       fontsize, trans):
        xs = np.linspace(-1.0, 1.0, 60)
        ys = np.exp(-(xs ** 2) * 2.4)
        px = (xs + 1.0) * 0.5 * width - xd
        py = ys * height * 0.86 - yd
        verts = list(zip(px, py)) + [(width - xd, -yd), (-xd, -yd)]
        face = orig_handle.get_facecolor()
        edge = orig_handle.get_edgecolor()
        poly = Polygon(verts, closed=True, facecolor=face, edgecolor=edge,
                       linewidth=0.6, alpha=0.75, transform=trans)
        return [poly]


class _WhiskerHandler(HandlerBase):
    """Legend glyph for a boxplot whisker: vertical stem with end caps."""

    def create_artists(self, legend, handle, xd, yd, width, height,
                       fontsize, trans):
        x = width * 0.5 - xd
        y0, y1 = -yd, height - yd
        cap = width * 0.20
        col = handle.get_color()
        lw = handle.get_linewidth()
        return [Line2D([x, x], [y0, y1], color=col, lw=lw),
                Line2D([x - cap, x + cap], [y0, y0], color=col, lw=lw),
                Line2D([x - cap, x + cap], [y1, y1], color=col, lw=lw)]


def _series(df, **kw):
    for k, v in kw.items():
        df = df[df[k] == v]
    return df


# ---------------------------------------------------------------------------
# main-fig1 : concept schematic (placeholder artwork, author-replaceable)
# ---------------------------------------------------------------------------
def draw_main_fig1():
    st = D("main-fig1", "stages").set_index("step")
    ed = D("main-fig1", "edges")
    ft = D("main-fig1", "footer")
    fig = S.new_fig(92)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    for _, e in ed.iterrows():
        a, b = st.loc[int(e.src)], st.loc[int(e.dst)]
        ax.annotate("", xy=(b.x_left - 0.006, b.cy),
                    xytext=(a.x_right + 0.006, a.cy),
                    arrowprops=dict(arrowstyle="-|>", lw=0.9,
                                    color=C_INK, alpha=0.75,
                                    shrinkA=0, shrinkB=0), zorder=2)
    for _, r in st.iterrows():
        ax.add_patch(Rectangle((r.x, r.y), r.w, r.h,
                               facecolor=ROLE[r.colour_role], alpha=0.14,
                               edgecolor=ROLE[r.colour_role], lw=1.0, zorder=3))
        ax.text(r.cx, r.cy + 0.025, r.title, ha="center", va="center",
                fontsize=FS["annot"], weight="bold", color=C_INK, zorder=4)
        ax.text(r.cx, r.cy - 0.035, r.detail, ha="center", va="center",
                fontsize=FS["micro"], color=ROLE[r.colour_role], zorder=4)
    for _, r in ft.iterrows():
        ax.add_patch(Rectangle((r.x, r.y), r.w, r.h,
                               facecolor=ROLE[r.colour_role], alpha=0.08,
                               edgecolor=ROLE[r.colour_role], lw=0.8,
                               ls="--", zorder=3))
        ax.text(r.cx, r.cy + 0.018, r.title, ha="center", va="center",
                fontsize=FS["annot"], weight="bold", color=C_INK, zorder=4)
        ax.text(r.cx, r.cy - 0.025, r.detail, ha="center", va="center",
                fontsize=FS["micro"], color=C_INK, zorder=4)
    ax.text(0.02, 0.955, "a", fontsize=FS["panel"], weight="bold",
            color=C_INK, va="top")
    ax.text(0.98, 0.955, "Schematic placeholder - author artwork to replace",
            fontsize=FS["micro"], color=C_MUTE, va="top", ha="right",
            style="italic")
    S.save(fig, "main-fig1")


# ---------------------------------------------------------------------------
# main-fig2 : descriptive method-level means (3 x 2 lollipop)
# ---------------------------------------------------------------------------
def draw_main_fig2():
    pts, grp, axes = (D("main-fig2", "points"), D("main-fig2", "groups"),
                      D("main-fig2", "axes"))
    # CAC null band: readings inside +-0.139 are not distinguishable from no
    # association (3.3, existence threshold).  Banded only on the CAC column.
    NULL_HI = 0.139
    BAND = "#E9E7E2"
    fig = S.new_fig(170)
    gs = GridSpec(3, 2, figure=fig, hspace=0.78, wspace=0.16,
                  left=0.075, right=0.988, top=0.955, bottom=0.205)
    for ti, task in enumerate(S.TASKS):
        p = pts[pts.task == task]
        am = axes[axes.task == task].iloc[0]
        cfg = [("mean_cac", "Mean CAC",
                (float(am.cac_lo), float(am.cac_hi)), "mean_cac_text"),
               ("mean_acc", "Mean TA",
                (float(am.acc_lo), float(am.acc_hi)), "mean_acc_text")]
        for ci, (col, lab, ylim, text_key) in enumerate(cfg):
            ax = fig.add_subplot(gs[ti, ci])
            letter = "abcdef"[ti * 2 + ci]
            key = "group_mean_cac" if ci == 0 else "group_mean_acc"
            if ci == 0:
                ax.axhspan(-NULL_HI, NULL_HI, color=BAND, lw=0, zorder=-1)
            xs = p.x.to_numpy(dtype=float)
            ys = p[col].to_numpy(dtype=float)
            sup = p.supervised.to_numpy(dtype=int)
            # Stems take the group colour of their head (supervised blue /
            # unsupervised orange) so the lollipop reads as one mark.
            ax.vlines(xs[sup == 1], 0, ys[sup == 1], color=C_SUPER,
                      lw=0.6, alpha=0.62, zorder=1)
            ax.vlines(xs[sup == 0], 0, ys[sup == 0], color=C_UNSUP,
                      lw=0.6, alpha=0.62, zorder=1)
            ax.scatter(xs[sup == 1], ys[sup == 1], s=11, color=C_SUPER,
                       marker="o", edgecolor="white", linewidth=0.4, zorder=3)
            ax.scatter(xs[sup == 0], ys[sup == 0], s=10, color=C_UNSUP,
                       marker="s", edgecolor="white", linewidth=0.4, zorder=3)
            g = grp[(grp.task == task) & (grp.supervised == 1)]
            if len(g):
                ax.axvline(float(g.sep_x.iloc[0]), color=C_GREY, lw=0.8,
                           ls="--", alpha=0.8, zorder=2)
                ax.axhline(float(g[key].iloc[0]), color=C_SUPER, lw=0.7,
                           ls=":", alpha=0.75, zorder=2)
            g0 = grp[(grp.task == task) & (grp.supervised == 0)]
            if len(g0):
                ax.axhline(float(g0[key].iloc[0]), color=C_UNSUP, lw=0.7,
                           ls=":", alpha=0.75, zorder=2)
            for sup, colour, xpos, ha in ((1, C_SUPER, 0.02, "left"),
                                          (0, C_UNSUP, 0.98, "right")):
                gg = grp[(grp.task == task) & (grp.supervised == sup)]
                if len(gg):
                    ax.text(xpos, 0.95, str(gg[text_key].iloc[0]),
                            transform=ax.transAxes, ha=ha, va="top",
                            fontsize=FS["micro"], color=colour,
                            bbox=WHITE_BOX, zorder=8)
            ax.set_ylim(*ylim)
            ax.set_xlim(-0.8, len(xs) - 0.2)
            ax.set_xticks(xs)
            ax.set_xticklabels(p.method.tolist(), rotation=58, ha="right",
                               fontsize=FS["micro"])
            ax.set_ylabel(lab, fontsize=FS["label"], labelpad=5)
            if ci == 0:
                ax.text(-0.16, 1.055, S.TNAMES[ti], transform=ax.transAxes,
                        fontsize=FS["title"], weight="bold", color=C_INK,
                        ha="left", va="bottom")
            ax.grid(axis="y", color=C_GRID, lw=0.5, zorder=0)
            S.clean(ax, left=(ci == 0), bottom=True)
            ax.tick_params(axis="x", length=0)
            # Panel letter above the top spine, near the right edge of each
            # axes: clear of the task name on the left and of the y ticks.
            ax.text(0.99, 1.085, letter, transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=FS["panel"],
                    weight="bold", color=C_INK, zorder=20)
    handles = [Line2D([0], [0], marker="o", ls="", color=C_SUPER,
                      markersize=4, label="Supervised"),
               Line2D([0], [0], marker="s", ls="", color=C_UNSUP,
                      markersize=4, label="Unsupervised"),
               Patch(facecolor=BAND, edgecolor="none",
                     label="CAC null band (-0.139, 0.139)")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.085),
               ncol=3, frameon=False, fontsize=FS["legend"],
               handlelength=1.6, columnspacing=1.8)
    S.save(fig, "main-fig2")


# ---------------------------------------------------------------------------
# main-fig3 : split violins + stratified null bands
# ---------------------------------------------------------------------------
def draw_main_fig3():
    dens, dots = D("main-fig3", "density"), D("main-fig3", "dots")
    groups, box = D("main-fig3", "groups"), D("main-fig3", "box")
    marker_col = C_REF      # muted accent: clear of both group halves and of ink
    fig = S.new_fig(138)
    gs = GridSpec(2, 3, figure=fig, height_ratios=[1.0, 0.72],
                  hspace=0.34, wspace=0.30,
                  left=0.120, right=0.985, top=0.915, bottom=0.145)
    for c, task in enumerate(S.TASKS):
        ax = fig.add_subplot(gs[0, c])
        for sup, side in ((1, -1), (0, +1)):
            d = _series(dens, task=task, supervised=sup)
            if d.empty:
                ax.text(0.21 * side, 58, "n/a", ha="center", va="center",
                        fontsize=FS["micro"], color=C_MUTE, style="italic",
                        bbox=WHITE_BOX, zorder=8)
                continue
            col = C_SUPER if sup else C_UNSUP
            y = d.y.to_numpy(dtype=float)
            x = side * 0.42 * d.density.to_numpy(dtype=float)
            ax.fill_betweenx(y, 0, x, color=col, alpha=0.82, lw=0, zorder=2)
            ax.plot(x, y, color=col, lw=0.8, zorder=3)
            med, mean = float(d["median"].iloc[0]), float(d["mean"].iloc[0])
            ax.plot([0, side * 0.42 * 0.52], [med, med], color=marker_col,
                    lw=1.6, solid_capstyle="round", zorder=4)
            ax.scatter([side * 0.42 * 0.30], [mean], s=17, color=marker_col,
                       edgecolor="white", linewidth=0.7, zorder=5)
            dd = _series(dots, task=task, supervised=sup)
            ax.scatter(dd.x_jitter, dd.rbp, s=2.0, color=C_INK, alpha=0.13,
                       edgecolor="none", zorder=4)
            gl = groups[(groups.task == task) & (groups.supervised == sup)].iloc[0]
            ax.text(0.21 * side, 109.0, gl.label, ha="center", va="center",
                    fontsize=FS["micro"], weight="bold", color=col,
                    bbox=WHITE_BOX, zorder=8)
        ax.axhline(50, color=C_RAND, lw=0.9, ls=":", zorder=6)
        ax.set_xlim(-0.56, 0.56)
        ax.set_ylim(0, 118)
        ax.set_xticks([-0.21, 0.21])
        ax.set_xticklabels(["Supervised", "Unsupervised"], fontsize=FS["tick"])
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_yticklabels(["0", "25", "50", "75", "100"] if c == 0 else [],
                           fontsize=FS["tick"])
        if c == 0:
            ax.set_ylabel("RBP",
                          fontsize=FS["label"])
        ax.set_title(S.TNAMES[c], fontsize=FS["title"], weight="bold", pad=4)
        S.clean(ax, grid="y", left=(c == 0))
        ax.tick_params(axis="x", length=0)
        ax.text(0.99, 1.015, "abc"[c], transform=ax.transAxes,
                ha="right", va="bottom", fontsize=FS["panel"],
                weight="bold", color=C_INK, zorder=20)

    # d : method-level RBP boxplots (the si-fig17 panel moved in) -----------
    ax = fig.add_subplot(gs[1, :])
    b = box.sort_values("x")
    stats = [dict(label=r.method, med=float(r.med), q1=float(r.q1),
                  q3=float(r.q3), whislo=float(r.wlo),
                  whishi=float(r.whi), fliers=[])
             for r in b.itertuples()]
    artists = ax.bxp(stats, positions=b.x.to_numpy(dtype=float),
                     widths=0.62, patch_artist=True, showfliers=False,
                     medianprops=dict(color="black", lw=0.8),
                     boxprops=dict(lw=0.6), whiskerprops=dict(lw=0.6),
                     capprops=dict(lw=0.6))
    for patch, sup in zip(artists["boxes"], b.supervised):
        patch.set_facecolor(C_SUPER if sup else C_UNSUP)
        patch.set_alpha(0.75)
    ax.axhline(50, color=C_RAND, lw=0.9, ls="--", zorder=3)
    ax.set_xlim(float(b.x_min.iloc[0]) - 0.8, float(b.x_max.iloc[0]) + 0.8)
    ax.set_ylim(0, 108)
    ax.set_xticks(b.x)
    ax.set_xticklabels(b.method.tolist(), rotation=55, ha="right",
                       fontsize=FS["micro"])
    ax.set_ylabel("RBP", fontsize=FS["label"])
    ax.grid(axis="y", color=C_GRID, lw=0.5, zorder=0)
    S.clean(ax, grid="y")
    ax.tick_params(axis="x", length=0)
    ax.text(0.99, 1.015, "d", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=FS["panel"],
            weight="bold", color=C_INK, zorder=20)

    # Anatomy of the boxes in d, placed inside the empty lower-left corner.
    box_h = Patch(facecolor=C_GREY, alpha=0.35, edgecolor=C_INK, lw=0.6)
    whisk_h = Line2D([], [], color=C_INK, lw=0.6)
    ax.legend([box_h, whisk_h],
              ["Box: 25–75%", "Whisker: 1.5×IQR"],
              handler_map={whisk_h: _WhiskerHandler()},
              loc="lower left", bbox_to_anchor=(0.008, 0.015),
              ncol=1, frameon=False, fontsize=FS["legend"],
              handlelength=1.2, handleheight=1.0, labelspacing=0.55,
              borderpad=0.2, handletextpad=0.5)

    # Legend for the violin internals: purple bar = median, dot = mean.
    handles = [
        Line2D([0], [0], color=marker_col, lw=1.6, label="Median"),
        Line2D([0], [0], marker="o", ls="", mfc=marker_col, mec="white",
               mew=0.6, markersize=4.5, label="Mean"),
    ]
    fig.legend(handles=handles, loc="center", ncol=2,
               bbox_to_anchor=(0.5, 0.485), frameon=False,
               fontsize=FS["legend"], handlelength=1.6)
    S.save(fig, "main-fig3")


# ---------------------------------------------------------------------------
# si-fig3 : stability phase plane + gap ladder
# ---------------------------------------------------------------------------
def draw_si_fig2():
    """One phase plane: task-coloured points, vertical CAC-TA gaps, grid."""
    pts, meta = D("si-fig3"), D("si-fig3", "meta").iloc[0]
    fig = S.new_fig(86, width="half")
    ax = fig.add_axes([0.150, 0.190, 0.790, 0.710])
    xlo, xhi = float(meta.x_lo), float(meta.x_hi)
    ylo, yhi = float(meta.y_lo), float(meta.y_hi)
    ax.fill_between([xlo, xhi], [xlo, xhi], [yhi, yhi],
                    color=S.C_CAC, alpha=0.075, lw=0, zorder=1)
    ax.fill_between([xlo, xhi], [ylo, ylo], [xlo, xhi],
                    color=S.C_ACC, alpha=0.060, lw=0, zorder=1)
    ax.plot([xlo, xhi], [xlo, xhi], color=C_MUTE, lw=1.0,
            ls="--", zorder=2)
    ax.text(0.40, 0.40, str(meta.diag_label), transform=ax.transData,
            rotation=float(meta.diag_angle), rotation_mode="anchor",
            ha="left", va="top", fontsize=FS["micro"],
            color=C_MUTE, bbox=WHITE_BOX, zorder=8)
    for _, p in pts.iterrows():
        col = str(p.task_colour)
        ax.plot([float(p.drop_x), float(p.drop_x)],
                [float(p.drop_y0), float(p.drop_y1)],
                color=col, lw=1.0, ls=":", alpha=0.80, zorder=3)
        ax.scatter([float(p.acc_stability)], [float(p.cac_stability)],
                   s=40, marker=p["shape"], facecolor="white",
                   edgecolor=col, linewidth=1.4, zorder=5)
        ax.text(float(p.gap_label_x), float(p.gap_label_y),
                "%+.3f" % float(p.gap), fontsize=FS["micro"], ha="left",
                va="center", color=str(p.gap_label_colour),
                bbox=dict(facecolor="white", edgecolor="none",
                          alpha=1.0, pad=0.45), zorder=7)
    ax.set_xlim(xlo, xhi)
    ax.set_ylim(ylo, yhi)
    ax.set_xticks([float(x) for x in str(meta.xticks).split("|")])
    ax.set_yticks([float(y) for y in str(meta.yticks).split("|")])
    ax.set_xlabel(str(meta.xlabel), fontsize=FS["label"])
    ax.set_ylabel(str(meta.ylabel), fontsize=FS["label"])
    ax.grid(color=C_GRID, lw=0.5, zorder=0)
    S.clean(ax)
    handles = [Line2D([0], [0], marker=sh, ls="", mfc="white", mec=C_INK,
                      markersize=4.5, label=m) for sh, (m, _) in
               zip(["o", "s", "^"], S.METRICS)]
    ax.legend(handles=handles, loc="lower right", frameon=False,
              fontsize=FS["micro"], ncol=3, handletextpad=0.20,
              columnspacing=0.6, borderpad=0.15)
    task_handles = [
        Line2D([0], [0], ls="", marker="o", mfc="white",
               mec=S.TASK_COLS[t], mew=1.4, markersize=5,
               label=S.TNAMES[i])
        for i, t in enumerate(S.TASKS)]
    fig.legend(handles=task_handles, loc="lower center",
               bbox_to_anchor=(0.5, 0.055), ncol=3, frameon=False,
               handlelength=1.5, handletextpad=0.35, columnspacing=1.2,
               fontsize=FS["micro"])
    S.save(fig, "si-fig3")


# ---------------------------------------------------------------------------
# main-fig4 : CAC / task accuracy vs FSR (3 x 2)
# ---------------------------------------------------------------------------
def draw_main_fig4():
    d = D("main-fig4")
    RAND = S.C_MUTE
    RAND_BAND = "#E9E7E2"
    fig = S.new_fig(158)
    gs = GridSpec(3, 2, figure=fig, hspace=0.42, wspace=0.30,
                  left=0.088, right=0.935, top=0.945, bottom=0.152)
    for ti, task in enumerate(S.TASKS):
        for ci, panel in enumerate(("cac", "ta")):
            ax = fig.add_subplot(gs[ti, ci])
            g = _series(d, task=task, panel=panel)
            for grp, col, mk in (("sup", C_SUPER, "o"),
                                 ("unsup", C_UNSUP, "s")):
                s = _series(g, series=grp).sort_values("level")
                ax.fill_between(s.fsr_pct, s.lo, s.hi, color=col,
                                alpha=0.14, lw=0, zorder=1)
                ax.plot(s.fsr_pct, s.value, color=col, lw=1.2,
                        marker=mk, markersize=2.8, zorder=3)
            if panel == "cac":
                ax.set_ylim(-0.15, 0.90)
                ax.set_ylabel("Mean CAC", fontsize=FS["label"])
                ax2 = ax.twinx()
                r = _series(g, series="random_acc_range").sort_values("level")
                ax2.fill_between(r.fsr_pct, r.lo, r.hi, color=RAND_BAND,
                                 alpha=0.45, lw=0, zorder=1)
                ax2.plot(r.fsr_pct, r.value, color=RAND, lw=0.9,
                         ls=":", zorder=2)
                ax2.set_ylim(0.0, 0.40)
                ax2.set_ylabel("Random-subset accuracy range",
                               fontsize=FS["micro"], color=RAND)
                ax.set_zorder(ax2.get_zorder() + 1)
                ax.patch.set_visible(False)
                ax2.tick_params(axis="y", labelsize=FS["tick"], colors=RAND)
                ax2.spines["top"].set_visible(False)
            else:
                ax.set_ylim(0.45, 0.95)
                ax.set_ylabel("Mean TA (selected subset)", fontsize=FS["label"])
                r = _series(g, series="random_subset").sort_values("level")
                ax.fill_between(r.fsr_pct, r.lo, r.hi, color=RAND_BAND,
                                alpha=0.72, lw=0, zorder=0.6)
                ax.plot(r.fsr_pct, r.value, color=RAND, lw=1.0,
                        ls=(0, (3.2, 1.6, 1.0, 1.6)), zorder=0.9)
            ax.set_xlim(5, 95)
            ax.set_xticks([10, 30, 50, 70, 90])
            ax.set_xlabel("FSR (%)" if ti == 2 else "", fontsize=FS["label"])
            ax.set_title("%s - %s" % (S.TNAMES[ti],
                                      "CAC" if panel == "cac" else "TA"),
                         fontsize=FS["title"], weight="bold", pad=3)
            S.clean(ax, grid="y")
            ax.text(0.99, 1.015, "abcdef"[ti * 2 + ci], transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=FS["panel"],
                    weight="bold", color=C_INK, zorder=20)
    handles = [(Line2D([0], [0], color=C_SUPER, lw=1.2, marker="o",
                       markersize=3),
                Patch(facecolor=C_SUPER, alpha=0.20, lw=0)),
               (Line2D([0], [0], color=C_UNSUP, lw=1.2, marker="s",
                       markersize=3),
                Patch(facecolor=C_UNSUP, alpha=0.20, lw=0)),
               (Line2D([0], [0], color=RAND, lw=1.0, ls=":"),
                Patch(facecolor=RAND_BAND, alpha=0.85, lw=0)),
               (Line2D([0], [0], color=RAND, lw=1.0,
                       ls=(0, (3.2, 1.6, 1.0, 1.6))),
                Patch(facecolor=RAND_BAND, alpha=0.85, lw=0))]
    labels = ("Supervised criterion",
              "Unsupervised criterion",
              "Random-subset range (left column, dotted)",
              "Random-subset mean and band (right column, dashed)")
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.040),
               ncol=2, frameon=False, fontsize=FS["legend"],
               handler_map={tuple: HandlerTuple(ndivide=2, pad=0.3)},
               handlelength=2.0, handletextpad=0.5, columnspacing=1.8,
               labelspacing=0.55)
    S.save(fig, "main-fig4")


# ---------------------------------------------------------------------------
# main-fig5 : variance-share alluvial
# ---------------------------------------------------------------------------
def draw_main_fig5():
    tb, leg = D("main-fig5"), D("main-fig5", "legend")
    fig = S.new_fig(92)
    gs = GridSpec(1, 3, figure=fig, wspace=0.30,
                  left=0.085, right=0.985, top=0.875, bottom=0.285)
    for c, task in enumerate(S.TNAMES):
        ax = fig.add_subplot(gs[0, c])
        g = tb[tb.task == task].sort_values("factor_index")
        for _, r in g.iterrows():
            S.ribbon(ax, r.acc_lo, r.acc_hi, r.cac_lo, r.cac_hi, r.colour)
            ax.add_patch(Rectangle((0.005, r.acc_lo), 0.085, r.acc_share,
                                   facecolor=r.colour, edgecolor="#E7E2D9",
                                   lw=0.6, zorder=3))
            ax.add_patch(Rectangle((0.910, r.cac_lo), 0.085, r.cac_share,
                                   facecolor=r.colour, edgecolor="#E7E2D9",
                                   lw=0.6, zorder=3))
            for xx, yy, lab in ((r.acc_text_x, r.acc_text_y, r.acc_label),
                                (r.cac_text_x, r.cac_text_y, r.cac_label)):
                txt = "" if pd.isna(lab) else str(lab).strip()
                if txt and txt.lower() != "nan":
                    ax.text(float(xx), float(yy), txt, ha="center",
                            va="center", fontsize=FS["micro"],
                            color=C_INK, zorder=5)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-3, 119)
        ax.set_xticks([0.045, 0.955])
        ax.set_xticklabels(["TA", "CAC"], fontsize=FS["label"],
                           weight="bold", color=C_INK)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_yticklabels(["0", "25", "50", "75", "100%"] if c == 0 else [],
                           fontsize=FS["tick"])
        if c == 0:
            ax.set_ylabel("Share of variance (%)", fontsize=FS["label"])
        ax.grid(axis="y", color=C_GRID, lw=0.5, zorder=0)
        ax.set_title(task, fontsize=FS["title"], weight="bold", pad=4)
        ax.text(0.5, 0.965,
                "Criterion effect  %.1f%%  \u2192  %.1f%%"
                % (g.algorithm_effect_acc.iloc[0], g.algorithm_effect_cac.iloc[0]),
                ha="center", va="top", fontsize=FS["annot"], weight="bold",
                color=C_SUPER, transform=ax.transAxes,
                bbox=dict(facecolor="white", edgecolor="none",
                          alpha=0.92, pad=1.0), zorder=9)
        S.clean(ax, left=False, bottom=False)
        ax.tick_params(axis="x", length=0)
        ax.text(0.99, 0.965, "abc"[c], transform=ax.transAxes,
                ha="right", va="top", fontsize=FS["panel"],
                weight="bold", color=C_INK, zorder=20)
    handles = [Patch(facecolor=str(r.colour), edgecolor="white",
                     label=str(r.label)) for _, r in leg.iterrows()]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.135),
               ncol=8, frameon=False, handlelength=1.0, handleheight=0.9,
               columnspacing=0.9, labelspacing=0.35, fontsize=FS["legend"])
    S.save(fig, "main-fig5")


# ---------------------------------------------------------------------------
# si-fig14 : evaluation-unit reconstruction (100% stacked bars)
# ---------------------------------------------------------------------------
def draw_si_fig9():
    """One-column format: single axis, six compact 100% stacked bars."""
    u = D("si-fig15").sort_values(["task", "unit", "factor_index"])
    fig = S.new_fig(86, width="half")
    ax = fig.add_axes([0.155, 0.315, 0.805, 0.565])
    for _, r in u.iterrows():
        ax.add_patch(Rectangle((r.x - 0.5 * r.bar_width, r.cum_lo),
                               r.bar_width, r.share,
                               facecolor=r.colour, edgecolor="#E7E2D9",
                               lw=0.6, zorder=3))
        lab = ("" if pd.isna(r.segment_label)
               else str(r.segment_label).strip())
        if lab and r.label_side == "in":
            ax.text(r.x, (r.cum_lo + r.cum_hi) / 2.0, lab,
                    ha="center", va="center", fontsize=FS["micro"],
                    color="white" if r.factor_index in (0, 2, 6)
                    else C_INK, zorder=4)
    # Segments between 3% and 5% are too thin to hold a label inside the bar.
    # Their value is printed beside the bar at a nudged height and tied to the
    # segment by a hairline leader: to the left for "Ranked TA" (which has the
    # wide inter-group gap on that side) and to the right for "RBP" (which has
    # the figure margin there).  Labels of one bar are pushed apart vertically.
    thin = u[(u.label_side == "out") & u.segment_label.notna()]
    for _, grp in thin.groupby("x"):
        side = -1.0 if grp.unit.iloc[0] == "Ranked TA" else 1.0
        ys = []
        for _, r in grp.sort_values("cum_lo").iterrows():
            yc = (r.cum_lo + r.cum_hi) / 2.0
            y = max(yc, 4.0)
            if ys and abs(y - ys[-1]) < 5.6:
                y = ys[-1] + 5.6
            ys.append(y)
            x0 = r.x + side * 0.5 * r.bar_width
            ax.plot([x0, x0 + side * 0.05], [yc, y], color=C_MUTE, lw=0.4,
                    zorder=3, clip_on=False)
            ax.text(x0 + side * 0.07, y, str(r.segment_label).strip(),
                    ha=("right" if side < 0 else "left"), va="center",
                    fontsize=FS["micro"], color=C_INK, zorder=4)
    for task in S.TNAMES:
        g = u[u.task == task]
        ax.text(float(g.group_centre.iloc[0]), 103.5, task, ha="center",
                va="bottom", fontsize=FS["title"], weight="bold", color=C_INK)
    bars = u[u.xtick_label.notna()].sort_values("x")
    ax.set_xlim(float(u.x_min.iloc[0]) - 0.42,
                float(u.x_max.iloc[0]) + 0.42)
    ax.set_ylim(-2, 112)
    ax.set_xticks(bars.x)
    ax.set_xticklabels(bars.xtick_label.tolist(), fontsize=FS["tick"])
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_yticklabels(["0", "25", "50", "75", "100%"], fontsize=FS["tick"])
    ax.grid(axis="y", color=C_GRID, lw=0.5, zorder=0)
    S.clean(ax, left=False, bottom=False)
    ax.tick_params(axis="x", length=0)
    # Same legend specification as main-fig5 (full factor names, legend
    # font size, handle and spacing), wrapped to two rows of four because this
    # is a one-column 86 mm figure.
    # Matplotlib fills a multi-column legend column-major, so interleave the
    # handles to read C, D, R, M / C x D, C x R, C x M, higher order.
    order = [0, 4, 1, 5, 2, 6, 3, 7]
    handles = [Patch(facecolor=S.FCOLS[j], edgecolor="#E7E2D9",
                     label=S.FLABS[j]) for j in order]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.108),
               ncol=4, frameon=False, handlelength=1.0, handleheight=0.9,
               columnspacing=0.9, labelspacing=0.35, fontsize=FS["legend"])
    ax.set_ylabel("Share of variance (%)", fontsize=FS["label"])
    S.save(fig, "si-fig15")


# ---------------------------------------------------------------------------
# ed-fig4 : within-(dataset,k) CAC / task accuracy consistency
# ---------------------------------------------------------------------------
def draw_ed_fig4():
    """Two panels: pooled rho heatmap, pooled FSR trend.

    The former panel c (method-level mean CAC and TA at FSR = 10%) was
    dropped: main-fig2 already plots the same comparison at FSR <= 50% over
    models, and the two quantities have incompatible spreads (CAC sd 0.25-0.28
    against TA sd 0.026-0.043 for methods), so a shared axis showed the CAC
    zigzag and a nearly flat TA band rather than any comparison.  The one
    statement it carried - method-level CAC/TA rank agreement (rho = 0.72
    classification, 0.85 regression, with 12/30 and 9/30 methods six or more
    ranks apart) - now lives in the main text of Section 2.2.
    """
    cells, trend = D("ed-fig4", "heatmap"), D("ed-fig4", "trend")
    meta = D("ed-fig4", "meta").iloc[0]
    fig = S.new_fig(96)
    gs = GridSpec(1, 2, figure=fig, width_ratios=[0.86, 1.30],
                  wspace=0.30, left=0.115, right=0.975,
                  top=0.905, bottom=0.145)

    ax = fig.add_subplot(gs[0, 0])
    for _, r in cells.iterrows():
        ax.add_patch(Rectangle((float(r.k_rank) - 1, float(r.row)),
                               0.94, 0.88, facecolor=str(r.colour),
                               edgecolor="white", lw=1.0, zorder=2))
        ax.text(float(r.k_rank) - 1 + 0.47, float(r.row) + 0.44,
                "%.2f" % float(r.value_text), ha="center", va="center",
                fontsize=FS["micro"],
                color="white" if str(r.text_colour) == "white" else C_INK,
                zorder=3)
    nd = int(meta.n_datasets)
    ax.set_xlim(-0.02, 5.02)
    ax.set_ylim(-0.05, nd + 0.05)
    ax.set_xticks([0.47 + i for i in range(5)])
    ax.set_xticklabels(["10%", "20%", "30%", "40%", "50%"],
                       fontsize=FS["tick"])
    ax.set_yticks([r + 0.44 for r in range(nd)])
    order = cells.drop_duplicates("row").sort_values("row")
    ax.set_yticklabels(order["display"].tolist(), fontsize=FS["micro"])
    # Dataset names carry the task colour, plus a thin rule where the
    # classification block ends and the regression block begins.
    for lab, t in zip(ax.get_yticklabels(), order.task.tolist()):
        lab.set_color(S.TASK_COLS[t])
    for y in order.loc[order.task.ne(order.task.shift()), "row"].tolist()[1:]:
        ax.axhline(float(y) - 0.06, color=C_MUTE, lw=0.9, zorder=5)
    ax.set_xlabel(str(meta.x_label), fontsize=FS["label"])
    ax.set_title(str(meta.heat_title), fontsize=FS["title"],
                 weight="bold", pad=3)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
    S.panel_title(ax, "a")

    ax = fig.add_subplot(gs[0, 1])
    for task, lab, mk in (("classification", "Classification", "o"),
                          ("regression", "Regression", "s")):
        g = trend[trend.task == task].sort_values("k_rank")
        if g.empty:
            continue
        col = S.TASK_COLS[task]
        ax.fill_between(g.k_rank, g.lo, g.hi, color=col, alpha=0.16,
                        lw=0, zorder=2)
        ax.plot(g.k_rank, g.rho, mk + "-", color=col, lw=1.5,
                markersize=3.8, label=lab, zorder=3)
    ax.set_xlim(0.7, 5.3)
    ax.set_ylim(0.25, 0.85)
    ax.set_xticks(range(1, 6))
    ax.set_xticklabels(["10%", "20%", "30%", "40%", "50%"],
                       fontsize=FS["tick"])
    ax.set_xlabel(str(meta.x_label), fontsize=FS["label"])
    ax.set_ylabel(str(meta.y_trend), fontsize=FS["label"])
    ax.set_title(str(meta.trend_title), fontsize=FS["title"],
                 weight="bold", pad=3)
    ax.legend(frameon=False, fontsize=FS["micro"], loc="lower left",
              ncol=2, handlelength=1.5, borderpad=0.2, columnspacing=0.9)
    S.clean(ax, grid="y")
    S.panel_title(ax, "b")

    S.save(fig, "ed-fig4")


# ---------------------------------------------------------------------------
# ed-fig3 : cell-level CAC and task-accuracy split violins
# ---------------------------------------------------------------------------
def draw_ed_fig3():
    """Cell-level CAC (a-c) and task accuracy (d-f) in split-violin language."""
    marker_col = C_REF
    BAND = "#E9E7E2"
    NULL = 0.139
    spec = (
        ("cac", "density", "dots", "groups", "abc",
         "Cell-level CAC", True),
        ("ta", "density_ta", "dots_ta", "groups_ta", "def",
         "Cell-level TA", False),
    )
    fig = S.new_fig(180)
    gs = GridSpec(2, 3, figure=fig, wspace=0.26, hspace=0.17,
                  left=0.085, right=0.985, top=0.952, bottom=0.112)
    for r, (tag, dname, dotname, gname, letters, ylabel, is_cac) in enumerate(spec):
        dens = D("ed-fig3", dname)
        dots = D("ed-fig3", dotname)
        groups = D("ed-fig3", gname)
        for c, task in enumerate(S.TASKS):
            ax = fig.add_subplot(gs[r, c])
            if is_cac:
                ax.axhspan(-NULL, NULL, color=BAND, lw=0, zorder=0)
            for sup, side in ((1, -1), (0, +1)):
                d = _series(dens, task=task, supervised=sup)
                if d.empty:
                    ax.text(0.21 * side, 0.0 if is_cac else 0.55, "n/a",
                            ha="center", va="center",
                            fontsize=FS["micro"], color=C_MUTE, style="italic",
                            bbox=WHITE_BOX, zorder=8)
                    continue
                col = C_SUPER if sup else C_UNSUP
                y = d.y.to_numpy(dtype=float)
                x = side * 0.42 * d.density.to_numpy(dtype=float)
                ax.fill_betweenx(y, 0, x, color=col, alpha=0.82, lw=0, zorder=2)
                ax.plot(x, y, color=col, lw=0.8, zorder=3)
                med, mean = float(d["median"].iloc[0]), float(d["mean"].iloc[0])
                ax.plot([0, side * 0.42 * 0.52], [med, med], color=marker_col,
                        lw=1.6, solid_capstyle="round", zorder=4)
                ax.scatter([side * 0.42 * 0.30], [mean], s=17, color=marker_col,
                           edgecolor="white", linewidth=0.7, zorder=5)
                dd = _series(dots, task=task, supervised=sup)
                ax.scatter(dd.x_jitter, dd[tag], s=0.75, color=C_INK,
                           alpha=0.075, edgecolor="none", zorder=4)
                gl = groups[(groups.task == task) &
                            (groups.supervised == sup)].iloc[0]
                ax.text(0.21 * side, 1.10, gl.label, ha="center", va="center",
                        fontsize=FS["micro"], weight="bold", color=col,
                        bbox=WHITE_BOX, zorder=8)
            ax.set_xlim(-0.56, 0.56)
            ax.set_xticks([-0.21, 0.21])
            ax.set_xticklabels(["Supervised", "Unsupervised"],
                               fontsize=FS["tick"])
            if is_cac:
                ax.set_ylim(-1.02, 1.18)
                ax.set_yticks([-0.8, -0.4, 0, 0.4, 0.8])
                ytl = ["-0.8", "-0.4", "0", "0.4", "0.8"]
            else:
                ax.set_ylim(-0.02, 1.16)
                ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
                ytl = ["0", "0.25", "0.5", "0.75", "1.0"]
            if c == 0:
                ax.set_yticklabels(ytl, fontsize=FS["tick"])
                ax.set_ylabel(ylabel, fontsize=FS["label"])
            else:
                ax.set_yticklabels([])
            if r == 0:
                ax.set_title(S.TNAMES[c], fontsize=FS["title"], weight="bold",
                             pad=4)
            S.clean(ax, grid="y", left=(c == 0))
            ax.tick_params(axis="x", length=0)
            ax.text(0.99, 1.015, letters[c], transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=FS["panel"],
                    weight="bold", color=C_INK, zorder=20)

    handles = [
        Line2D([0], [0], color=marker_col, lw=1.6, label="Median"),
        Line2D([0], [0], marker="o", ls="", mfc=marker_col, mec="white",
               mew=0.6, markersize=4.5, label="Mean"),
        Patch(facecolor=BAND, edgecolor="none",
              label="CAC null band (±0.139)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, 0.032), frameon=False,
               fontsize=FS["legend"], handlelength=1.6, columnspacing=1.8)
    S.save(fig, "ed-fig3")


# ---------------------------------------------------------------------------
# ed-fig1 / si-fig2 : CAC matrices
# ---------------------------------------------------------------------------
def _heatmap(ax, mat, meta, xlabel=None, ylabel=True, panel_ch=None):
    cols = [c for c in mat.columns if c != "method"]
    vals = mat[cols].to_numpy(dtype=float)
    norm = TwoSlopeNorm(vmin=float(meta.vmin.iloc[0]),
                        vcenter=float(meta.vcenter.iloc[0]),
                        vmax=float(meta.vmax.iloc[0]))
    im = ax.imshow(vals, cmap=S.cmap_of(str(meta.cmap.iloc[0])), norm=norm,
                   aspect="auto", interpolation="nearest")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([S.DS_DISPLAY.get(c, c) for c in cols],
                       rotation=45, ha="right", fontsize=FS["micro"])
    ax.set_yticks(range(len(mat)))
    ax.set_yticklabels(mat.method.tolist() if ylabel else [],
                       fontsize=FS["micro"])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=FS["label"])
    if panel_ch:
        S.panel(ax, panel_ch, dx=0.005, dy=1.005)
    return im


def draw_ed_fig1():
    """Single continuous 24 x 30 matrix; square cells with printed values."""
    cells, bands, seps, meta = (D("ed-fig1", "cells"), D("ed-fig1", "bands"),
                                D("ed-fig1", "seps"), D("ed-fig1", "meta").iloc[0])
    h_mm = 140.0
    fig = S.new_fig(h_mm)
    fw = fig.get_size_inches()[0] * 25.4
    n_rows, n_cols = int(meta.n_rows), int(meta.n_cols)
    left, bottom = 0.185, 0.168
    cell = min((1.0 - left - 0.100) * fw / n_cols,
               (1.0 - bottom - 0.050) * h_mm / n_rows)
    w_ax = cell * n_cols / fw
    h_ax = cell * n_rows / h_mm
    ax = fig.add_axes([left, bottom, w_ax, h_ax])
    band = fig.add_axes([0.048, bottom, 0.018, h_ax])
    ax.set_xlim(float(meta.xlim_lo), float(meta.xlim_hi))
    ax.set_ylim(float(meta.ylim_lo), float(meta.ylim_hi))
    band.set_xlim(0, 1)
    band.set_ylim(float(meta.ylim_lo), float(meta.ylim_hi))
    band.set_xticks([])
    band.set_yticks([])
    for sp in band.spines.values():
        sp.set_visible(False)
    for _, b in bands.iterrows():
        col, tint = str(b.colour), str(b.tint)
        band.add_patch(Rectangle((0, float(b.y0)), 1,
                                 float(b.y1) - float(b.y0),
                                 facecolor=tint, edgecolor=col, lw=0.7, zorder=2))
        band.text(0.5, (float(b.y0) + float(b.y1)) / 2.0, str(b.label),
                  rotation=90, ha="center", va="center",
                  fontsize=FS["label"], weight="bold", color=col, zorder=3)
        ax.axhspan(float(b.y0), float(b.y1), color=tint, alpha=0.42, zorder=0)
    for _, r in cells.iterrows():
        ax.add_patch(Rectangle((float(r.col) - 0.5, float(r.row) - 0.5), 1, 1,
                               facecolor=str(r.fill), edgecolor="white",
                               lw=0.45, zorder=2))
        ax.text(float(r.col), float(r.row), str(r.value_text),
                ha="center", va="center", fontsize=FS["micro"],
                color="white" if str(r.text_colour) == "white" else C_INK,
                zorder=4)
    for y in seps.y.tolist():
        ax.axhline(float(y), color=C_INK, lw=0.9, zorder=6)
        band.axhline(float(y), color=C_INK, lw=0.9, zorder=6)
    ax.set_xticks(range(int(meta.n_cols)))
    ax.set_xticklabels(S.METHOD_ORDER, rotation=55, ha="right",
                       fontsize=FS["micro"])
    dsets = cells.drop_duplicates("row").sort_values("row")
    ax.set_yticks(dsets.row.tolist())
    ax.set_yticklabels(dsets.display.tolist(), fontsize=FS["micro"])
    for lab, task in zip(ax.get_yticklabels(), dsets.task.tolist()):
        lab.set_color(S.TASK_COLS[task])
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)

    cax = fig.add_axes([left + w_ax + 0.014, bottom, 0.012, h_ax])
    norm = TwoSlopeNorm(vmin=float(meta.vmin), vcenter=float(meta.vcenter),
                        vmax=float(meta.vmax))
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=S.CMAP_DIV), cax=cax)
    cb.set_label(str(meta.cb_label), fontsize=FS["label"], labelpad=2)
    cb.set_ticks([-0.6, -0.3, 0, 0.3, 0.6, 0.9])
    cb.ax.tick_params(labelsize=FS["tick"])
    cb.outline.set_visible(False)

    fig.text(left, bottom + h_ax + 0.012, str(meta.title),
             fontsize=FS["label"], color=C_INK, ha="left", va="bottom")
    foot = str(meta.footer).strip()
    if foot and foot.lower() != "nan":
        fig.text(0.5, 0.040, foot,
                 fontsize=FS["micro"], color=C_MUTE, ha="center")
    S.save(fig, "ed-fig1")


def draw_si_fig6_retired():
    """Three rank ladders (one per task) with the Nemenyi critical difference.

    A dot is the method's mean CAC rank over the datasets of that task (1 = most
    consistent); the thin segment reaches rank + CD, so any dot that lies left
    of the end of the top-ranked method's segment cannot be separated from it.
    Filled dots are separable from the best method; hollow dots are not.
    """
    pts, panels = D("si-fig8", "points"), D("si-fig8", "panels")
    fig = S.new_fig(150.0)
    gw = 0.185
    lefts = [0.170, 0.470, 0.770]
    bottom, hgt = 0.085, 0.815
    for _, pn in panels.iterrows():
        ax = fig.add_axes([lefts[int(pn.panel)], bottom, gw, hgt])
        d = pts[pts.panel == pn.panel]
        for _, r in d.iterrows():
            col = C_SUPER if int(r.supervised) else C_UNSUP
            ax.plot([float(r.mean_rank), float(r.seg_end)], [float(r.y), float(r.y)],
                    color=col, lw=1.0, alpha=0.30, solid_capstyle="butt", zorder=1)
            ax.plot([float(r.mean_rank)], [float(r.y)], marker="o", ms=2.6,
                    mfc=col if int(r.separable) else "white", mec=col, mew=0.8,
                    zorder=3)
        # CD bracket, drawn only where the omnibus Friedman test is significant
        y0 = 0.45
        if int(pn.test_sig):
            ax.plot([float(pn.best_rank), float(pn.best_rank) + float(pn.cd)],
                    [y0, y0], color=C_INK, lw=1.1, zorder=4)
            for x in (float(pn.best_rank), float(pn.best_rank) + float(pn.cd)):
                ax.plot([x, x], [y0 - 0.28, y0 + 0.28], color=C_INK, lw=0.9,
                        zorder=4)
            ax.text(float(pn.best_rank) + float(pn.cd) / 2.0, y0 + 0.34,
                    "CD %.1f" % float(pn.cd), ha="center", va="top",
                    fontsize=FS["micro"], color=C_INK)
        else:
            ax.text(1.0, y0, "Friedman p = %.2f: ranks not separable"
                    % float(pn.friedman_p), ha="left", va="top",
                    fontsize=FS["micro"], color=C_MUTE)
        ax.set_ylim(len(d) + 0.6, -0.1)
        ax.set_yticks(d.y.tolist())
        ax.set_yticklabels(d.method.tolist(), fontsize=FS["micro"])
        for lab, r in zip(ax.get_yticklabels(), d.itertuples()):
            lab.set_color(C_SUPER if int(r.supervised) else C_UNSUP)
        ax.set_xlim(float(pn.x_lo), float(pn.x_hi))
        hi = float(pn.x_hi)
        ticks = [t for t in (1, 5, 10, 15, 20, 25, 30) if t <= hi - 0.5]
        ax.set_xticks(ticks)
        ax.tick_params(labelsize=FS["tick"], length=0)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_color(C_MUTE)
        ax.set_xlabel("Mean CAC rank", fontsize=FS["micro"], color=C_MUTE,
                      labelpad=2)
        ax.set_title("%s\nN=%d, k=%d" % (str(pn.label), int(pn.n_datasets),
                                         int(pn.n_methods)),
                     fontsize=FS["label"], color=C_INK, pad=6)
    fig.text(0.170, 0.028,
             "rank 1 = most consistent; filled dot separable from the top-ranked "
             "method, hollow dot not; bar = Nemenyi CD (95%).",
             fontsize=FS["micro"], color=C_MUTE, ha="left")
    S.save(fig, "si-fig8")


def draw_si_fig7_retired():
    """Six panels (3 tasks x 2 units): decomposition shares with bootstrap CIs."""
    d = D("si-fig9")
    fig = S.new_fig(132.0)
    lefts = [0.155, 0.415, 0.675]
    gw, gh = 0.205, 0.330
    xmax = float(np.ceil(d.hi.max() / 10.0) * 10.0)
    for col in range(3):
        for row in range(2):
            bot = 0.085 if row == 1 else 0.560
            ax = fig.add_axes([lefts[col], bot, gw, gh])
            s = d[(d.col == col) & (d.row == row)].sort_values("y")
            for _, r in s.iterrows():
                y = float(r.y)
                ax.plot([float(r.lo), float(r.hi)], [y, y], color=str(r.colour),
                        lw=1.2, alpha=0.55, solid_capstyle="round", zorder=1)
                ax.plot([float(r.point)], [y], marker="o", ms=3.0,
                        mfc=str(r.colour), mec="white", mew=0.5, zorder=3)
            ax.set_xlim(0, xmax)
            ax.set_ylim(0.4, 8.6)
            ax.set_yticks(s.y.tolist())
            ax.set_yticklabels(s.label.tolist(), fontsize=FS["micro"])
            for lab, c in zip(ax.get_yticklabels(), s.colour.tolist()):
                lab.set_color(str(c))
            ax.tick_params(axis="x", labelsize=FS["tick"], length=2,
                           color=C_MUTE, labelcolor=C_MUTE)
            ax.tick_params(axis="y", length=0)
            for sp in ("top", "right", "left"):
                ax.spines[sp].set_visible(False)
            ax.spines["bottom"].set_color(C_MUTE)
            ax.grid(axis="x", color=C_GRID, lw=0.4, zorder=0)
            ax.set_axisbelow(True)
            if col == 0:
                ax.set_ylabel("Ranked TA" if row == 0 else "RBP",
                              fontsize=FS["label"], color=C_INK, labelpad=40)
            if row == 1:
                ax.set_xlabel("Share of total variance (%)",
                              fontsize=FS["micro"], color=C_MUTE, labelpad=2)
            if row == 0:
                ax.set_title(S.TNAMES[col], fontsize=FS["label"], color=C_INK,
                             pad=5)
    fig.text(0.020, 0.725, "Ranked TA", rotation=90, fontsize=FS["label"],
             color=C_INK, ha="center", va="center")
    fig.text(0.020, 0.250, "RBP", rotation=90, fontsize=FS["label"],
             color=C_INK, ha="center", va="center")
    fig.text(0.155, 0.018,
             "dots: point estimate; bars: 2.5-97.5 percentile of a 1000-replicate "
             "bootstrap over datasets (methods, FSR bands and models fixed).",
             fontsize=FS["micro"], color=C_MUTE, ha="left")
    S.save(fig, "si-fig9")


def draw_ed_fig2():
    """Single continuous 24 x 30 mean-TA matrix, drawn on the ed-fig1 grid.

    Same geometry, task bands and separators as ed-fig1; only the card changes:
    the teal CMAP_CAC ramp over a fixed 0.40-0.90 scale (the main-fig2 accuracy
    axis), with triangular ends for the cells outside that window.
    """
    from matplotlib.colors import Normalize

    cells, bands, seps, meta = (D("ed-fig2", "cells"), D("ed-fig2", "bands"),
                                D("ed-fig2", "seps"), D("ed-fig2", "meta").iloc[0])
    # labels are '.76'-style strings; read them back as text or pandas turns them
    # into floats and the printed cell gains a leading zero ('.76' -> '0.76')
    cells["value_text"] = cells["value_text"].map(
        lambda s: ("%.2f" % float(s)).replace("0.", ".") if str(s) not in ("0",) else "0")
    h_mm = 140.0
    fig = S.new_fig(h_mm)
    fw = fig.get_size_inches()[0] * 25.4
    n_rows, n_cols = int(meta.n_rows), int(meta.n_cols)
    left, bottom = 0.185, 0.168
    cell = min((1.0 - left - 0.100) * fw / n_cols,
               (1.0 - bottom - 0.050) * h_mm / n_rows)
    w_ax = cell * n_cols / fw
    h_ax = cell * n_rows / h_mm
    ax = fig.add_axes([left, bottom, w_ax, h_ax])
    band = fig.add_axes([0.048, bottom, 0.018, h_ax])
    ax.set_xlim(float(meta.xlim_lo), float(meta.xlim_hi))
    ax.set_ylim(float(meta.ylim_lo), float(meta.ylim_hi))
    band.set_xlim(0, 1)
    band.set_ylim(float(meta.ylim_lo), float(meta.ylim_hi))
    band.set_xticks([])
    band.set_yticks([])
    for sp in band.spines.values():
        sp.set_visible(False)
    for _, b in bands.iterrows():
        col, tint = str(b.colour), str(b.tint)
        band.add_patch(Rectangle((0, float(b.y0)), 1,
                                 float(b.y1) - float(b.y0),
                                 facecolor=tint, edgecolor=col, lw=0.7, zorder=2))
        band.text(0.5, (float(b.y0) + float(b.y1)) / 2.0, str(b.label),
                  rotation=90, ha="center", va="center",
                  fontsize=FS["label"], weight="bold", color=col, zorder=3)
        ax.axhspan(float(b.y0), float(b.y1), color=tint, alpha=0.42, zorder=0)
    for _, r in cells.iterrows():
        ax.add_patch(Rectangle((float(r.col) - 0.5, float(r.row) - 0.5), 1, 1,
                               facecolor=str(r.fill), edgecolor="white",
                               lw=0.45, zorder=2))
        ax.text(float(r.col), float(r.row), str(r.value_text),
                ha="center", va="center", fontsize=FS["micro"],
                color="white" if str(r.text_colour) == "white" else C_INK,
                zorder=4)
    for y in seps.y.tolist():
        ax.axhline(float(y), color=C_INK, lw=0.9, zorder=6)
        band.axhline(float(y), color=C_INK, lw=0.9, zorder=6)
    ax.set_xticks(range(int(meta.n_cols)))
    ax.set_xticklabels(S.METHOD_ORDER, rotation=55, ha="right",
                       fontsize=FS["micro"])
    dsets = cells.drop_duplicates("row").sort_values("row")
    ax.set_yticks(dsets.row.tolist())
    ax.set_yticklabels(dsets.display.tolist(), fontsize=FS["micro"])
    for lab, task in zip(ax.get_yticklabels(), dsets.task.tolist()):
        lab.set_color(S.TASK_COLS[task])
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)

    cax = fig.add_axes([left + w_ax + 0.014, bottom, 0.012, h_ax])
    norm = Normalize(vmin=float(meta.vmin), vmax=float(meta.vmax))
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=S.CMAP_DIV), cax=cax,
                      extend=str(meta.extend) if str(meta.extend) != "nan" else "neither")
    cb.set_label(str(meta.cb_label), fontsize=FS["label"], labelpad=2)
    cb.set_ticks([float(x) for x in str(meta.cb_ticks).split(",")])
    cb.ax.tick_params(labelsize=FS["tick"])
    cb.outline.set_visible(False)

    fig.text(left, bottom + h_ax + 0.012, str(meta.title),
             fontsize=FS["label"], color=C_INK, ha="left", va="bottom")
    foot = str(meta.footer).strip()
    if foot and foot.lower() != "nan":
        fig.text(0.5, 0.040, foot,
                 fontsize=FS["micro"], color=C_MUTE, ha="center")
    S.save(fig, "ed-fig2")


def draw_si_fig1():
    """Two overlapping ridges per task; the drawer reads, it never aggregates."""
    from scipy.stats import gaussian_kde

    cells = D("si-fig2", "cells")
    stats = D("si-fig2", "stats")
    c_valid, c_invalid = C_CAC, C_ACC
    xmin, xmax = -0.90, 1.25

    fig = S.new_fig(100)
    gs = GridSpec(1, 2, figure=fig, left=0.085, right=0.985, top=0.880,
                  bottom=0.140, wspace=0.16)
    for i, (task, lab) in enumerate((("classification", "Classification"),
                                     ("regression", "Regression"))):
        ax = fig.add_subplot(gs[0, i])
        g = cells[cells.task == task]
        st = stats[stats.task == task].set_index("group")
        xr = np.linspace(xmin, xmax, 600)
        for valid, z, col, al in ((0, 3, c_invalid, 0.38),
                                  (1, 5, c_valid, 0.42)):
            s = g.loc[g.valid == valid, "head"].to_numpy(float)
            d = gaussian_kde(s, bw_method=0.46)(xr) * len(s)   # units per unit x
            ax.fill_between(xr, 0, d, facecolor=col, alpha=al, lw=0, zorder=z)
            ax.plot(xr, d, color=col, lw=1.1, zorder=z + 1)
            med = float(st.loc["valid" if valid else "invalid", "median"])
            h = float(np.interp(med, xr, d))
            ax.plot([med, med], [0.03 * d.max(), h], color=col, lw=0.9,
                    ls=(0, (2, 1.6)), zorder=z + 2)
            ax.text(med, h + 2.0, "%+.2f" % med, ha="center", va="bottom",
                    fontsize=FS["micro"], color=col, weight="bold",
                    zorder=z + 3)

        ax.plot([0, 0], [0, 102], color=C_MUTE, lw=0.7, ls=":", alpha=0.55,
                zorder=1)
        ax.plot([1, 1], [0, 102], color=C_MUTE, lw=0.7, ls=":", alpha=0.55,
                zorder=1)

        n_val = int(st.loc["valid", "n"])
        n_inv = int(st.loc["invalid", "n"])
        ax.text(0.0, 1.055, "Distribution of FR by CAC validity — %s" % lab,
                transform=ax.transAxes, ha="left", va="bottom",
                fontsize=FS["title"], weight="bold")
        ax.text(1.0, 1.055, "ab"[i], transform=ax.transAxes, ha="right",
                va="bottom", fontsize=FS["panel"], weight="bold", color=C_INK)
        for j, (col, txt) in enumerate(
                ((c_valid, "CAC > 0.139  (n = %d)" % n_val),
                 (c_invalid, "CAC $\\leq$ 0.139  (n = %d)" % n_inv))):
            x0 = 0.012 + 0.468 * j
            ax.scatter([x0], [0.945], s=16, marker="s", color=col,
                       transform=ax.transAxes, clip_on=False, zorder=9)
            ax.text(x0 + 0.024, 0.945, txt, transform=ax.transAxes, ha="left",
                    va="center", fontsize=FS["micro"], color=C_INK)
        ax.text(1.0, 0.945, "AUC %.2f" % float(st.loc["valid", "auc"]),
                transform=ax.transAxes, ha="right", va="center",
                fontsize=FS["micro"], color=C_MUTE)

        ax.set_xlim(xmin, xmax)
        ax.set_ylim(0, 116)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_xlabel("FR relative to a random subset  "
                      "(fraction of attainable headroom)",
                      fontsize=FS["label"], labelpad=3)
        ax.set_ylabel("Cell density (cells per unit)", fontsize=FS["label"],
                      labelpad=4)
        S.clean(ax, grid="y")

    S.save(fig, "si-fig2")


# ---------------------------------------------------------------------------
# si-fig5 : Spearman / Kendall robustness
# ---------------------------------------------------------------------------
def draw_si_fig3():
    lines, sc, stats = (D("si-fig5", "lines"), D("si-fig5", "scatter"),
                        D("si-fig5", "stats").iloc[0])
    fig = S.new_fig(146)
    gs = GridSpec(2, 2, figure=fig, hspace=0.44, wspace=0.26,
                  left=0.075, right=0.985, top=0.905, bottom=0.155)
    fig.suptitle("CAC measured by Spearman and Kendall", y=0.975,
                 fontsize=FS["title"], weight="bold", color=C_INK)
    for i, task in enumerate(S.TASKS):
        ax = fig.add_subplot(gs[i // 2, i % 2])
        g = _series(lines, task=task).sort_values("x")
        ax.plot(g.x, g.spearman, color=C_CAC, lw=1.0, marker="o",
                markersize=2.2, label="Spearman", zorder=3)
        ax.plot(g.x, g.kendall, color=C_ACC, lw=1.0, marker="s",
                markersize=2.2, ls="--", label="Kendall", zorder=3)
        ax.axhline(0, color=C_GREY, lw=0.6, ls=":", zorder=2)
        ax.set_xticks(g.x)
        ax.set_xticklabels(g.method.tolist(), rotation=58, ha="right",
                           fontsize=FS["micro"])
        ax.set_xlim(float(g.x_min.iloc[0]) - 0.8,
                    float(g.x_max.iloc[0]) + 0.8)
        ax.set_ylabel("Mean CAC", fontsize=FS["label"])
        ax.set_title(S.TNAMES[i], fontsize=FS["title"], weight="bold", pad=3)
        S.clean(ax, grid="y")
        ax.tick_params(axis="x", length=0)
        S.panel_title(ax, "abc"[i])
        if i == 0:
            ax.legend(frameon=False, fontsize=FS["micro"], loc="upper right")

    ax = fig.add_subplot(gs[1, 1])
    for sup, mk, face in ((1, "o", C_SUPER), (0, "o", "none")):
        s = sc[sc.supervised == sup]
        ax.scatter(s.spearman, s.kendall, s=6, marker=mk,
                   facecolors=face if face != "none" else "none",
                   edgecolors=C_SUPER if sup else C_UNSUP,
                   linewidths=0.5, alpha=0.45, zorder=3)
    ax.plot([stats.lim_lo, stats.lim_hi], [stats.lim_lo, stats.lim_hi],
            color=C_MUTE, lw=0.8, ls="--", zorder=2)
    ax.text(0.97, 0.04,
            "method-level r = %.3f\ntau = %.3f  (n = %d)"
            % (stats.r_s, stats.tau_k, stats.n),
            transform=ax.transAxes, ha="right", va="bottom",
            fontsize=FS["micro"], color=C_INK, bbox=WHITE_BOX)
    ax.set_xlabel("CAC (Spearman)", fontsize=FS["label"])
    ax.set_ylabel("CAC (Kendall)", fontsize=FS["label"])
    ax.set_title("Rank-correlation agreement", fontsize=FS["title"],
                 weight="bold", pad=3)
    S.clean(ax, grid="y")
    S.panel_title(ax, "d")
    S.save(fig, "si-fig5")


# ---------------------------------------------------------------------------
# si-fig6 : q sensitivity
# ---------------------------------------------------------------------------
def draw_si_fig4():
    """Half-page panel: mean CAC versus the number of random subsets q."""
    d = D("si-fig6")
    fig = S.new_fig(58, width="half")
    ax = fig.add_axes([0.150, 0.200, 0.828, 0.672])
    # colour = supervision family, line style = task
    sup_col = {"classification": "#01665E", "regression": "#35978F"}
    uns_col = {"classification": "#BF812D", "regression": "#8C510A",
               "clustering": "#543005"}
    lstyle = {"classification": "-", "regression": (0, (4.2, 2.0)),
              "clustering": (0, (3.0, 1.4, 1.0, 1.4))}
    mks = {"classification": "o", "regression": "s", "clustering": "^"}
    gname = {"sup": "supervised", "unsup": "unsupervised"}
    holds = {}
    for task in S.TASKS:
        for grp in ("sup", "unsup"):
            s = _series(d, task=task, group=grp).sort_values("q")
            if s.empty:
                continue
            col = sup_col[task] if grp == "sup" else uns_col[task]
            ls = lstyle[task]
            ax.fill_between(s.q, s.lo, s.hi, color=col, alpha=0.16, lw=0, zorder=1)
            ln, = ax.plot(
                s.q, s.mean_cac, color=col, ls=ls,
                lw=1.1 if grp == "sup" else 1.0,
                marker=mks[task], markersize=2.3,
                markerfacecolor=col if grp == "sup" else "white",
                markeredgecolor=col, markeredgewidth=0.6,
                label="%s \u2014 %s" % (S.TNAMES[S.TASKS.index(task)], gname[grp]),
                zorder=3)
            holds[(task, grp)] = ln
    order = [("classification", "sup"), ("regression", "sup"),
             ("classification", "unsup"), ("regression", "unsup"),
             ("clustering", "unsup")]
    handles = [holds[k] for k in order if k in holds]

    ax.set_xlim(10, 212)
    ax.set_ylim(0, 0.70)
    ax.set_xticks([25, 50, 75, 100, 125, 150, 175, 200])
    ax.set_yticks([0, 0.2, 0.4, 0.6])
    ax.tick_params(width=0.6, length=2.2)
    ax.set_xlabel("Number of random subsets q", fontsize=FS["label"])
    ax.set_ylabel("Mean CAC", fontsize=FS["label"])
    ax.set_title("CAC sensitivity to q", fontsize=FS["title"], weight="bold", pad=4)
    S.clean(ax, grid="y")
    ax.legend(handles=handles, frameon=False, fontsize=FS["micro"],
              loc="center left", bbox_to_anchor=(0.012, 0.395),
              handlelength=1.7, handletextpad=0.6, labelspacing=0.5,
              borderaxespad=0.0)
    S.save(fig, "si-fig6")


def draw_si_fig13():
    """Fig. S7 layout: CAC and TA across hyper-parameter tiers, 2 criteria x 2 datasets."""
    d = D("si-fig16")
    fig = S.new_fig(112, "full")
    gs = GridSpec(2, 2, figure=fig, left=0.074, right=0.926,
                  top=0.893, bottom=0.098, hspace=0.40, wspace=0.44)

    def padded(v, frac):
        lo, hi = float(v.min()), float(v.max())
        span = max(hi - lo, 1e-9)
        return lo - frac * span, hi + frac * span

    def nice_ticks(lo, hi, cands):
        for c in cands:
            if (hi - lo) / c >= 2.5:
                step = c
                break
        else:
            step = cands[-1]
        t0 = np.ceil(lo / step) * step
        return np.arange(t0, hi + 1e-9 * step, step)

    dnames = {"heart": S.DS_DISPLAY["heart_disease"],
              "spambase": S.DS_DISPLAY["spambase"]}
    for i, ch in enumerate("abcd"):
        g = d[d.panel == ch].sort_values("pos")
        m, ds = g.method.iloc[0], g.dataset.iloc[0]
        ax = fig.add_subplot(gs[i // 2, i % 2])
        ax2 = ax.twinx()
        pos = g.pos.values
        ax.plot(pos, g.CAC.values, color=S.C_CAC, lw=1.1, marker="o", ms=2.8,
                mfc="white", mew=0.9, zorder=3)
        ax2.plot(pos, g.TA.values, color=S.C_ACC, lw=1.3, ls="--", marker="s",
                 ms=2.4, mfc=S.C_ACC, mew=0, zorder=2)
        if m == "mRMR":
            ax.set_xticks(pos)
            ax.set_xticklabels(["%.2f" % p for p in g.param.values])
            ax.set_xlabel("Correlation weight \u03b1", labelpad=1.5)
        else:
            idx = [j for j, b in enumerate(g.param.values) if int(b) % 2 == 0]
            ax.set_xticks([pos[j] for j in idx])
            ax.set_xticklabels(["%d" % g.param.values[j] for j in idx])
            ax.set_xlabel("Number of bins", labelpad=1.5)
        ax.set_xlim(-0.45, len(g) - 0.55)

        dpos = int(g.pos[g.default == 1].iloc[0])
        ax.axvline(dpos, color=S.C_GREY, lw=0.7, ls=(0, (2.2, 2.2)), zorder=0)
        ax.annotate("default", xy=(dpos, 0), xycoords=("data", "axes fraction"),
                    xytext=(3, 3), textcoords="offset points", ha="left",
                    va="bottom", fontsize=S.FS["micro"], color=S.C_GREY)
        cl = padded(g.CAC.values, 0.14)
        tl = padded(g.TA.values, 0.40)
        ax.set_ylim(*cl)
        ax2.set_ylim(*tl)
        ax.set_yticks(nice_ticks(cl[0], cl[1], (0.1, 0.05, 0.02, 0.01)))
        ax2.set_yticks(nice_ticks(tl[0], tl[1], (5.0, 2.0, 1.0, 0.5)))
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, p: "%.2f" % v))
        ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, p: "%.0f" % v))
        ax.set_ylabel("CAC", labelpad=3.5)
        ax2.set_ylabel("TA: task accuracy (%)", labelpad=5.0)
        S.clean(ax, grid="y")
        ax2.spines["top"].set_visible(False)
        ax2.spines["left"].set_visible(False)
        ax.tick_params(length=0, labelcolor=S.C_CAC)
        ax2.tick_params(length=0, labelcolor=S.C_ACC)
        ax.spines["left"].set_color(S.C_CAC)
        ax2.spines["right"].set_color(S.C_ACC)
        ax.set_title("%s \u2014 %s" % (dnames[ds], m), pad=4.0)
        ax.text(1.0, 1.035, ch, transform=ax.transAxes, ha="right", va="bottom",
                fontsize=S.FS["panel"], weight="bold", color=S.C_INK, zorder=20)

    handles = [
        Line2D([], [], color=S.C_CAC, lw=1.1, marker="o", ms=2.8, mfc="white",
               mew=0.9, label="CAC (left axis)"),
        Line2D([], [], color=S.C_ACC, lw=1.3, ls=(0, (5.0, 1.8)), marker="s",
               ms=2.4, mfc=S.C_ACC, mew=0, label="TA, task accuracy (right axis)"),
        Line2D([], [], color=S.C_GREY, lw=0.7, ls=(0, (2.2, 2.2)),
               label="default setting")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.992),
               ncol=3, frameon=False, fontsize=S.FS["legend"], handlelength=3.0,
               columnspacing=2.0, handletextpad=0.7)
    S.save(fig, "si-fig16")


def draw_si_fig14():
    d = D("si-fig5")
    fig = S.new_fig(178)
    gs = GridSpec(4, 6, figure=fig, hspace=0.52, wspace=0.20,
                  left=0.045, right=0.990, top=0.955, bottom=0.075)
    axes = [fig.add_subplot(gs[i // 6, i % 6]) for i in range(24)]
    for ax, ds in zip(axes, S.ALL_DS):
        g = d[d.dataset == ds]
        for m, sub in g[g.role.isin(["method_sup", "method_uns"])].groupby("series"):
            col = C_SUPER if sub.role.iloc[0] == "method_sup" else C_UNSUP
            ax.plot(sub.sort_values("k").fsr_pct,
                    sub.sort_values("k").cac, color=col, lw=0.35,
                    alpha=0.28, zorder=1)
        for role, col in (("mean_sup", C_SUPER), ("mean_uns", C_UNSUP)):
            s = _series(g, role=role).sort_values("k")
            ax.plot(s.fsr_pct, s.cac, color=col, lw=1.1, zorder=3)
        ax.axhline(0, color=C_GREY, lw=0.4, ls=":", zorder=0)
        ax.set_xlim(8, 52)
        ax.set_ylim(-0.8, 1.0)
        ax.set_xticks([10, 20, 30, 40, 50])
        ax.set_xticklabels(["10", "20", "30", "40", "50"],
                           fontsize=FS["micro"])
        ax.set_yticks([-0.5, 0, 0.5, 1.0])
        ax.set_yticklabels(["-0.5", "0", "0.5", "1.0"],
                           fontsize=FS["micro"])
        ax.set_title(S.DS_DISPLAY[ds], fontsize=FS["micro"], weight="bold", pad=2)
        ax.tick_params(length=1.5, width=0.4)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(axis="y", color=C_GRID, lw=0.35, zorder=0)
    fig.text(0.5, 0.042, "Nominal FSR (%), PRIMARY 10-50% range  -  "
             "thin lines: individual methods; thick lines: group means",
             ha="center", fontsize=FS["micro"], color=C_INK)
    handles = [Line2D([0], [0], color=C_SUPER, lw=1.2, label="Supervised"),
               Line2D([0], [0], color=C_UNSUP, lw=1.2, label="Unsupervised")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.002),
               ncol=2, frameon=False, fontsize=FS["legend"])
    S.save(fig, "si-fig5")


# ---------------------------------------------------------------------------
# si-fig17 : method-level RBP boxplot from precomputed box statistics
# ---------------------------------------------------------------------------
def draw_si_fig17_retired():
    b = D("si-fig17").sort_values("x")
    stats = [dict(label=r.method, med=r.med, q1=r.q1, q3=r.q3,
                  whislo=r.wlo, whishi=r.whi, fliers=[])
             for r in b.itertuples()]
    fig = S.new_fig(96)
    gs = GridSpec(1, 1, figure=fig, left=0.075, right=0.988,
                  top=0.915, bottom=0.295)
    ax = fig.add_subplot(gs[0, 0])
    artists = ax.bxp(stats, positions=b.x.to_numpy(dtype=float), widths=0.62,
                     patch_artist=True, showfliers=False,
                     medianprops=dict(color="black", lw=0.8),
                     boxprops=dict(lw=0.6), whiskerprops=dict(lw=0.6),
                     capprops=dict(lw=0.6))
    for box, sup in zip(artists["boxes"], b.supervised):
        box.set_facecolor(C_SUPER if sup else C_UNSUP)
        box.set_alpha(0.75)
    ax.axhline(50, color=C_RAND, lw=0.9, ls="--", zorder=3)
    ax.set_xlim(float(b.x_min.iloc[0]) - 0.8,
                float(b.x_max.iloc[0]) + 0.8)
    ax.set_ylim(0, 100)
    ax.set_xticks(b.x)
    ax.set_xticklabels(b.method.tolist(), rotation=58, ha="right",
                       fontsize=FS["micro"])
    ax.set_ylabel("RBP (random-baseline percentile)", fontsize=FS["label"])
    S.clean(ax, grid="y")
    ax.tick_params(axis="x", length=0)
    handles = [Patch(facecolor=C_SUPER, label="Supervised"),
               Patch(facecolor=C_UNSUP, label="Unsupervised"),
               Line2D([0], [0], color=C_RAND, lw=0.9, ls="--",
                      label="random-selection median (50)")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.10),
               ncol=3, frameon=False, fontsize=FS["legend"])
    S.save(fig, "si-fig17")


# ---------------------------------------------------------------------------
# registry
# ---------------------------------------------------------------------------
def draw_si_fig8():
    """Two panels side by side: permuted null of the method-linked share.

    a: CAC, b: TA.  One ridgeline per task in each panel: kernel density
    of the 500 permuted null shares, the 99th-percentile tick, and the observed
    share as a diamond annotated with its multiple of the 99th percentile.
    """
    d = D("si-fig14", "summary")
    dens = D("si-fig14", "density")
    fig = S.new_fig(68.0, width="full")
    specs = [dict(metric="CAC", letter="a", pos=[0.048, 0.300, 0.446, 0.600],
                  xlab="Share of CAC variance from method identity (%)"),
             dict(metric="ACC", letter="b", pos=[0.529, 0.300, 0.446, 0.600],
                  xlab="Share of TA variance from method identity (%)")]
    XLIM = (0.0090, 120.0)
    TICKS = [0.01, 0.1, 1.0, 10.0, 100.0]
    H = 0.44
    for sp in specs:
        ax = fig.add_axes(sp["pos"])
        ax.set_xscale("log")
        ax.set_xlim(*XLIM)
        sub = d[d.metric == sp["metric"]].sort_values("row")
        for _, r in sub.iterrows():
            y0 = float(r.row)
            g = dens[(dens.metric == sp["metric"]) & (dens.row == r.row)]
            g = g.sort_values("share")
            col = str(r.colour)
            ax.fill_between(g.share, y0, y0 + g.density * H, color=col,
                            alpha=0.40, lw=0, zorder=2)
            ax.plot(g.share, y0 + g.density * H, color=col, lw=0.9, zorder=3)
            ax.plot([XLIM[0], XLIM[1]], [y0, y0], color=C_GRID,
                    lw=0.5, zorder=1)
            ax.text(XLIM[0] * 1.07, y0 + 0.585, str(r.task_name),
                    fontsize=FS["tick"], color=col, ha="left", va="center",
                    zorder=6)
            ax.plot([float(r.perm_p99)] * 2, [y0, y0 + 0.15], color=C_INK,
                    lw=1.0, zorder=4)
            ax.annotate("%.2f%%" % float(r.perm_p99),
                        (float(r.perm_p99), y0 + 0.050),
                        xytext=(2.4, 0), textcoords="offset points",
                        fontsize=FS["micro"], color=C_MUTE, ha="left",
                        va="bottom", zorder=5)
            xo = float(r.obs_method_pct)
            ax.plot([xo], [y0 + 0.245], marker="D", ms=4.0, color=col,
                    mec="white", mew=0.6, zorder=6)
            ax.annotate("%.2f%% ($\\times$%d)" % (xo, int(round(r.excess))),
                        (xo, y0 + 0.245), xytext=(-3, 4),
                        textcoords="offset points", fontsize=FS["micro"],
                        color=col, ha="right", va="bottom", zorder=6)
        ax.set_ylim(-0.15, 2.72)
        ax.set_yticks([])
        ax.set_xticks(TICKS)
        tick_lab = ["%g" % t for t in TICKS]
        ax.set_xticklabels(tick_lab)
        ax.xaxis.set_minor_locator(ticker.NullLocator())
        ax.set_xlabel(sp["xlab"], fontsize=FS["label"], color=C_INK, labelpad=3)
        for edge in ("top", "right", "left"):
            ax.spines[edge].set_visible(False)
        ax.spines["bottom"].set_color(C_MUTE)
        ax.tick_params(axis="x", labelsize=FS["tick"], length=2, color=C_MUTE,
                       labelcolor=C_MUTE)
        ax.tick_params(axis="y", length=0, pad=6)
        ax.grid(axis="x", color=C_GRID, lw=0.35, zorder=0)
        ax.set_axisbelow(True)
        ax.set_title(sp["letter"], loc="right", fontsize=FS["panel"],
                     color=C_INK, weight="bold", pad=2.5)
    h_task = [Patch(facecolor=S.TASK_COLS[t], edgecolor=S.TASK_COLS[t],
                    lw=0.6) for t in S.TASKS]
    h_ridge = Patch(facecolor="#BFBFBF", edgecolor="#6F6F6F", lw=0.6)
    h_obs = Line2D([], [], marker="D", ms=3.4, color=C_INK, lw=0)
    h_tick = Line2D([], [], marker="|", ms=7.0, mew=1.1, color=C_INK, lw=0)
    leg1 = fig.legend(h_task, [S.TNAMES[i] for i in range(len(S.TASKS))],
                      loc="lower center", bbox_to_anchor=(0.5, 0.068),
                      ncol=3, frameon=False, fontsize=FS["micro"],
                      handlelength=1.2, labelspacing=0.30, columnspacing=2.6,
                      handletextpad=0.45, borderaxespad=0.0,
                      handler_map={Patch: _RidgeHandler()})
    leg2 = fig.legend([h_ridge, h_obs, h_tick],
                      ["permuted null (500 shuffles)", "observed share",
                       "99th pct of the null"],
                      loc="lower center", bbox_to_anchor=(0.5, 0.012),
                      ncol=3, frameon=False, fontsize=FS["micro"],
                      handlelength=1.2, labelspacing=0.30, columnspacing=2.6,
                      handletextpad=0.45, borderaxespad=0.0,
                      handler_map={Patch: _RidgeHandler()})
    for leg in (leg1, leg2):
        for t in leg.get_texts():
            t.set_color(C_INK)
    S.save(fig, "si-fig14")


def draw_si_fig5():
    """CAC under OA / balanced accuracy / macro-F1 as the task target."""
    p = D("si-fig7", "points")
    g = D("si-fig7", "gap")
    meta = D("si-fig7", "meta").set_index("what")["value"]
    fig = S.new_fig(96.0, width="full")

    ax = fig.add_axes([0.072, 0.170, 0.385, 0.735])
    ax.plot([0, 1], [0, 1], color=C_MUTE, lw=0.7, ls=(0, (3, 2)), zorder=1)
    ax.scatter(p.cac_oa, p.cac_bacc, s=8, color=C_CAC, alpha=0.75, lw=0, zorder=3,
               label="bACC")
    ax.scatter(p.cac_oa, p.cac_f1, s=8, facecolor="none", edgecolor=C_ACC,
               alpha=0.75, lw=0.6, zorder=2, label="macro-F1")
    ax.set_xlim(0, 0.95)
    ax.set_ylim(0, 0.95)
    ax.set_xticks([0, 0.3, 0.6, 0.9])
    ax.set_yticks([0, 0.3, 0.6, 0.9])
    ax.set_xlabel("CAC, OA target", fontsize=FS["label"], color=C_INK)
    ax.set_ylabel("CAC, re-targeted", fontsize=FS["label"], color=C_INK)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(C_MUTE)
    ax.tick_params(labelsize=FS["tick"], length=2, color=C_MUTE, labelcolor=C_MUTE)
    ax.text(0.035, 0.945,
            "$\\rho$ = %.4f (bACC)\n$\\rho$ = %.4f (macro-F1)"
            % (meta["rho_oa_bacc"], meta["rho_oa_f1"]),
            transform=ax.transAxes, fontsize=FS["micro"], color=C_INK,
            va="top", ha="left", linespacing=1.6)
    h1 = Line2D([], [], ls="none", marker="o", ms=2.85, color=C_CAC,
                label="bACC")
    h2 = Line2D([], [], ls="none", marker="o", ms=2.85, mfc="none",
                mec=C_ACC, mew=0.6, label="macro-F1")
    ax.legend(handles=[h1, h2], loc="lower right", fontsize=FS["micro"],
              frameon=False, handletextpad=0.5, borderaxespad=0.3)
    ax.set_title("Agreement with the OA target", loc="center",
                 fontsize=FS["title"], color=C_INK, pad=3)
    ax.set_title("a", loc="right", fontsize=FS["panel"], color=C_INK,
                 fontweight="bold", pad=3)
    ax.text(0.760, 0.845, "y = x", transform=ax.transAxes, fontsize=FS["micro"],
            color=C_MUTE, rotation=45, ha="center", va="center")

    ax2 = fig.add_axes([0.600, 0.170, 0.278, 0.735])
    for _, r in g.iterrows():
        y = float(r.y)
        strong = r.dataset == "creditcard"
        lw = 1.3 if strong else 0.9
        a_ = 1.0 if strong else 0.75
        ax2.plot([r.d_bacc_lo, r.d_bacc_hi], [y - 0.14, y - 0.14], color=C_CAC,
                 lw=lw, alpha=a_, solid_capstyle="round")
        ax2.plot([r.d_bacc], [y - 0.14], marker="o", ms=2.85, color=C_CAC,
                 alpha=a_, lw=0)
        ax2.plot([r.d_f1_lo, r.d_f1_hi], [y + 0.14, y + 0.14], color=C_ACC,
                 lw=lw, alpha=a_, solid_capstyle="round")
        ax2.plot([r.d_f1], [y + 0.14], marker="o", ms=2.85, mfc="white",
                 mec=C_ACC, mew=0.6, alpha=a_, lw=0)
    ax2.axvline(0, color=C_MUTE, lw=0.8, zorder=1)
    ax2.set_ylim(-0.75, len(g) - 0.25)
    ax2.set_yticks(g.y.tolist())
    ax2.set_yticklabels(g.ds_display.tolist(), fontsize=FS["micro"])
    ax2.tick_params(axis="y", length=0, pad=3)
    ax2.set_xlim(-0.2, 0.2)
    ax2.set_xticks([-0.2, -0.1, 0, 0.1, 0.2])
    ax2.set_xticklabels(["-0.2", "-0.1", "0", "0.1", "0.2"])
    ax2.set_xlabel("$\\Delta$ = CAC (OA) $-$ CAC (re-targeted)",
                   fontsize=FS["label"], color=C_INK, labelpad=3)
    for sp in ("top", "right", "left"):
        ax2.spines[sp].set_visible(False)
    ax2.spines["bottom"].set_color(C_MUTE)
    ax2.tick_params(axis="x", labelsize=FS["tick"], length=2, color=C_MUTE,
                    labelcolor=C_MUTE)
    ax2.grid(axis="x", color=C_GRID, lw=0.35, zorder=0)
    ax2.set_axisbelow(True)
    hb1 = Line2D([], [], ls="-", lw=0.9, color=C_CAC, marker="o", ms=2.85,
                 mfc=C_CAC, mec=C_CAC, label="bACC")
    hb2 = Line2D([], [], ls="-", lw=0.9, color=C_ACC, marker="o", ms=2.85,
                 mfc="white", mec=C_ACC, mew=0.6, label="macro-F1")
    ax2.legend(handles=[hb1, hb2], loc="lower right", fontsize=FS["micro"],
               frameon=False, handletextpad=0.5, borderaxespad=0.3)
    ax2.set_title("Shift by dataset", loc="center", fontsize=FS["title"],
                  color=C_INK, pad=3)
    ax2.set_title("b", loc="right", fontsize=FS["panel"], color=C_INK,
                  fontweight="bold", pad=3)

    S.save(fig, "si-fig7")


def draw_si_fig6():
    """Downstream tuning: CAC against CAC-tuned, and the shift by family."""
    pts = D("si-fig9", "points")
    dens = D("si-fig9", "density")
    grp = D("si-fig9", "groups").set_index("supervised")
    meta = D("si-fig9", "meta").set_index("what")["value"]
    fig = S.new_fig(74.0, width="full")

    ax = fig.add_axes([0.082, 0.120, 0.338, 0.822])
    ax1 = fig.add_axes([0.530, 0.556, 0.440, 0.385])
    ax2 = fig.add_axes([0.530, 0.120, 0.440, 0.385])

    lo, hi = -0.72, 1.04
    ax.plot([lo, hi], [lo, hi], color=C_MUTE, lw=0.7, ls=(0, (3, 2)), zorder=1)
    for sup, mk, mfc, col in ((1, "o", C_SUPER, C_SUPER),
                              (0, "^", "white", C_UNSUP)):
        g = pts[pts.supervised == sup]
        ax.scatter(g.cac_default, g.cac_tuned, s=9.0, marker=mk, lw=0.55,
                   facecolors=mfc, edgecolors=col, alpha=0.9, zorder=3)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xticks([-0.5, 0, 0.5, 1.0])
    ax.set_yticks([-0.5, 0, 0.5, 1.0])
    ax.set_xlabel("CAC, default model", fontsize=FS["label"], color=C_INK,
                  labelpad=3)
    ax.set_ylabel("CAC, tuned model", fontsize=FS["label"], color=C_INK,
                  labelpad=3)
    ax.text(0.035, 0.965,
            "$\\rho$ = %.3f\n$\\rho_{s}$ = %.3f, $\\rho_{u}$ = %.3f\n$n$ = %d"
            % (meta["rho_all"], meta["rho_sup"], meta["rho_unsup"],
               int(meta["n_points"])),
            transform=ax.transAxes, fontsize=FS["micro"], color=C_INK,
            ha="left", va="top", linespacing=1.5)
    h1 = Line2D([], [], ls="none", marker="o", ms=3.0, mfc=C_SUPER,
                mec=C_SUPER, mew=0.55,
                label="Supervised (%d)" % int(grp.loc[1, "n"]))
    h2 = Line2D([], [], ls="none", marker="^", ms=3.2, mfc="white",
                mec=C_UNSUP, mew=0.55,
                label="Unsupervised (%d)" % int(grp.loc[0, "n"]))
    ax.legend(handles=[h1, h2], loc="lower right", fontsize=FS["micro"],
              frameon=False, handletextpad=0.4, borderaxespad=0.4,
              labelspacing=0.35)

    for sub, sup, col in ((ax1, 1, C_SUPER), (ax2, 0, C_UNSUP)):
        g = dens[dens.supervised == sup].sort_values("delta")
        sub.fill_between(g.delta, 0, g.density, color=col, alpha=0.42, lw=0,
                         zorder=2)
        sub.plot(g.delta, g.density, color=col, lw=0.9, zorder=3)
        sub.plot([-0.30, 0.30], [0, 0], color=col, lw=0.5, alpha=0.7, zorder=1)
        sub.axvline(0, color=C_INK, lw=0.7, zorder=4)
        sub.set_xlim(-0.30, 0.30)
        sub.set_ylim(0, 2.00)          # flattened: the ridge fills half the height
        sub.set_xticks([-0.3, -0.2, -0.1, 0, 0.1, 0.2, 0.3])
        sub.set_yticks([0, 1.0])
        sub.set_yticklabels(["0", "1"])
        for sp in ("top", "right"):
            sub.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            sub.spines[sp].set_color(C_MUTE)
        sub.tick_params(labelsize=FS["tick"], length=2, color=C_MUTE,
                        labelcolor=C_MUTE)
        sub.grid(axis="x", color=C_GRID, lw=0.35, zorder=0)
        sub.set_axisbelow(True)
    ax1.set_xticklabels([])
    ax1.tick_params(axis="x", length=0)
    ax2.set_xticklabels(["-0.3", "-0.2", "-0.1", "0", "0.1", "0.2", "0.3"])
    ax2.set_xlabel("$\\Delta$CAC = CAC, tuned model $-$ CAC, default model",
                   fontsize=FS["label"], color=C_INK, labelpad=3)
    fig.text(0.500, 0.530, "Normalized density", rotation=90,
             fontsize=FS["label"], color=C_INK, ha="center", va="center")

    hb1 = Patch(facecolor=C_SUPER, edgecolor=C_SUPER, lw=0.6, alpha=0.55,
                label="Supervised (%d)" % int(grp.loc[1, "n"]))
    hb2 = Patch(facecolor=C_UNSUP, edgecolor=C_UNSUP, lw=0.6, alpha=0.55,
                label="Unsupervised (%d)" % int(grp.loc[0, "n"]))
    ax2.legend(handles=[hb1, hb2], loc="lower right",
               bbox_to_anchor=(0.998, 0.045), fontsize=FS["micro"],
               frameon=False, handlelength=1.4, handleheight=0.7,
               handletextpad=0.45, borderaxespad=0.0, labelspacing=0.35)

    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(C_MUTE)
    ax.tick_params(labelsize=FS["tick"], length=2, color=C_MUTE,
                   labelcolor=C_MUTE)

    ax.set_title("CAC before and after tuning", loc="center",
                 fontsize=FS["title"], color=C_INK, pad=3)
    ax.set_title("a", loc="right", fontsize=FS["panel"], color=C_INK,
                 fontweight="bold", pad=3)
    ax1.set_title("CAC shift after tuning", loc="center",
                  fontsize=FS["title"], color=C_INK, pad=3)
    ax1.set_title("b", loc="right", fontsize=FS["panel"], color=C_INK,
                  fontweight="bold", pad=3)

    S.save(fig, "si-fig9")


def draw_si_fig18_retired():
    """Resolution of a single cell reading: test set versus random subsets."""
    t = D("si-fig18", "testset")
    meta = D("si-fig18", "meta").set_index("what")["value"]
    fig = S.new_fig(92.0, width="full")

    ax = fig.add_axes([0.095, 0.205, 0.360, 0.700])
    ax.set_xscale("log")
    ax.set_yscale("log")
    n = np.logspace(np.log10(t.n_test.min() * 0.8), np.log10(t.n_test.max() * 1.4), 100)
    for p, ls in ((0.75, (0, (3, 2))), (0.90, (0, (1, 1.6)))):
        ax.plot(n, np.sqrt(p * (1 - p) / n), color=C_MUTE, lw=0.7, ls=ls, zorder=1)
    ax.scatter(t.n_test, t.se_binom, s=14, color=C_ACC, lw=0, zorder=3,
               label="test set")
    ax.scatter(t.n_test, t.se_sub, s=14, marker="s", color=C_CAC, lw=0, zorder=3,
               label="random subsets")
    ax.set_xlim(60, 4e4)
    ax.set_ylim(4e-4, 8e-2)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(C_MUTE)
    ax.tick_params(labelsize=FS["tick"], length=2, color=C_MUTE,
                   labelcolor=C_MUTE)
    ax.set_xlabel("held-out samples $n$", fontsize=FS["label"], color=C_INK)
    ax.set_ylabel("standard error of one reading", fontsize=FS["label"],
                  color=C_INK)
    ax.text(0.90, 0.905, "$\\sqrt{p(1-p)/n}$\n$p$ = 0.75, 0.90", transform=ax.transAxes,
            fontsize=FS["micro"], color=C_MUTE, ha="right", va="top",
            linespacing=1.5)
    ax.legend(loc="lower left", fontsize=FS["micro"], frameon=False,
              handletextpad=0.3, borderaxespad=0.3)
    ax.text(0.02, 1.030, "a", transform=ax.transAxes, fontsize=FS["panel"],
            color=C_INK, fontweight="bold", va="top")

    ax2 = fig.add_axes([0.560, 0.205, 0.230, 0.700])
    t2 = t.sort_values("se_binom")
    for _, r in t2.iterrows():
        y = float(r.y)
        ax2.plot([1, r.se_binom / r.se_sub], [y, y], color=C_INK, lw=0.9, zorder=2)
    ax2.axvline(1, color=C_MUTE, lw=0.8, zorder=3)
    ax2.set_xscale("log")
    ax2.set_xlim(0.8, 30)
    ax2.set_ylim(-0.7, len(t2) - 0.3)
    ax2.set_yticks(t2.y.tolist())
    ax2.set_yticklabels(t2.ds_display.tolist(), fontsize=FS["micro"])
    ax2.set_xlabel("test-set SE $\\div$ subset SE", fontsize=FS["label"],
                   color=C_INK)
    for sp in ("top", "right", "left"):
        ax2.spines[sp].set_visible(False)
    ax2.spines["bottom"].set_color(C_MUTE)
    ax2.tick_params(axis="x", labelsize=FS["tick"], length=2, color=C_MUTE,
                    labelcolor=C_MUTE)
    ax2.tick_params(axis="y", length=0, pad=3)
    ax2.grid(axis="x", color=C_GRID, lw=0.35, zorder=0)
    ax2.set_axisbelow(True)
    ax2.text(0.02, 1.030, "b", transform=ax2.transAxes, fontsize=FS["panel"],
             color=C_INK, fontweight="bold", va="top")

    ax3 = fig.add_axes([0.855, 0.205, 0.110, 0.700])
    ax3.hist(t.se_binom / t.se_sub, bins=np.arange(0, 32, 2), color=C_ACC,
             alpha=0.55, lw=0)
    ax3.axvline(meta["ratio_median"], color=C_INK, lw=0.8, ls=(0, (3, 2)))
    ax3.set_xlim(0, 30)
    ax3.set_xlabel("ratio", fontsize=FS["label"], color=C_INK)
    ax3.set_ylabel("datasets", fontsize=FS["label"], color=C_INK)
    ax3.set_yticks([0, 1, 2, 3, 4])
    ax3.set_ylim(0, 4.6)
    for sp in ("top", "right"):
        ax3.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax3.spines[sp].set_color(C_MUTE)
    ax3.tick_params(labelsize=FS["tick"], length=2, color=C_MUTE,
                    labelcolor=C_MUTE)
    ax3.text(0.02, 1.030, "c", transform=ax3.transAxes, fontsize=FS["panel"],
             color=C_INK, fontweight="bold", va="top")

    fig.text(0.095, 0.020,
             "median SE: test set %.3f, subsets %.4f (ratio %.1f$\\times$); two "
             "independent readings differ beyond noise only when |$\\Delta$| > %.3f."
             % (meta["se_binom_median"], meta["se_sub_median"],
                meta["ratio_median"], meta["two_reading"]),
             fontsize=FS["micro"], color=C_MUTE, ha="left", va="bottom")
    S.save(fig, "si-fig18")


def draw_si_fig7():
    """Sonar / spambase share one method axis; split and pool intervals per row."""
    d = D("si-fig13")
    C_SPLIT, C_POOL = S.PAL["ref"], S.PAL["acc"]
    BAND = 0.139
    fig = S.new_fig(150, "full")
    axa = fig.add_axes([0.152, 0.085, 0.326, 0.760])
    axb = fig.add_axes([0.550, 0.085, 0.326, 0.760])

    arms = (("split_mean", "split_sd", 0.20, C_SPLIT, "o"),
            ("pool_mean", "pool_sd", -0.20, C_POOL, "o"))

    for ax, ds in ((axa, "sonar"), (axb, "spambase")):
        g = d[d.dataset == ds].reset_index(drop=True)
        n_sup = int(g.supervised.sum())
        for i, r in g.iterrows():
            for mu, sd, dy, col, mk in arms:
                if not (np.isfinite(r[mu]) and np.isfinite(r[sd])):
                    continue
                ax.plot([r[mu] - r[sd], r[mu] + r[sd]], [i + dy, i + dy], "-",
                        color=col, lw=1.1, solid_capstyle="butt", zorder=3)
                ax.plot([r[mu]], [i + dy], marker=mk, color=col, ms=2.4,
                        mew=0, ls="none", zorder=4)
            if np.isfinite(r.base):
                ax.plot([r.base, r.base], [i - 0.30, i + 0.30], "-",
                        color=S.C_INK, lw=0.7, zorder=5)
        ax.axvspan(-BAND, BAND, color=S.C_GREY, alpha=0.10, lw=0, zorder=1)
        ax.axvline(0.0, color=S.C_GREY, lw=0.5, ls=(0, (3, 2)), zorder=2)
        ax.axhline(n_sup - 0.5, color=S.C_GRID, lw=0.7, zorder=1)
        ax.set_ylim(len(g) - 0.5, -0.5)
        ax.grid(axis="x", color=S.C_GRID, lw=0.5, zorder=0)
        S.clean(ax)
        ax.set_yticks([])
        ax.tick_params(axis="y", length=0)
        meta = g.iloc[0]
        ax.text(0.0, 1.055, meta.title, transform=ax.transAxes, ha="left",
                va="bottom", fontsize=S.FS["title"], weight="bold", color=S.C_INK)
        ax.text(1.0, 1.055, meta.tag, transform=ax.transAxes, ha="right",
                va="bottom", fontsize=S.FS["panel"], weight="bold", color=S.C_INK)
        ax.text(0.0, 1.006, meta.subtitle, transform=ax.transAxes, ha="left",
                va="bottom", fontsize=S.FS["micro"], color=S.C_MUTE)

    g = d[d.dataset == "sonar"]
    axa.set_yticks(np.arange(len(g)))
    axa.set_yticklabels(list(g.method), fontsize=S.FS["tick"])
    for t, sup in zip(axa.get_yticklabels(), g.supervised):
        t.set_color(S.C_SUPER if sup else S.C_UNSUP)

    fig.text(0.515, 0.030,
             "CAC  (mean over k = 6, 12, 18;  B = 16 repeats)",
             ha="center", va="center", fontsize=S.FS["label"])

    xl = []
    for col in ("base",):
        xl += [v for v in d[col].values if np.isfinite(v)]
    for mu, sd in (("split_mean", "split_sd"), ("pool_mean", "pool_sd")):
        xl += list((d[mu] - d[sd]).dropna()) + list((d[mu] + d[sd]).dropna())
    lo = np.floor(min(xl) * 10) / 10 - 0.02
    hi = np.ceil(max(xl) * 10) / 10 + 0.02
    for ax in (axa, axb):
        ax.set_xlim(lo, hi)
    axa.set_xticks(np.round(np.arange(np.ceil(lo * 10) / 10, hi, 0.2), 1))

    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle
    h_base = Line2D([], [], color=S.C_INK, lw=0.7, marker="|", ms=5)
    h_sp = Line2D([], [], color=C_SPLIT, lw=1.1, marker="o", ms=2.4)
    h_po = Line2D([], [], color=C_POOL, lw=1.1, marker="o", ms=2.4)
    h_band = Rectangle((0, 0), 1, 1, fc=S.C_GREY, alpha=0.10, lw=0)
    h_sup = Line2D([], [], color=S.C_SUPER, lw=0, marker="s", ms=3.0)
    h_uns = Line2D([], [], color=S.C_UNSUP, lw=0, marker="s", ms=3.0)
    fig.legend([h_base, h_sp, h_po, h_band, h_sup, h_uns],
               ["baseline", "split (sample): \u00b1 1 SD",
                "pool (subset): \u00b1 1 SD", "|CAC| < 0.139",
                "supervised", "unsupervised"],
               loc="upper center", bbox_to_anchor=(0.50, 0.950), ncol=6,
               frameon=False, handlelength=1.5, columnspacing=1.4,
               handletextpad=0.5, fontsize=S.FS["legend"])
    S.save(fig, "si-fig13")


def draw_si_fig15():
    """22 small multiples in task blocks: CAC against FSR, two group means and the DC term."""
    d = D("si-fig4")
    order = [ds for t in S.TASKS for ds in S.DATASETS[t] if ds in set(d.dataset)]
    start_row = {"classification": 0, "regression": 2, "clustering": 3}
    slots = []
    for task in S.TASKS:
        r, c = start_row[task], 0
        for ds in [x for x in S.DATASETS[task] if x in set(d.dataset)]:
            slots.append((r, c, ds))
            c += 1
            if c == 6:
                r, c = r + 1, 0
    nrow = 4
    fig = S.new_fig(178, "full")
    axes = np.atleast_2d(fig.subplots(nrow, 6, sharex=True, sharey=True))
    fig.subplots_adjust(left=0.062, right=0.995, top=0.930, bottom=0.082,
                        wspace=0.18, hspace=0.40)

    used = set()

    for r, c, ds in slots:
        ax = axes[r, c]
        used.add((r, c))
        g = d[d.dataset == ds]
        task = g.iloc[0].task
        for m, gg in g[g.role.isin(["method_sup", "method_uns"])].groupby("series"):
            gg = gg.sort_values("fsr_pct")
            ax.plot(gg.fsr_pct, gg.cac, color=S.PAL["grey"], lw=0.35,
                    alpha=0.45, zorder=1)
        for role, colr in (("mean_sup", S.C_SUPER), ("mean_uns", S.C_UNSUP)):
            gg = g[g.role == role].sort_values("fsr_pct")
            if len(gg):
                ax.plot(gg.fsr_pct, gg.cac, color=colr, lw=1.6, zorder=3)
        ax.axhline(0.0, color=S.C_GREY, lw=0.5, ls=(0, (3, 2)), zorder=2)
        ax.set_xlim(8, 52)
        ax.set_ylim(-0.4, 1.0)
        ax.set_xticks([10, 20, 30, 40, 50])
        ax.set_yticks([-0.4, 0.0, 0.4, 0.8])
        ax.tick_params(labelsize=S.FS["micro"] - 1, length=2, pad=1.5)
        S.clean(ax, grid=None)
        ax.grid(axis="y", color="#D9D6CF", lw=0.45, zorder=0)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(True)
        ax.spines["top"].set_color(S.TASK_COLS[task])
        ax.spines["top"].set_linewidth(1.8)
        ax.set_title(g.iloc[0].display, fontsize=S.FS["micro"], pad=3.5,
                     color=S.TASK_COLS[task], loc="left")
        ax.text(0.97, 0.95, "\u03c1 = %.2f" % g.iloc[0].rho, transform=ax.transAxes,
                ha="right", va="top", fontsize=S.FS["micro"] - 1.5, color="black",
                bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.8))

    for r in range(nrow):
        for c in range(6):
            if (r, c) not in used:
                axes[r, c].axis("off")

    bottom = [max(r for r, c, _ in slots if c == j) for j in range(6)]
    for r in range(nrow - 1):
        for c in range(6):
            if (r, c) in used and r < bottom[c]:
                axes[r, c].tick_params(labelbottom=False)
    for c in range(1, 6):
        for r in range(nrow):
            if (r, c) in used:
                axes[r, c].tick_params(labelleft=False)

    fig.text(0.012, 0.49, "CAC", rotation=90, ha="center", va="center",
             fontsize=S.FS["label"])
    fig.text(0.528, 0.028, "FSR (%)", ha="center", va="center",
             fontsize=S.FS["label"])

    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    h = [Line2D([], [], color=S.C_SUPER, lw=1.6),
         Line2D([], [], color=S.C_UNSUP, lw=1.6),
         Line2D([], [], color=S.PAL["grey"], lw=0.35),
         Patch(fc=S.TASK_COLS["classification"]),
         Patch(fc=S.TASK_COLS["regression"]),
         Patch(fc=S.TASK_COLS["clustering"])]
    fig.legend(h, ["supervised mean", "unsupervised mean", "single criterion",
                   "classification", "regression", "clustering"],
               loc="upper center", bbox_to_anchor=(0.53, 0.990), ncol=6,
               frameon=False, handlelength=2.0, columnspacing=1.6,
               handletextpad=0.5, fontsize=S.FS["legend"])
    S.save(fig, "si-fig4")


DRAW_FUNCS = {
    "main-fig1": draw_main_fig1, "main-fig2": draw_main_fig2,
    "main-fig3": draw_main_fig3, "main-fig4": draw_main_fig4,
    "main-fig5": draw_main_fig5,
    "ed-fig1": draw_ed_fig1, "ed-fig2": draw_ed_fig2,
    "ed-fig3": draw_ed_fig3,
    "ed-fig4": draw_ed_fig4,
    "si-fig2": draw_si_fig1, "si-fig3": draw_si_fig2,
    "si-fig4": draw_si_fig15, "si-fig5": draw_si_fig3,
    "si-fig6": draw_si_fig4, "si-fig7": draw_si_fig5,
    "si-fig9": draw_si_fig6, "si-fig13": draw_si_fig7,
    "si-fig14": draw_si_fig8, "si-fig15": draw_si_fig9,
    "si-fig16": draw_si_fig13,
}
