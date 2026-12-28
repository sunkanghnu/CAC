# -*- coding: utf-8 -*-
"""Shared plotting contract for final_assets (NMI manuscript).

Single configuration point for geometry, typography, colour semantics and
method / dataset ordering.  Nothing in this module reads result data.

Design rules (from the figure/table planning document):
  * TWO canvas formats (2026-11-15): A4-portrait full width 180 mm and
    two-column half width 86 mm.  A figure is drawn AT its final width so
    the physical point size is never silently rescaled.  format.csv records
    which item uses which format; build.py --verify checks the PNG width.
  * no bbox_inches='tight' (it silently changes the effective point size);
  * type 5-7 pt: panel 7, label 6.5, tick 6, legend 6.5, micro 5.5;
  * one colour family per panel: SUPER/UNSUP for groups, CAC/ACC for measures;
  * TASK_COLS is a separate, orthogonal palette used ONLY where the task
    itself is the encoded variable (main-fig4 phase plane, merged ED matrices);
  * method order = production plot_style.METHOD_ORDER;
  * dataset order = Table 1.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle, Polygon
from scipy.stats import gaussian_kde

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.dirname(HERE)
EXP = os.path.dirname(PAPER)
PROJ = os.path.dirname(EXP)

RES = os.path.join(EXP, "results")
PAPER_MAIN = os.path.join(PAPER, "main")
PAPER_SUPP = os.path.join(PAPER, "supplementary")
SCRATCH = os.path.join(PROJ, "_scratch_20261111", "nmi_review")
SI = os.path.join(EXP, "supplementary")
SI_E01 = os.path.join(SI, "SI-E01_geometric_separability")
SI_E02 = os.path.join(SI, "SI-E02_statistical_comparison")
SI_E03 = os.path.join(SI, "SI-E03_simulated_validation")
SI_E04 = os.path.join(SI, "SI-E04_stability_across_conditions")
SI_E05 = os.path.join(SI, "SI-E05_protocol_robustness")
SI_E06 = os.path.join(SI, "SI-E06_cluster_parameter_robustness")
SI_E07 = os.path.join(SI, "SI-E07_resampling_stability")
SI_E08 = os.path.join(SI, "SI-E08_permutation_null")
SI_E09 = os.path.join(SI, "SI-E09_variance_decomposition")
SI_E10 = os.path.join(SI, "SI-E10_hyperparameter_guidance")
SI_E11 = os.path.join(SI, "SI-E11_wrapper_embedded")
SI_E12 = os.path.join(SI, "SI-E12_null_band_calibration")
CORR = os.path.join(SI_E04, "within_dk_corr")
CMIM = os.path.join(SI_E10, "results", "cmim_bins")

FIGDIR = os.environ.get("FIG_OUT", os.path.join(HERE, "figures"))
TABLEDIR = os.environ.get("FIG_OUT", os.path.join(HERE, "tables"))
DATADIR = os.environ.get("FIG_DATA", os.path.join(HERE, "data"))
for _d in (FIGDIR, TABLEDIR, DATADIR):
    os.makedirs(_d, exist_ok=True)

sys.path.insert(0, os.path.join(EXP, "analysis"))
from plot_style import (  # noqa: E402
    C_SUPER, C_UNSUP, C_ACC, C_CAC, C_GREY, C_RAND,
    METHOD_ORDER, ORDER_ALIAS, ID2DISP, SUPER_CLS, SUPER_REG,
    method_rank, ordered_present, canon,
)
from common import k_levels, task_of  # noqa: E402

# ---------------------------------------------------------------------------
# colour scheme (palette.py).  FIG_PALETTE selects one of the three schemes;
# every semantic role below is re-bound here, so the drawers never hard-code.
# ---------------------------------------------------------------------------
import palette as _pal  # noqa: E402

PALETTE_NAME = os.environ.get("FIG_PALETTE", _pal.DEFAULT)
PAL = _pal.scheme(PALETTE_NAME)
C_SUPER = PAL["super"]
C_UNSUP = PAL["unsup"]
C_CAC = PAL["cac"]
C_ACC = PAL["acc"]
C_REF = PAL["ref"]
C_GREY = PAL["grey"]
C_RAND = PAL["ink"]
CMAP_CAC = _pal.build_cmap(PAL["cmap_cac"], "cac_seq_" + PALETTE_NAME)
CMAP_DIV = _pal.build_cmap(PAL["cmap_div"], "cac_div_" + PALETTE_NAME)


def tint(colour, k=0.45):
    """Blend a hex colour towards white by k (0 = unchanged, 1 = white)."""
    h = colour.lstrip("#")
    rgb = [int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]
    mix = [c + (1.0 - c) * float(k) for c in rgb]
    return "#%02X%02X%02X" % tuple(int(round(c * 255)) for c in mix)


C_CAC_LT = tint(C_CAC, 0.42)
C_ACC_LT = tint(C_ACC, 0.42)


def text_on(colour, thresh=0.42):
    """'white' or 'ink' for a label printed on the given fill colour."""
    return "white" if _pal.luminance(colour) < thresh else "ink"


def cmap_of(name):
    """Resolve a token written by prep ('cac_seq' / 'cac_div') or a real name."""
    if name in ("cac_seq", "cac_cac", "cac"):
        return CMAP_CAC
    if name in ("cac_div", "div"):
        return CMAP_DIV
    return name

# ---------------------------------------------------------------------------
# geometry / typography
# ---------------------------------------------------------------------------
# A4 portrait (210 mm) with 15 mm margins -> 180 mm text block.  An 8 mm
# gutter splits it into two 86 mm columns.  These are PHYSICAL widths: the
# figure is rendered at exactly this size, never stretched afterwards.
WIDTHS = {"full": 180.0, "half": 86.0}
W_MM = WIDTHS["full"]          # backward-compatible default
DPI = 300
IN = 25.4

FS = dict(panel=7.0, title=7.0, label=6.5, tick=6.0,
          annot=6.0, legend=6.5, micro=5.5)
C_INK = PAL["ink"]
C_MUTE = PAL["mute"]
C_GRID = PAL["grid"]
C_BG = "#FFFFFF"
WHITE_BOX = dict(facecolor="white", edgecolor="none", alpha=0.88, pad=0.8)


def fig_width(width):
    """Resolve a format key ('full' / 'half') or an explicit mm value."""
    return WIDTHS[width] if isinstance(width, str) else float(width)


def width_px(width):
    """Expected PNG width in pixels at 300 dpi."""
    return int(round(fig_width(width) / IN * DPI))


# ---------------------------------------------------------------------------
# categorical palette, reserved for the 8-factor variance decomposition
# ---------------------------------------------------------------------------
FCOLS = list(PAL["factor"])
FCODES = ["C", "D", "R", "M", "C x D", "C x R", "C x M", "Higher order"]
FLABS = ["Criterion (C)", "Dataset (D)", "FSR (R)", "Model (M)",
         "C x D", "C x R", "C x M", "Higher order"]

TASKS = ["classification", "regression", "clustering"]
TNAMES = ["Classification", "Regression", "Clustering"]
TSHORT = ["Cls", "Reg", "Clu"]
METRICS = [("MC", "Across models"), ("RC", "Across FSR levels"),
           ("DC", "Across datasets")]

# Task palette (Paul Tol muted qualitative set), deliberately disjoint from
# the SUPER blue / UNSUP orange / CAC green / ACC vermillion semantic colours.
# Used only where TASK is the encoded variable: main-fig4 trajectories and the
# merged ED matrix task-region bands.  Tints are for region annotation bands.
TASK_COLS = dict(zip(TASKS, PAL["task"]))
TASK_TINTS = dict(zip(TASKS, PAL["tints"]))
# dev hook: FIG_TASK="#cls,#reg,#clu" overrides the task triad without editing
# palette.py (used to compare candidate triads on the same figure).
if os.environ.get("FIG_TASK"):
    _tri = [c.strip() for c in os.environ["FIG_TASK"].split(",")][:3]
    TASK_COLS = dict(zip(TASKS, _tri))
    TASK_TINTS = {t: tint(c, 0.86) for t, c in zip(TASKS, _tri)}
TASK_COLS_LIST = [TASK_COLS[t] for t in TASKS]


# Table 1 order (classification 11 incl. Ovarian Cancer and the synthetic set,
# clustering 6, regression 7 = 24 datasets).
CLS_DS = ["heart_disease", "sonar", "spambase", "student_success",
          "creditcard", "tox_171", "prostate", "gisette", "ovarian",
          "newsgroups20_tfidf", "syn_cls"]
REG_DS = ["automobile", "communities_crime", "wine_quality", "water_quality",
          "traffic", "riboflavin", "syn_reg"]
CLU_DS = ["bankruptcy", "obesity", "parkinsons", "ionosphere", "yeast", "coil20"]
DATASETS = {"classification": CLS_DS, "regression": REG_DS, "clustering": CLU_DS}
ALL_DS = CLS_DS + CLU_DS + REG_DS

DS_DISPLAY = {
    "heart_disease": "Heart Disease", "sonar": "Sonar", "spambase": "Spambase",
    "student_success": "Student Success", "creditcard": "Creditcard",
    "tox_171": "TOX 171", "prostate": "Prostate", "gisette": "Gisette",
    "ovarian": "Ovarian Cancer", "newsgroups20_tfidf": "20 Newsgroups",
    "syn_cls": "Synthetic Cls",
    "automobile": "Automobile", "communities_crime": "Communities Crime",
    "wine_quality": "Wine Quality", "water_quality": "Water Quality",
    "traffic": "Traffic", "riboflavin": "Riboflavin", "syn_reg": "Synthetic Reg",
    "bankruptcy": "Bankruptcy", "obesity": "Obesity", "parkinsons": "Parkinsons",
    "ionosphere": "Ionosphere", "yeast": "Yeast", "coil20": "COIL20",
}


def sup_set(task):
    return {"classification": SUPER_CLS, "regression": SUPER_REG,
            "clustering": set()}[task]


def order_methods(names):
    return sorted(set(names), key=method_rank)


# ---------------------------------------------------------------------------
# matplotlib helpers
# ---------------------------------------------------------------------------
def init():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": FS["label"],
        "axes.labelsize": FS["label"],
        "axes.titlesize": FS["title"],
        "xtick.labelsize": FS["tick"],
        "ytick.labelsize": FS["tick"],
        "legend.fontsize": FS["legend"],
        "axes.linewidth": 0.6,
        "axes.edgecolor": "#666666",
        "axes.titleweight": "bold",
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 2.2,
        "ytick.major.size": 2.2,
        "svg.fonttype": "none",
        "figure.dpi": DPI,
        "savefig.dpi": DPI,
    })


def new_fig(h_mm, width="full"):
    """Create a figure AT its final physical size.

    width : 'full' (180 mm, A4 full text block) | 'half' (86 mm, one column)
            | an explicit width in millimetres.
    """
    return plt.figure(figsize=(fig_width(width) / IN, h_mm / IN), dpi=DPI,
                      facecolor=C_BG)


def normalize(fig):
    """Enforce one typographic scale and one line-weight scale on a finished figure.

    Roles (A17 sweep): tick labels 6.0 pt, axis labels 6.5, titles 7.0, legend
    6.5, annotations / micro text 5.5, panel letters 7.0.  Any size outside the
    token set is snapped to the nearest token, so a figure cannot drift even if
    an individual call hard-codes a number.  Line weights: spines 0.6, data
    lines and fits snap to 0.7 / 0.9 / 1.1 / 1.35.  Axis limits and tick
    locations are never touched.
    """
    from matplotlib.lines import Line2D
    from matplotlib.text import Text

    tok = sorted(FS[k] for k in ("micro", "tick", "label", "title"))
    wok = (0.5, 0.6, 0.7, 0.9, 1.1, 1.35)

    def snap(v, grid):
        return min(grid, key=lambda t: abs(t - float(v)))

    for ax in fig.axes:
        for lab in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
            lab.set_fontsize(FS["tick"])
        if ax.get_xlabel():
            ax.xaxis.label.set_fontsize(FS["label"])
        if ax.get_ylabel():
            ax.yaxis.label.set_fontsize(FS["label"])
        if ax.get_title():
            ax.title.set_fontsize(FS["title"])
        lg = ax.get_legend()
        if lg is not None:
            for t in lg.get_texts():
                t.set_fontsize(FS["legend"])
        for side in ("left", "bottom", "top", "right"):
            ax.spines[side].set_linewidth(0.6)

    for t in fig.findobj(Text):
        fs = t.get_fontsize()
        if fs and abs(float(fs) - snap(fs, tok)) > 1e-9:
            t.set_fontsize(snap(fs, tok))

    for ln in fig.findobj(Line2D):
        lw = ln.get_linewidth()
        if lw and float(lw) > 0 and abs(float(lw) - snap(lw, wok)) > 1e-9:
            ln.set_linewidth(snap(lw, wok))


def save(fig, item_id):
    """PNG + editable SVG; canvas size is whatever new_fig() was given."""
    normalize(fig)
    png = os.path.join(FIGDIR, item_id + ".png")
    svg = os.path.join(FIGDIR, item_id + ".svg")
    fig.savefig(png, dpi=DPI, facecolor=C_BG)
    fig.savefig(svg, facecolor=C_BG)
    plt.close(fig)
    print("  -> %s.png / .svg" % item_id, flush=True)
    return [png, svg]


def panel(ax, ch, dx=0.015, dy=0.985):
    """Panel tag. Convention paper-wide: bold lowercase letter, NO parentheses
    (e.g. 'a'). Parenthesised input is normalised away so callers cannot drift."""
    ch = str(ch).strip().strip("()[]")
    ax.text(dx, dy, ch, transform=ax.transAxes, ha="left", va="top",
            fontsize=FS["panel"], weight="bold", color=C_INK, zorder=20)


def panel_title(ax, ch, pad=3.0):
    """Panel tag on the title line: right edge, same baseline as ax.set_title."""
    ch = str(ch).strip().strip("()[]")
    ax.annotate(ch, xy=(1.0, 1.0), xycoords="axes fraction",
                xytext=(0, pad), textcoords="offset points",
                ha="right", va="baseline", fontsize=FS["panel"],
                weight="bold", color=C_INK, zorder=20)


def clean(ax, grid=None, left=True, bottom=True):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(left)
    ax.spines["bottom"].set_visible(bottom)
    ax.tick_params(length=2.0, width=0.5, color="#777777")
    if grid:
        ax.grid(axis=grid, color=C_GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)


def ribbon(ax, a0, a1, b0, b1, color, x0=0.09, x1=0.91, alpha=0.34):
    """Pre-computed alluvial ribbon; all four vertical edges come from the data CSV."""
    t = np.linspace(0, 1, 80)
    s = t * t * (3 - 2 * t)
    xx = x0 + (x1 - x0) * t
    lo = a0 + (b0 - a0) * s
    hi = a1 + (b1 - a1) * s
    verts = np.vstack([np.column_stack([xx, lo]),
                       np.column_stack([xx[::-1], hi[::-1]])])
    ax.add_patch(Polygon(verts, closed=True, facecolor=color,
                         edgecolor="none", alpha=alpha, zorder=1))
