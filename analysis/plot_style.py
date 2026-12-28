# -*- coding: utf-8 -*-
"""Unified plotting style configuration for all paper figures (main + supplementary).

All typography, colour palette, sizing and output settings are centralised here.
Every figure script should `from plot_style import *` so the figures stay consistent.
"""
import os
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# paths
# ---------------------------------------------------------------------------
EXP = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if EXP not in sys.path:                      # keep fseval and other experiment packages importable (this script is in analysis/)
    sys.path.insert(0, EXP)
RES = os.path.join(EXP, "results")
CACHE = os.path.join(EXP, "cache")
FIGDIR = os.path.join(EXP, "figures")          # archive/alternative figures (final figures archived under paper/)
MAIN_DIR = os.path.join(EXP, "paper", "main")  # main-text figures/tables
SUPPDIR = os.path.join(EXP, "paper", "supplementary")  # supplementary figures/tables
TEMP = os.path.join(EXP, "temp")

# ---------------------------------------------------------------------------
# layout: journal column widths (mm -> inch)  — figures MUST use these
# ---------------------------------------------------------------------------
MM = 1.0 / 25.4
COL1 = 85 * MM        # single column  85 mm = 3.35 in
COL2 = 180 * MM       # double column 180 mm = 7.09 in
COL1_H = 85 * MM      # square single-column panel
ROW_H = 55 * MM       # typical height of one row in a multi-row figure

# ---------------------------------------------------------------------------
# typography  (central configuration: change here, all figures follow)
# ---------------------------------------------------------------------------
FONT_FAMILY = "Arial"          # main text font; falls back to Helvetica/DejaVu Sans
TITLE_FS = 10.5                # subplot / panel titles
SUPTITLE_FS = 11.5             # figure-level suptitle
LABEL_FS = 9.0                 # axis labels
TICK_FS = 8.0                  # tick labels (min 8pt, journal requirement)
LEGEND_FS = 8.0                # legend text (min 8pt)
ANNOT_FS = 8.0                 # in-figure annotations (min 8pt)
DPI_PNG = 300                  # raster preview resolution

# ---------------------------------------------------------------------------
# Okabe-Ito colour-blind-safe palette
# ---------------------------------------------------------------------------
C_SUPER = "#0072B2"    # supervised (blue)
C_UNSUP = "#E69F00"    # unsupervised (orange)
C_ACC   = "#D55E00"    # task accuracy (vermillion)
C_CAC   = "#009E73"    # CAC (bluish green, used when contrasting CAC vs ACC)
C_RAND  = "#111111"    # random baseline
C_GREY  = "#8C8C8C"    # neutral

# variance-decomposition gradient: main effects (deep) -> residual (light)
VD_COLORS = ["#1F4E79", "#2E9E6B", "#F0A202", "#8E44AD", "#CCCCCC"]
VD_LABELS = ["Algorithm", "Dataset", "FSR", "Model", "Residual"]
VD_CODES = ["A", "D", "F", "Mo", "R"]
VD_FULLNAMES = ["Algorithm", "Dataset", "FSR", "Model", "Residual"]
VD_LEGEND = ["Algorithm (A)", "Dataset (D)", "FSR (F)", "Model (Mo)", "Residual (R)"]

# ---------------------------------------------------------------------------
# fixed method order shared by every figure (supervised block first, then
# unsupervised); panels keep this order per task, filtered to present methods
#
# Scope (as in the text): ReliefF and RReliefF are variants of one method for cls/reg;
# they share one slot, so the framework has 30 unique methods (14 sup + 16 unsup).
# A regression "RReliefF" maps to the ReliefF slot (order/colour) via ORDER_ALIAS.
# ---------------------------------------------------------------------------
METHOD_ORDER = [
    # supervised (14; ReliefF slot also ranks RReliefF for regression panels)
    "ANOVA F", "ReliefF", "Info Gain", "mRMR", "ERFS", "CMIM", "DISR", "FCBF",
    "dCor", "BAHSIC", "SIS", "HITON-PC", "HSIC-Lasso", "CART Impurity",
    # unsupervised (16)
    "Variance", "Lap Score", "SPECtrum", "NDFS", "MCFS", "RSPCA", "Sim Entropy",
    "Rep Entropy", "Mutual Corre", "MICI", "MDCM", "Linear Depend", "MPMR",
    "FS-MWK++", "Concrete AE", "Inf-FS",
]
# display-name alias: regression RReliefF shares the ReliefF order/colour slot
ORDER_ALIAS = {"RReliefF": "ReliefF",
               # legacy spelling in older result tables / caches
               "MRMR": "mRMR"}


def method_rank(name):
    """Fixed method-order index (RReliefF -> ReliefF slot); unknown methods go last."""
    key = ORDER_ALIAS.get(name, name)
    try:
        return METHOD_ORDER.index(key)
    except ValueError:
        return len(METHOD_ORDER)


def ordered_present(names):
    """Sort present (display-name) methods by fixed order for each panel."""
    return sorted(set(names), key=method_rank)

# method grouping: classification 14 supervised (ReliefF, no RReliefF);
# regression 14 supervised (RReliefF, no ReliefF); both include CART Impurity.
SUPER_CLS = {"ANOVA F", "ReliefF", "Info Gain", "mRMR", "ERFS", "CMIM", "DISR", "FCBF",
             "dCor", "BAHSIC", "SIS", "HITON-PC", "HSIC-Lasso", "CART Impurity"}   # 14
SUPER_REG = {"ANOVA F", "Info Gain", "mRMR", "ERFS", "CMIM", "DISR", "FCBF",
             "dCor", "BAHSIC", "SIS", "HITON-PC", "HSIC-Lasso", "RReliefF",
             "CART Impurity"}                                                      # 14
SUPER_CLU = set()

ID2DISP = {"variance": "Variance", "sim_entropy": "Sim Entropy", "rep_entropy": "Rep Entropy",
           "laplacian_score": "Lap Score", "spectrum": "SPECtrum", "mutual_correlation": "Mutual Corre",
           "mici": "MICI", "mdcm": "MDCM", "linear_dependency": "Linear Depend", "mpmr": "MPMR",
           "mcfs": "MCFS", "rspca": "RSPCA", "anova_f": "ANOVA F", "relieff": "ReliefF",
           "information_gain": "Info Gain", "mrmr": "mRMR", "MRMR": "mRMR", "erfs": "ERFS", "cmim": "CMIM",
           "disr": "DISR", "fcbf": "FCBF", "dcor": "dCor", "bahsic": "BAHSIC", "ndfs": "NDFS",
           "inf_fs": "Inf-FS", "sis": "SIS", "hiton_pc": "HITON-PC", "fsmwk": "FS-MWK++",
           "rrelieff": "RReliefF", "hsiclasso": "HSIC-Lasso", "concrete_ae": "Concrete AE",
           "cart": "CART Impurity"}


def canon(name):
    """Canonical display name for a method id or legacy label (e.g. 'MRMR' -> 'mRMR')."""
    return ID2DISP.get(name, name)


def super_set(task):
    return {"classification": SUPER_CLS, "regression": SUPER_REG,
            "clustering": SUPER_CLU}[task]


def init_rc():
    """Global matplotlib rcParams applied once before any figure is created."""
    plt.rcParams.update({
        "font.family": FONT_FAMILY,
        "font.sans-serif": [FONT_FAMILY, "Helvetica", "DejaVu Sans"],
        "font.size": LABEL_FS,
        "axes.titlesize": TITLE_FS,
        "axes.labelsize": LABEL_FS,
        "xtick.labelsize": TICK_FS,
        "ytick.labelsize": TICK_FS,
        "legend.fontsize": LEGEND_FS,
        "axes.linewidth": 0.6,
        "axes.edgecolor": "#444444",
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "axes.titleweight": "bold",
        "svg.fonttype": "none",          # keep text as editable text in SVG
    })


def apply_ax(ax, grid="y", despine=True):
    """Consistent axis styling: thin spines, outward ticks, light grid, top/right off."""
    if despine:
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    if grid:
        ax.grid(axis=grid, color="#D9D9D9", lw=0.5, alpha=0.65, zorder=0)
    ax.tick_params(length=2.5, color="#444444")
    ax.set_axisbelow(True)


def save_fig(fig, name, subdir=FIGDIR, png_dpi=None, tight=True, check_width=False):
    """Save as vector SVG + raster PNG preview (single entry point).

    tight=True keeps the historical behaviour (bbox_inches="tight"), which lets
    the output size float with content.  New figures that must match a journal
    column width should pass tight=False and build with `figsize=(COL1|COL2, h)`;
    with check_width=True the actual saved width is asserted against the column
    widths so a layout mismatch fails loudly instead of being discovered at
    typesetting time.
    """
    os.makedirs(subdir, exist_ok=True)
    png_dpi = png_dpi or DPI_PNG
    p_svg = os.path.join(subdir, name + ".svg")
    p_png = os.path.join(subdir, name + ".png")
    bbox = "tight" if tight else None
    fig.savefig(p_svg, format="svg", bbox_inches=bbox, facecolor="white")
    fig.savefig(p_png, format="png", dpi=png_dpi, bbox_inches=bbox, facecolor="white")
    if check_width:
        w_in = fig.get_size_inches()[0]
        ok1 = abs(w_in - COL1) <= 2 * MM
        ok2 = abs(w_in - COL2) <= 2 * MM
        if not (ok1 or ok2):
            raise ValueError(
                "%s: width %.2f in neither single (%.2f) nor double (%.2f) column"
                % (name, w_in, COL1, COL2))
    plt.close(fig)
    print("saved", p_svg)
    return p_svg
