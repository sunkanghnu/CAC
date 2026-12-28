# -*- coding: utf-8 -*-
"""Replot the three SI-E06 cluster-robustness figures from final summary tables.

Inputs (final_summary/*.csv, produced by the exp1-exp3 analysis pipeline):
  exp1_method_mean_cac_acc.csv, exp1_method_mean_ta_acc.csv
  exp2_method_mean_cac_acc_by_k.csv
  exp3_k_sensitivity_method_band.csv, exp3_model_tuning_acc_summary.csv

Outputs:
  final_summary/figures/fig1_scaling_sensitivity.{png,svg}
  final_summary/figures/fig2_graph_k_sensitivity.{png,svg}
  final_summary/figures/fig3_k_and_model_sensitivity.{png,svg}

Run from anywhere:
  python experiment/supplementary/SI-E06_cluster_parameter_robustness/scripts/reorganize_summary.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.legend_handler import HandlerBase

PACKAGE = Path(__file__).resolve().parents[1]
SUMMARY = PACKAGE / "final_summary"
OUT = SUMMARY / "figures"
OUT.mkdir(parents=True, exist_ok=True)

TEAL = "#136a63"
ORANGE = "#c87a22"
SLATE = "#5b6778"
BROWN = "#8c5a16"
TAN = "#c79a63"
BAND = "#e9e5dc"
GRAY = "#7f7f7f"
NULL = 0.139

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.9,
    "grid.color": "#e6e6e6",
    "grid.linewidth": 0.6,
    "legend.frameon": False,
    "svg.fonttype": "none",
    "savefig.bbox": "tight",
})


def read(name):
    return pd.read_csv(SUMMARY / name)


def panel_letter(ax, letter, x=1.0, y=1.02):
    ax.text(x, y, letter, transform=ax.transAxes, ha="right", va="bottom",
            fontsize=11, fontweight="bold", color="#222222")


def save(fig, stem):
    png = OUT / f"{stem}.png"
    fig.savefig(png, dpi=300)
    fig.savefig(OUT / f"{stem}.svg")
    plt.close(fig)
    target = {"fig1_scaling_sensitivity": 2126,
              "fig2_graph_k_sensitivity": 1016,
              "fig3_k_and_model_sensitivity": 2126}[stem]
    from PIL import Image
    im = Image.open(png)
    if im.width != target:
        h = int(round(im.height * target / im.width))
        im.resize((target, h), Image.LANCZOS).save(png, dpi=(300, 300))
    print(f"wrote {stem}.png/.svg ({target} px wide)")


def fig1():
    cac = read("exp1_method_mean_cac_acc.csv")
    ta = read("exp1_method_mean_ta_acc.csv")
    order = list(cac["method_id"])
    ta = ta.set_index("method_id").loc[order].reset_index()
    x = np.arange(len(order))
    labels = [m.replace(" ", "\n", 1) if len(m) > 13 else m for m in cac["method"]]

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 6.6), facecolor="white")
    ax = axes[0]
    ax.axhspan(-NULL, NULL, color=BAND, lw=0, zorder=0)
    ax.axhline(0, color=GRAY, lw=0.8, zorder=1)
    ax.plot(x, cac["zscore_mean_cac_acc"], "o", color=TEAL, ms=5.2, zorder=3,
            label="z-score (main text)")
    ax.plot(x, cac["raw_mean_cac_acc"], "s", color=ORANGE, ms=5.2, zorder=3, label="raw")
    ax.plot(x, cac["minmax_mean_cac_acc"], "^", color=SLATE, ms=5.8, zorder=3,
            label="min-max")
    ax.set_ylim(-0.3, 0.3)
    ax.set_yticks(np.arange(-0.3, 0.31, 0.1))
    ax.set_ylabel("Mean CAC")
    ax.set_title("Scaling sensitivity of CAC", pad=10)
    panel_letter(ax, "a")

    ax = axes[1]
    ax.plot(x, ta["zscore_mean_ta_acc"], "o", color=TEAL, ms=5.2)
    ax.plot(x, ta["raw_mean_ta_acc"], "s", color=ORANGE, ms=5.2)
    ax.plot(x, ta["minmax_mean_ta_acc"], "^", color=SLATE, ms=5.8)
    ax.set_ylim(0.4, 0.9)
    ax.set_yticks(np.arange(0.4, 0.91, 0.1))
    ax.set_ylabel("Mean TA")
    ax.set_title("Scaling sensitivity of TA", pad=10)
    panel_letter(ax, "b")

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=55, ha="right", rotation_mode="anchor")
        ax.set_xlim(-0.6, len(order) - 0.4)
        ax.grid(axis="y", zorder=0)
        ax.set_axisbelow(True)

    handles = [
        Line2D([], [], marker="o", ls="", color=TEAL, ms=6, label="z-score (main text)"),
        Line2D([], [], marker="s", ls="", color=ORANGE, ms=6, label="raw"),
        Line2D([], [], marker="^", ls="", color=SLATE, ms=6, label="min-max"),
        Patch(facecolor=BAND, edgecolor="none", label="Null band |CAC| < 0.139"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.012),
               columnspacing=1.6, handletextpad=0.5)
    fig.subplots_adjust(left=0.07, right=0.985, top=0.92, bottom=0.21, wspace=0.22)
    save(fig, "fig1_scaling_sensitivity")


def fig2():
    df = read("exp2_method_mean_cac_acc_by_k.csv")
    kvals = [3, 5, 10, 20, 30]
    x = np.arange(len(kvals))
    style = {
        "laplacian_score": ("Lap Score", TEAL, "o"),
        "spectrum": ("SPECtrum", ORANGE, "s"),
        "mcfs": ("MCFS", SLATE, "^"),
        "ndfs": ("NDFS", BROWN, "D"),
    }
    fig, ax = plt.subplots(figsize=(6.8, 6.4), facecolor="white")
    ax.axhspan(-NULL, NULL, color=BAND, lw=0, zorder=0)
    ax.axhline(0, color=GRAY, lw=0.8, zorder=1)
    ax.axvline(1, color=GRAY, ls="--", lw=1.0, zorder=1)
    ax.text(1.05, 0.178, "default setting k = 5", color="#666666", fontsize=9,
            va="top", ha="left")
    for mid, (label, color, marker) in style.items():
        row = df[df["method_id"] == mid]
        if row.empty:
            continue
        y = [float(row.iloc[0][str(k)]) for k in kvals]
        ax.plot(x, y, marker=marker, color=color, lw=1.7, ms=6.2, label=label, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels([str(k) for k in kvals])
    ax.set_xlim(-0.5, len(kvals) - 0.5)
    ax.set_ylim(-0.2, 0.2)
    ax.set_yticks(np.arange(-0.2, 0.21, 0.1))
    ax.set_xlabel("Neighbourhood size k")
    ax.set_ylabel("Mean CAC")
    ax.set_title("Neighbourhood size k sensitivity", pad=10)
    ax.grid(axis="y", zorder=0)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.24), ncol=4,
              columnspacing=1.4, handlelength=2.2, handletextpad=0.5)
    fig.subplots_adjust(left=0.16, right=0.97, top=0.90, bottom=0.22)
    save(fig, "fig2_graph_k_sensitivity")


def delta_label(offset):
    off = int(round(float(offset)))
    return r"$K_{\mathrm{true}} + %d$" % off if off >= 0 else r"$K_{\mathrm{true}} - %d$" % abs(off)


class _CappedRangeHandle:
    def __init__(self, label):
        self.label = label

    def get_label(self):
        return self.label


class _CappedRangeHandler(HandlerBase):
    """Legend symbol for a capped error-bar range: vertical bar with end caps."""
    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height,
                       fontsize, trans):
        xc = xdescent + width * 0.50
        y0, y1 = ydescent + height * 0.08, ydescent + height * 0.92
        cap = width * 0.28
        return [
            Line2D([xc, xc], [y0, y1], color=TAN, lw=1.6, transform=trans),
            Line2D([xc - cap, xc + cap], [y0, y0], color=TAN, lw=1.6, transform=trans),
            Line2D([xc - cap, xc + cap], [y1, y1], color=TAN, lw=1.6, transform=trans),
        ]


def fig3():
    band = read("exp3_k_sensitivity_method_band.csv")
    models = read("exp3_model_tuning_acc_summary.csv")

    # Align the left edge of both plotting axes; the wrapped panel-b tick
    # labels fit in the shared left gutter.
    LEFT, RIGHT = 0.130, 0.985
    fig = plt.figure(figsize=(10.6, 10.4), facecolor="white")
    ax = fig.add_axes([LEFT, 0.620, RIGHT - LEFT, 0.325])
    ax2 = fig.add_axes([LEFT, 0.145, RIGHT - LEFT, 0.295])

    x = np.arange(len(band))
    ax.axhspan(-NULL, NULL, color=BAND, lw=0, zorder=0)
    ax.axhline(0, color=GRAY, lw=0.8, zorder=1)
    y = band["K_true_mean_cac_acc"].values
    lo = band["band_low"].values
    hi = band["band_high"].values
    ax.vlines(x, lo, hi, color=TAN, lw=1.6, zorder=2)
    ax.hlines(lo, x - 0.13, x + 0.13, color=TAN, lw=1.6, zorder=2)
    ax.hlines(hi, x - 0.13, x + 0.13, color=TAN, lw=1.6, zorder=2)
    ax.plot(x, y, "o", color=TEAL, ms=4.6, zorder=3)

    for i, (_, row) in enumerate(band.iterrows()):
        ax.text(i, hi[i] + 0.006, delta_label(row["max_offset_delta"]),
                ha="center", va="bottom", fontsize=7.7, color=BROWN)
        ax.text(i, lo[i] - 0.006, delta_label(row["min_offset_delta"]),
                ha="center", va="top", fontsize=7.7, color=BROWN)

    ax.set_xticks(x)
    ax.set_xticklabels(band["method"], rotation=55, ha="right", rotation_mode="anchor")
    ax.set_xlim(-0.65, len(band) - 0.35)
    ax.set_ylim(-0.255, 0.245)
    ax.set_yticks(np.arange(-0.2, 0.21, 0.1))
    ax.set_ylabel("Mean CAC")
    ax.set_title("Number of clusters K sensitivity", pad=8)
    panel_letter(ax, "a")
    ax.grid(axis="y", zorder=0)
    ax.set_axisbelow(True)
    handles = [
        Line2D([], [], marker="o", ls="", color=TEAL, ms=6, label="K$_{true}$ mean (5 datasets)"),
        _CappedRangeHandle("Paired ΔCAC range (K$_{true}$ ± 1, ± 2)"),
        Patch(facecolor=BAND, edgecolor="none", label="Null band |CAC| < 0.139"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.335),
              ncol=3, columnspacing=1.5, handletextpad=0.5,
              handlelength=1.7, handleheight=1.5,
              handler_map={_CappedRangeHandle: _CappedRangeHandler()})

    mname = {"KMS": "K-means", "AGC": "Agglomerative", "SPC": "Spectral",
             "DBC": "HDBSCAN", "BIR": "Birch"}
    label_map = {
        ("KMS", "n_init = 50"): "K-means ·\nn_init = 50",
        ("KMS", "silhouette-selected K"): "K-means ·\nsilhouette-selected K",
        ("AGC", "linkage = average"): "Agglomerative ·\nlinkage = average",
        ("SPC", "n_neighbors = 20"): "Spectral ·\nn_neighbors = 20",
        ("DBC", "min_cluster_size & min_samples × 2"):
            "HDBSCAN ·\nmin_cluster_size &\nmin_samples × 2",
        ("BIR", "threshold = 0.2"): "Birch ·\nthreshold = 0.2",
        ("BIR", "threshold = 0.8"): "Birch ·\nthreshold = 0.8",
    }

    rows = list(models.iterrows())[::-1]
    yy = np.arange(len(rows))
    ax2.axvspan(-NULL, NULL, color=BAND, lw=0, zorder=0)
    ax2.axvline(0, color=GRAY, lw=0.8, zorder=1)
    for v in (-NULL, NULL):
        ax2.axvline(v, color=GRAY, lw=0.9, ls="--", zorder=1)
    labels = []
    for j, (_, row) in enumerate(rows):
        b = row["baseline_mean_cac_acc"]
        t = row["tuned_mean_cac_acc"]
        ax2.plot([b, t], [j, j], color="#9aa3a8", lw=1.4, zorder=2)
        ax2.plot(b, j, "o", mfc="white", mec=GRAY, mew=1.2, ms=6.0, zorder=3)
        ax2.plot(t, j, "o", color=TEAL, mec="white", mew=0.7, ms=6.2, zorder=4)
        ax2.text(max(b, t) + 0.007, j, f"{row['delta_cac_acc']:+.4f}", va="center",
                 ha="left", fontsize=8.5, color="#111111")
        key = (row["model"], row["perturbation"])
        labels.append(label_map.get(key, f"{mname.get(row['model'], row['model'])} ·\n{row['perturbation']}"))
    ax2.set_yticks(yy)
    ax2.set_yticklabels(labels, fontsize=9.0, linespacing=1.02)
    ax2.tick_params(axis="y", length=0, pad=5)
    ax.tick_params(axis="y", pad=5)
    ax2.set_ylim(-0.65, len(rows) - 0.35)
    ax2.set_xlim(-0.2, 0.2)
    ax2.set_xticks([-0.2, -0.1, 0.0, 0.1, 0.2])
    ax2.set_xlabel("Mean CAC (baseline → tuned)")
    ax2.set_title("Clustering model perturbations", pad=8)
    panel_letter(ax2, "b")
    ax2.grid(axis="x", zorder=0)
    ax2.set_axisbelow(True)
    handles2 = [
        Line2D([], [], marker="o", ls="", mfc="white", mec=GRAY, mew=1.2, ms=6,
               label="Baseline"),
        Line2D([], [], marker="o", ls="", color=TEAL, ms=6, label="Tuned"),
        Patch(facecolor=BAND, edgecolor="none", label="Null band |CAC| < 0.139"),
    ]
    ax2.legend(handles=handles2, loc="upper center", bbox_to_anchor=(0.5, -0.145),
               ncol=3, columnspacing=1.5, handletextpad=0.5)
    save(fig, "fig3_k_and_model_sensitivity")


if __name__ == "__main__":
    fig1()
    fig2()
    fig3()