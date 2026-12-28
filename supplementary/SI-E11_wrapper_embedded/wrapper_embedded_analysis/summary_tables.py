"""Stage 5: SI table, aggregate tables and the two-task figure."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, THIS_DIR)

import wrapper_embedded_lib as L

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


def _style():
    plt.rcParams.update({
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.0, "ytick.major.size": 2.0,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white", "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"], "axes.grid": False,
    })


def heat(ax, mat, band, title):
    v = mat.values.astype(float)
    im = ax.imshow(v, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(mat.shape[1]))
    ax.set_xticklabels(mat.columns, rotation=45, ha="right")
    ax.set_yticks(range(mat.shape[0]))
    ax.set_yticklabels(mat.index)
    ax.set_xlabel("Criterion (inner model)", labelpad=1)
    ax.set_ylabel("Evaluation model", labelpad=2)
    ax.set_title(title, pad=2)
    # the matrix itself carries the pattern; exact values are tabulated in the SI.
    for i in range(min(v.shape)):
        ax.add_patch(Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False,
                               edgecolor="#c0392b", linewidth=0.9))
    cb = plt.colorbar(im, ax=ax, fraction=0.042, pad=0.02)
    cb.set_label("CAC", labelpad=2)
    cb.ax.tick_params(labelsize=8, width=0.6, length=2)
    cb.outline.set_linewidth(0.6)
    return im


def main():
    cfg = L.load_config()
    band = cfg["protocol"]["band"]
    cac_dir = L.out_dir(cfg, "cac")
    fig_dir = os.path.join(THIS_DIR, "out", "fig")
    os.makedirs(fig_dir, exist_ok=True)
    si = pd.read_csv(os.path.join(cac_dir, "si_table.csv"))
    if "Dataset" in si.columns:
        si = si.rename(columns={"Dataset": "dataset", "Task": "task", "k levels": "n_k",
                                "Wrapper": "wrapper_diag_mean",
                                "Embedded c*": "embedded_cstar_mean",
                                "Embedded c*/10": "embedded_low_mean",
                                "Embedded mean": "embedded_mean",
                                "Share above band": "share_above_band"})
    si["task"] = si["task"].astype(str).str.lower()

    mats = {t: pd.read_csv(os.path.join(cac_dir, "wrapper_matrix_%s.csv" % t), index_col=0)
            for t in ("classification", "regression")}
    _style()
    fig = plt.figure(figsize=(3.46, 7.7))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.0, 1.0, 1.2], hspace=0.62)
    heat(fig.add_subplot(gs[0]), mats["classification"], band,
         "(a) Wrapper, classification")
    heat(fig.add_subplot(gs[1]), mats["regression"], band,
         "(b) Wrapper, regression")

    ax = fig.add_subplot(gs[2])
    order = [d for d in ["spambase", "student_success", "ovarian", "traffic",
                         "communities_crime"] if d in set(si.dataset)]
    x = np.arange(len(order))
    w = 0.26
    series = [("wrapper_diag_mean", "Wrapper", "#2c3e50"),
              ("embedded_cstar_mean", "Embedded c*", "#2980b9"),
              ("embedded_low_mean", "Embedded c*/10", "#95a5a6")]
    for i, (col, lab, colr) in enumerate(series):
        vals = [float(si.loc[si.dataset == d, col].iloc[0]) for d in order]
        ax.bar(x + (i - 1) * w, vals, w, color=colr, edgecolor="black",
               linewidth=0.4, label=lab)
    ax.axhline(band, color="#c0392b", linestyle=(0, (3, 2)), linewidth=0.8,
               label="Null band")
    ax.set_xticks(x)
    names = {"spambase": "Spambase", "student_success": "Student success",
             "ovarian": "Ovarian", "traffic": "Traffic",
             "communities_crime": "Crime"}
    ax.set_xticklabels([names[d] for d in order], rotation=42, ha="right",
                       rotation_mode="anchor")
    ax.set_ylabel("CAC (Spearman)")
    ax.set_ylim(0, 1.02)
    ax.set_title("(c) Per-dataset CAC, mean over k", pad=2)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.42),
              ncol=2, handlelength=1.0, columnspacing=1.2, borderaxespad=0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.savefig(os.path.join(fig_dir, "wrapper_embedded_analysis.png"), dpi=600,
                bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("figure ->", os.path.join(fig_dir, "wrapper_embedded_analysis.png"))

    # SI table: four decimals, task label spelled out.
    out = si.copy()
    out["task"] = out["task"].map({"classification": "Classification",
                                   "regression": "Regression"})
    out = out.rename(columns={"dataset": "Dataset", "task": "Task", "n_k": "k levels",
                              "wrapper_diag_mean": "Wrapper",
                              "embedded_cstar_mean": "Embedded c*",
                              "embedded_low_mean": "Embedded c*/10",
                              "embedded_mean": "Embedded mean",
                              "share_above_band": "Share above band"})
    out.to_csv(os.path.join(cac_dir, "si_table_exhibit.csv"), index=False,
               encoding="utf-8")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
