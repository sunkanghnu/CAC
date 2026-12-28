# -*- coding: utf-8 -*-
"""plot_pool_perturb.py - method-pool perturbation figures (read-only results/ tables; no recompute).

In-figure text is English; outputs archived as main/supplementary:
  paper/main/          Fig_Exp3_3 (Kendall tau vs pool size; cls/reg panels)
  paper/supplementary/ Fig_Exp3_S3 (Friedman sig. rate + sup-unsup diff bands),
                      Table_Exp3_S3 (full perturbation stats)
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from plot_style import RES, init_rc, apply_ax, save_fig

init_rc()
from matplotlib import font_manager  # noqa: E402
for _fp in [r"C:\Windows\Fonts\simhei.ttf", r"C:\Windows\Fonts\msyh.ttc"]:
    if os.path.exists(_fp):
        try:
            font_manager.fontManager.addfont(_fp)
        except Exception as _e:  # noqa: BLE001
            print("font add warn:", _fp, _e)
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial",
                                   "Helvetica", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

EXP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAIN_DIR = os.path.join(EXP, "paper", "main")
SUPP_PAPER = os.path.join(EXP, "paper", "supplementary")
os.makedirs(MAIN_DIR, exist_ok=True)
os.makedirs(SUPP_PAPER, exist_ok=True)

# Three evaluation units (CAC blue, ranked accuracy orange, raw accuracy grey)
C_CAC = "#0072B2"
C_RANKED = "#E69F00"
C_ACC = "#8C8C8C"

TASK_EN = {"classification": "Classification", "regression": "Regression",
           "clustering": "Clustering"}
UNIT_LABEL = {"cac": "CAC", "ranked": "Accuracy-ranked", "acc": "Raw accuracy"}


def fig_exp3_3():
    """Main: Kendall tau of method ranking vs the full pool by pool size (cls/reg panels).
    CAC and raw-accuracy unit values are pool-independent (tau=1); ranked accuracy drifts."""
    d = pd.read_csv(os.path.join(RES, "pool_perturb_detail.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), sharey=True)
    for cac, task in enumerate(["classification", "regression"]):
        ax = axes[cac]
        sizes = sorted(d[d["task"] == task]["pool_size"].unique())
        pos = np.arange(len(sizes))
        for unit, color in [("ranked", C_RANKED), ("acc", C_ACC), ("cac", C_CAC)]:
            taus = [d[(d["task"] == task) & (d["pool_size"] == s) &
                      (d["unit"] == unit)]["rank_tau"].to_numpy()
                    for s in sizes]
            if unit == "ranked":
                bp = ax.boxplot(taus, positions=pos, widths=0.42, showfliers=False,
                                patch_artist=True,
                                boxprops=dict(facecolor=C_RANKED, alpha=0.30,
                                              edgecolor=C_RANKED, lw=0.8),
                                medianprops=dict(color=C_RANKED, lw=1.6),
                                whiskerprops=dict(color=C_RANKED, lw=0.8),
                                capprops=dict(color=C_RANKED, lw=0.8))
                med = [np.median(t) for t in taus]
            else:
                med = [np.median(t) for t in taus]
                ax.plot(pos, med, "o-", color=color, ms=4, lw=1.2, zorder=5,
                        label=UNIT_LABEL[unit])
        # add the ranked boxplot to the legend manually (boxplot has no label)
        handles = [plt.Line2D([0], [0], color=C_RANKED, lw=1.6,
                              label="Accuracy-ranked"),
                   plt.Line2D([0], [0], color=C_ACC, marker="o", ms=4, lw=1.2,
                              label="Raw accuracy"),
                   plt.Line2D([0], [0], color=C_CAC, marker="o", ms=4, lw=1.2,
                              label="CAC")]
        ax.set_xticks(pos)
        ax.set_xticklabels([str(s) for s in sizes], fontsize=8)
        ax.set_ylim(0.65, 1.02)
        ax.set_title(TASK_EN[task], fontsize=10.5, weight="bold")
        apply_ax(ax, grid="y")
        ax.legend(handles=handles, loc="lower left", fontsize=7.5,
                  frameon=False, labelspacing=0.4)
    axes[0].set_ylabel("Kendall \u03c4 with full-pool ranking", fontsize=9.5)
    axes[0].set_xlabel("Sub-pool size m", fontsize=9.5)
    axes[1].set_xlabel("Sub-pool size m", fontsize=9.5)
    fig.suptitle("Method-pool perturbation: ranking stability of evaluation "
                 "units (FSR \u2264 50%)", fontsize=11.5, weight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    return save_fig(fig, "Fig_Exp3_3", subdir=MAIN_DIR)


def fig_exp3_s3():
    """Supp. figure: Friedman sig. rate + sup-unsup mean-difference distribution (cls/reg)."""
    d = pd.read_csv(os.path.join(RES, "pool_perturb_detail.csv"))
    s = pd.read_csv(os.path.join(RES, "pool_perturb_summary.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.7))
    for cac, task in enumerate(["classification", "regression"]):
        ax = axes[cac]
        sizes = sorted(d[d["task"] == task]["pool_size"].unique())
        pos = np.arange(len(sizes))
        # (a) Friedman significant rate
        for unit, color in [("acc", C_ACC), ("cac", C_CAC)]:
            rate = [s[(s["task"] == task) & (s["pool_size"] == sz) &
                      (s["unit"] == unit)]["friedman_signif_rate"].iloc[0]
                    for sz in sizes]
            ax.plot(pos, rate, "o-", color=color, ms=4, lw=1.3,
                    label="{} Friedman sig. rate".format(UNIT_LABEL[unit]))
        ax.axhline(0.95, color="#444444", ls="--", lw=0.8)
        ax.text(0.02, 0.965, "significance target 0.95", fontsize=6.5,
                color="#444444", transform=ax.get_yaxis_transform())
        ax.set_xticks(pos)
        ax.set_xticklabels([str(sz) for sz in sizes], fontsize=8)
        ax.set_ylim(0.55, 1.03)
        ax.set_title("{}: Friedman rejection rate".format(TASK_EN[task]),
                     fontsize=10, weight="bold")
        apply_ax(ax, grid="y")
        ax.legend(loc="lower right", fontsize=7, frameon=False)
    axes[0].set_ylabel("Proportion of sub-pools with p < 0.05", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(SUPP_PAPER, "Fig_Exp3_S3a.png"), dpi=300,
                bbox_inches="tight", facecolor="white")
    fig.savefig(os.path.join(SUPP_PAPER, "Fig_Exp3_S3a.svg"), format="svg",
                bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # (b) supervised-minus-unsupervised mean difference bands
    fig2, axes2 = plt.subplots(1, 2, figsize=(10.2, 3.7))
    for cac, task in enumerate(["classification", "regression"]):
        ax = axes2[cac]
        sizes = sorted(d[d["task"] == task]["pool_size"].unique())
        pos = np.arange(len(sizes))
        for unit, color in [("acc", C_ACC), ("cac", C_CAC)]:
            rows = s[(s["task"] == task) & (s["unit"] == unit)]
            lo = rows.set_index("pool_size").loc[sizes, "diff_q05"].to_numpy()
            hi = rows.set_index("pool_size").loc[sizes, "diff_q95"].to_numpy()
            md = rows.set_index("pool_size").loc[sizes, "diff_mean"].to_numpy()
            full = rows.set_index("pool_size").loc[sizes,
                                                   "full_pool_diff"].iloc[0]
            ax.fill_between(pos, lo, hi, color=color, alpha=0.18, lw=0)
            ax.plot(pos, md, "o-", color=color, ms=4, lw=1.3,
                    label="{} (5\u201395% band)".format(UNIT_LABEL[unit]))
            ax.axhline(full, color=color, ls=":", lw=0.9, alpha=0.7)
        ax.axhline(0, color="#111111", lw=0.8)
        ax.set_xticks(pos)
        ax.set_xticklabels([str(sz) for sz in sizes], fontsize=8)
        ax.set_title("{}: supervised - unsupervised".format(TASK_EN[task]),
                     fontsize=10, weight="bold")
        apply_ax(ax, grid="y")
        ax.legend(loc="best", fontsize=7, frameon=False)
    axes2[0].set_ylabel("Mean difference (supervised - unsupervised)",
                        fontsize=9)
    fig2.tight_layout()
    fig2.savefig(os.path.join(SUPP_PAPER, "Fig_Exp3_S3b.png"), dpi=300,
                 bbox_inches="tight", facecolor="white")
    fig2.savefig(os.path.join(SUPP_PAPER, "Fig_Exp3_S3b.svg"), format="svg",
                 bbox_inches="tight", facecolor="white")
    plt.close(fig2)
    print("saved Fig_Exp3_S3a / Fig_Exp3_S3b")
    return True


def write_table_s3():
    """Supp. Table_Exp3_S3: full perturbation stats for the three evaluation units."""
    s = pd.read_csv(os.path.join(RES, "pool_perturb_summary.csv"))
    out = s.rename(columns={
        "task": "Task", "pool_size": "Sub-pool size m", "unit": "Unit",
        "rank_tau_mean": "Kendall tau (mean)",
        "rank_tau_q05": "Kendall tau (P5)",
        "rank_tau_q95": "Kendall tau (P95)",
        "diff_mean": "Sup-unsup diff (mean)",
        "diff_q05": "Sup-unsup diff (P5)",
        "diff_q95": "Sup-unsup diff (P95)",
        "diff_flip_rate": "Diff sign-flip rate",
        "friedman_p_median": "Friedman p (median)",
        "friedman_p_q05": "Friedman p (P5)",
        "friedman_p_q95": "Friedman p (P95)",
        "friedman_signif_rate": "Friedman sig. rate (p<0.05)",
        "full_pool_diff": "Full-pool sup-unsup diff",
        "full_pool_friedman_p": "Full-pool Friedman p"})
    out["Unit"] = out["Unit"].map(UNIT_LABEL)
    out["Task"] = out["Task"].map(TASK_EN)
    out.to_csv(os.path.join(SUPP_PAPER, "Table_Exp3_S3.csv"), index=False,
               encoding="utf-8")
    print(out.to_string(index=False))
    return out


if __name__ == "__main__":
    fig_exp3_3()
    fig_exp3_s3()
    write_table_s3()
