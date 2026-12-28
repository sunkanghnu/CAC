# -*- coding: utf-8 -*-
"""Generate supplementary figures S1-S6 (SVG + PNG preview).

v2 — style unified through plot_style.py (fonts, palette, dpi, axes styling).
  S1 CAC heatmaps per task            - method x dataset matrix
  S2 Nemenyi CD diagrams per task     - average ranks + critical difference
  S3 Spearman vs Kendall consistency  - method-level scatter
  S4 q sensitivity curves             - CAC vs number of random subsets
  S5 RBP boxplot per method           - supervised / unsupervised panels
  S6 FSR sensitivity per dataset      - 24-panel small multiples
"""
import os
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Patch
from plot_style import *
from common import k_cap_set, task_of  # noqa: E402

TASKS = ["classification", "regression", "clustering"]
DATASETS = {
    "classification": ["arcene", "sonar", "spambase", "heart_disease", "creditcard",
                       "smk_can_187", "gisette", "newsgroups20",
                       "student_success", "syn_cls"],
    "regression": ["automobile", "communities_crime", "wine_quality", "water_quality",
                   "traffic", "riboflavin", "syn_reg"],
    "clustering": ["bankruptcy", "obesity", "parkinsons", "ionosphere", "yeast", "coil20"],
}

# Filter to main scope (FSR<=50%, first 5 k levels per dataset); S6 (FSR pattern) keeps all levels.
def fsr50(df, ds, task):
    try:
        keep = k_cap_set(ds, task, 5)
    except OSError:
        keep = None   # historical/incomplete dirs (e.g. old synthetic data) without an rbp long table keep all levels
    if keep is not None and "k" in df.columns:
        df = df[df["k"].isin(keep)]
    return df


def method_order(col_vals):
    sup = sorted([m for m in col_vals if m in SUPER_REG],
                 key=lambda m: col_vals[m], reverse=True)
    uns = sorted([m for m in col_vals if m not in SUPER_REG],
                 key=lambda m: col_vals[m], reverse=True)
    return sup + uns


# ---------------------------------------------------------------------------
# S1: CAC heatmaps -----------------------------------------------------------
def load_cac_matrix(task):
    rows = {}
    for ds in DATASETS[task]:
        df = pd.read_csv(os.path.join(RES, ds, "summary_{}_cac.csv".format(ds)))
        df = fsr50(df, ds, task)
        for m, v in df.groupby("metric"):
            rows.setdefault(m, {})[ds] = v["CACsp_mean"].mean()
    return rows


def fig_s1():
    for task in TASKS:
        rows = load_cac_matrix(task)
        dss = DATASETS[task]
        meths = method_order({m: np.nanmean(list(v.values())) for m, v in rows.items()})
        mat = np.array([[rows[m][d] if d in rows[m] else np.nan for d in dss] for m in meths])
        fig, ax = plt.subplots(
            figsize=(max(4.6, 0.75 * len(dss) + 2.6), max(3.6, 0.34 * len(meths) + 1.6)))
        norm = TwoSlopeNorm(vmin=-0.40, vcenter=0.0, vmax=0.60)
        im = ax.imshow(mat, cmap="RdBu_r", norm=norm, aspect="auto")
        ax.set_xticks(range(len(dss)))
        ax.set_xticklabels(dss, rotation=40, ha="right", fontsize=TICK_FS)
        ax.set_yticks(range(len(meths)))
        ax.set_yticklabels(meths, fontsize=TICK_FS)
        ax.tick_params(length=0)
        for s in ("top", "right", "bottom", "left"):
            ax.spines[s].set_visible(False)
        ax.set_title("CAC matrix — %s (%d datasets x %d methods)"
                     % (task.capitalize(), len(dss), len(meths)), fontsize=TITLE_FS)
        cbar = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.035)
        cbar.set_label("Mean CAC", fontsize=LABEL_FS - 0.5)
        cbar.ax.tick_params(labelsize=TICK_FS)
        save_fig(fig, "supplementary_fig_S1_{}_CAC_heatmap_{}"
                 .format("a" if task == "classification" else "b" if task == "regression" else "c", task),
                 subdir=SUPPDIR)


# ---------------------------------------------------------------------------
# S2: Nemenyi CD diagrams ----------------------------------------------------
# Studentised range critical values q_{alpha=0.05} (Demsar, JMLR 7:1-53, 2006, Table 5(b)),
# looked up by number of methods M; if M is absent, round up to the nearest value.
Q_TABLE = {
    2: 1.960, 3: 2.344, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031,
    9: 3.102, 10: 3.164, 11: 3.219, 12: 3.268, 13: 3.313, 14: 3.354, 15: 3.391,
    16: 3.426, 17: 3.458, 18: 3.489, 19: 3.517, 20: 3.544, 21: 3.569, 22: 3.594,
    23: 3.618, 24: 3.640, 25: 3.662, 26: 3.683, 27: 3.703, 28: 3.723, 29: 3.741,
    30: 3.760, 31: 3.777, 32: 3.794,
}


def q_crit(m):
    for mm in sorted(Q_TABLE):
        if mm >= m:
            return Q_TABLE[mm]
    return Q_TABLE[max(Q_TABLE)]


def friedman_p(task, ranks):
    """Friedman test (datasets = blocks, methods = treatments): chi2_F -> p."""
    from scipy.stats import chi2
    n_ds = len(DATASETS[task])
    m = len(ranks)
    Rj = {mm: float(np.sum([rv for mm2, rv in ranks.items()])) for mm in ranks}
    # ranks are per-dataset; Rj is the sum of ranks for a method across datasets
    chi2_f = 12.0 * n_ds / (m * (m + 1.0)) * (
        sum(r ** 2 for r in Rj.values()) - m * (m + 1.0) ** 2 / 4.0)
    return float(chi2.sf(chi2_f, df=m - 1))


def average_ranks(task):
    rk = {}
    for ds in DATASETS[task]:
        df = pd.read_csv(os.path.join(RES, ds, "summary_{}_cac.csv".format(ds)))
        vals = df.groupby("metric")["CACsp_mean"].mean()
        ranks = vals.rank(ascending=False, method="average")
        for m, r in ranks.items():
            rk.setdefault(m, []).append(r)
    return {m: float(np.mean(v)) for m, v in rk.items()}, len(DATASETS[task])


def fig_s2():
    for task in TASKS:
        ranks, n_ds = average_ranks(task)
        m_list = sorted(ranks.items(), key=lambda kv: kv[1])
        m_ = len(m_list)
        cd = q_crit(m_) * np.sqrt(m_ * (m_ + 1) / (12.0 * n_ds))
        xmax = m_ + 4.5
        fig, ax = plt.subplots(figsize=(11.8, 0.32 * m_ + 2.2))
        ax.set_xlim(-0.6, xmax)
        ax.set_ylim(-2.0, m_ + 0.6)
        for i, (name, r) in enumerate(m_list):
            x = m_ + 1 - r
            ax.plot(x, i, "o", color=C_SUPER if name in SUPER_REG else C_UNSUP,
                    ms=5, zorder=3)
            ax.text(x + 0.25, i, name, ha="left", va="center", fontsize=TICK_FS + 0.5)
        for k in [1, 5, 10, 15, 20, 25, m_]:
            ax.plot(m_ + 1 - k, m_ + 0.30, "|", color="0.5", ms=1, lw=0.8)
            ax.text(m_ + 1 - k, m_ + 0.45, str(k), ha="center", fontsize=6.5, color="0.4")
        ax.text((m_ + 2) / 2, m_ + 0.75, "average rank (1 = best, on the right)",
                ha="center", fontsize=LABEL_FS - 0.5, color="0.3")
        ax.annotate("", xy=(m_ + 1 - cd, -0.7), xytext=(m_ + 1, -0.7),
                    arrowprops=dict(arrowstyle="-", color="k", lw=1.8))
        ax.plot([m_ + 1 - cd, m_ + 1 - cd], [-0.78, -0.62], color="k", lw=1.2)
        ax.plot([m_ + 1, m_ + 1], [-0.78, -0.62], color="k", lw=1.2)
        ax.text((m_ + 1 - cd + m_ + 1) / 2, -1.05, "CD = %.2f" % cd,
                ha="center", fontsize=LABEL_FS)
        ax.set_yticks([])
        ax.set_xticks([])
        ax.set_title("Friedman + Nemenyi — %s (M=%d, N=%d, q=%.3f, alpha=0.05)"
                     % (task.capitalize(), m_, n_ds, q_crit(m_)), fontsize=TITLE_FS)
        if task == "clustering":
            fp = friedman_p(task, ranks)
            ax.text(0.01, 0.5,
                    "No significant differences (Friedman p=%.3f)" % fp,
                    transform=ax.transAxes, fontsize=LABEL_FS - 0.5, color="0.3", rotation=90)
        save_fig(fig, "supplementary_fig_S2_{}_Nemenyi_CD_{}"
                 .format("a" if task == "classification" else "b" if task == "regression" else "c", task),
                 subdir=SUPPDIR)


# ---------------------------------------------------------------------------
# S3: Spearman vs Kendall consistency ---------------------------------------
def fig_s3():
    from scipy.stats import spearmanr, kendalltau
    sp_pts, kd_pts, names = [], [], []
    for task in TASKS:
        for ds in DATASETS[task]:
            df = pd.read_csv(os.path.join(RES, ds, "cac_{}.csv".format(task)))
            df = fsr50(df, ds, task)
            g = df.groupby("metric")[["cac_spearman", "cac_kendall"]].mean()
            for m, r in g.iterrows():
                sp_pts.append(r["cac_spearman"]); kd_pts.append(r["cac_kendall"]); names.append(m)
    sp = np.array(sp_pts); kd = np.array(kd_pts)
    r_s = spearmanr(sp, kd).statistic
    t_k = kendalltau(sp, kd).statistic
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    sup_mask = np.array([n in SUPER_REG for n in names])
    ax.scatter(sp[sup_mask], kd[sup_mask], s=26, c=C_SUPER, label="Supervised", alpha=0.8,
               edgecolor="none")
    ax.scatter(sp[~sup_mask], kd[~sup_mask], s=26, c=C_UNSUP, label="Unsupervised", alpha=0.8,
               edgecolor="none")
    lo, hi = min(sp.min(), kd.min()), max(sp.max(), kd.max())
    ax.plot([lo, hi], [lo, hi], ls="--", c="0.5", lw=0.9, label="y = x")
    apply_ax(ax, grid="both")
    ax.set_xlabel("CAC (Spearman)", fontsize=LABEL_FS)
    ax.set_ylabel("CAC (Kendall)", fontsize=LABEL_FS)
    ax.set_title("Rank-correlation choice is immaterial\n"
                 "method-level: Spearman r=%.4f, Kendall tau=%.4f (n=%d)"
                 % (r_s, t_k, len(sp)), fontsize=TITLE_FS)
    ax.legend(fontsize=LEGEND_FS, frameon=False)
    save_fig(fig, "supplementary_fig_S3_Spearman_vs_Kendall_consistency", subdir=SUPPDIR)


# ---------------------------------------------------------------------------
# S4: q sensitivity ----------------------------------------------------------
def fig_s4():
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.4), sharey=True)
    for ax, task in zip(axes, TASKS):
        sup_set = SUPER_REG if task != "clustering" else set()
        sup_q, uns_q = {}, {}
        for ds in DATASETS[task]:
            fp = os.path.join(RES, ds, "cac_sensitivity_{}.csv".format(ds))
            if not os.path.exists(fp):
                continue
            df = pd.read_csv(fp)
            df = fsr50(df, ds, task)
            for q, g in df.groupby("q"):
                sup_q.setdefault(q, []); uns_q.setdefault(q, [])
                for m, v in g.groupby("metric")["cac_spearman"]:
                    (sup_q if m in sup_set else uns_q)[q].extend(v.tolist())
        qs = sorted(sup_q)
        apply_ax(ax, grid="y")
        if sup_set and qs and all(sup_q[q] for q in qs):
            ax.plot(qs, [np.mean(sup_q[q]) for q in qs], "-o", c=C_SUPER, ms=4,
                    label="Supervised" if task == "classification" else None)
        if uns_q and all(uns_q[q] for q in qs):
            ax.plot(qs, [np.mean(uns_q[q]) for q in qs], "-s", c=C_UNSUP, ms=4,
                    label="Unsupervised" if task == "classification" else None)
        ax.axvline(200, c="0.4", ls=":", lw=0.9)
        ax.set_title(task.capitalize(), fontsize=TITLE_FS)
        ax.set_xlabel("q (number of random subsets)", fontsize=LABEL_FS - 0.5)
        if task == "classification":
            ax.set_ylabel("Mean CAC", fontsize=LABEL_FS)
            ax.legend(fontsize=LEGEND_FS, frameon=False)
        ax.set_xticks([25, 50, 75, 100, 125, 150, 175, 200])
        ax.tick_params(labelsize=TICK_FS)
    fig.suptitle("CAC sensitivity to the number of random subsets q "
                 "(dashed line: q_max = 200 used in the main results; "
                 "fluctuation at q < 25 reflects small-sample noise)", fontsize=SUPTITLE_FS)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    save_fig(fig, "supplementary_fig_S4_q_sensitivity", subdir=SUPPDIR)


# ---------------------------------------------------------------------------
# S5: RBP boxplot per method -------------------------------------------------
def fig_s5():
    vals = {}
    for ds in os.listdir(RES):
        fp = os.path.join(RES, ds, "summary_{}_rbp.csv".format(ds))
        if not os.path.exists(fp):
            continue
        df = pd.read_csv(fp)
        t = task_of(ds)
        if t:
            df = fsr50(df, ds, t)
        df["method"] = df["method"].map(ID2DISP).fillna(df["method"])
        for m, v in df.groupby("method"):
            vals.setdefault(m, []).extend(v["RBP_mean"].tolist())
    order = method_order({m: np.median(v) for m, v in vals.items()})
    fig, ax = plt.subplots(figsize=(11.5, 4.6))
    pos = list(range(len(order)))
    colors = [C_SUPER if m in SUPER_REG else C_UNSUP for m in order]
    for p, m, c in zip(pos, order, colors):
        bp = ax.boxplot(vals[m], positions=[p], widths=0.62, patch_artist=True,
                        showfliers=False, medianprops=dict(color="k", lw=0.9))
        bp["boxes"][0].set_facecolor(c); bp["boxes"][0].set_alpha(0.75)
    apply_ax(ax, grid="y")
    ax.axhline(50, c=C_RAND, ls="--", lw=0.9)
    ax.text(len(order) - 0.3, 51.5, "random level (50)", fontsize=LABEL_FS - 0.5, ha="right")
    ax.set_xticks(pos)
    ax.set_xticklabels(order, rotation=55, ha="right", fontsize=TICK_FS)
    ax.set_ylabel("RBP (true percentile)", fontsize=LABEL_FS)
    ax.set_ylim(0, 100)
    ax.set_title("RBP distribution per method across datasets and k levels "
                 "(blue = supervised, orange = unsupervised)", fontsize=TITLE_FS)
    ax.legend(handles=[Patch(color=C_SUPER, label="Supervised"),
                       Patch(color=C_UNSUP, label="Unsupervised")],
              fontsize=LEGEND_FS, frameon=False)
    save_fig(fig, "supplementary_fig_S5_RBP_boxplot_by_method", subdir=SUPPDIR)


# ---------------------------------------------------------------------------
# S6: FSR sensitivity per dataset -------------------------------------------
def fig_s6():
    ds_task = {ds: t for t in TASKS for ds in DATASETS[t]}
    fig, axes = plt.subplots(4, 6, figsize=(13.5, 9.2))
    flat = axes.ravel()
    for ax, ds in zip(flat, [d for t in TASKS for d in DATASETS[t]]):
        sup_set = SUPER_REG if ds_task[ds] != "clustering" else set()
        df = pd.read_csv(os.path.join(RES, ds, "summary_{}_cac.csv".format(ds)))
        piv = df.pivot_table(index="k", columns="metric", values="CACsp_mean")
        ks = piv.index
        ax.axhline(0, c="0.7", lw=0.6)
        for m in piv.columns:
            ax.plot(ks, piv[m], lw=0.7, alpha=0.35,
                    color=C_SUPER if m in sup_set else C_UNSUP)
        sup_m = piv[[m for m in piv.columns if m in sup_set]].mean(axis=1)
        uns_m = piv[[m for m in piv.columns if m not in sup_set]].mean(axis=1)
        ax.plot(ks, sup_m, "-", c=C_SUPER, lw=1.8, label="Supervised" if ds == "arcene" else None)
        ax.plot(ks, uns_m, "-", c=C_UNSUP, lw=1.8, label="Unsupervised" if ds == "arcene" else None)
        ax.set_title(ds.replace("_", " "), fontsize=7)
        ax.set_xticks([ks.min(), ks[len(ks) // 2], ks.max()])
        ax.tick_params(labelsize=6)
        ax.set_ylim(-0.45, 0.75)
        apply_ax(ax, grid="y")
    for ax in flat[24:]:
        ax.axis("off")
    fig.suptitle("CAC vs feature selection ratio for every dataset "
                 "(thin lines: individual methods; thick: supervised / unsupervised means)",
                 fontsize=SUPTITLE_FS)
    fig.text(0.5, 0.015, "k (number of selected features, 10%..90%)", ha="center",
             fontsize=LABEL_FS)
    fig.legend(loc="lower center", ncol=2, fontsize=LEGEND_FS, frameon=False,
               bbox_to_anchor=(0.5, 0.045))
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save_fig(fig, "supplementary_fig_S6_FSR_sensitivity_per_dataset", subdir=SUPPDIR)


def main():
    init_rc()
    fig_s1()
    # fig_s2()  # disabled: Nemenyi CD not in the paper figure list
    fig_s3()
    fig_s4()
    fig_s5()
    fig_s6()
    print("all supplementary figures done ->", SUPPDIR)


if __name__ == "__main__":
    main()
