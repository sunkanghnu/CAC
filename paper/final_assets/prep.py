# -*- coding: utf-8 -*-
"""Plot-ready data builders for every FIGURE in final_assets.

One function per figure.  Each function reads production result CSVs, does all
aggregation / statistics / layout arithmetic, and writes one or more tidy CSV
tables into ``data/``.  The corresponding draw_* function in draw.py only reads
those CSVs -- it never aggregates, never computes a statistic, never ranks.

Naming of the produced tables:
    data/<item>.csv              single-part figure (e.g. si-fig3)
    data/<item>__<part>.csv      multi-part figure (e.g. main-fig3__forest)

All figures are independent: call prep_main_fig4() to refresh just that data.
"""
from __future__ import annotations

import os
import math
import numpy as np
import pandas as pd
from scipy.stats import (spearmanr, kendalltau, friedmanchisquare,
                         gaussian_kde)

import style as S

RES, PAPER_MAIN, PAPER_SUPP = S.RES, S.PAPER_MAIN, S.PAPER_SUPP
CORR, CMIM, SCRATCH = S.CORR, S.CMIM, S.SCRATCH
DATADIR, TABLEDIR = S.DATADIR, S.TABLEDIR

# The eight-factor variance decomposition has two candidate sources.  The
# archived paper/main/Table_Exp3_1.csv predates the 2026-11-12 cache rebuild;
# the default here is the CURRENT production table so that Fig. 6 and Fig. 7
# share one decomposition.  Set to "archived" to reproduce the old numbers.
VARDECOMP_SOURCE = "production"

# Regression accuracy anomaly threshold, mirrored from analysis/common.py:
# accuracy < REGR_ANOM_THR = downstream model failure, dropped as NaN in stats.
REGR_ANOM_THR = -0.1


# ---------------------------------------------------------------------------
# small shared helpers
# ---------------------------------------------------------------------------
def read(path, **kw):
    kw.setdefault("encoding", "utf-8-sig")
    return pd.read_csv(path, **kw)


def path(*parts):
    return os.path.join(*parts)


def data_name(item, part=None):
    return item + ("__" + part if part else "") + ".csv"


def save_data(item, part, df):
    p = os.path.join(DATADIR, data_name(item, part))
    df.to_csv(p, index=False, encoding="utf-8")
    print("  data -> " + data_name(item, part), flush=True)
    return p


def save_table(item, df):
    p = os.path.join(TABLEDIR, item + ".csv")
    df.to_csv(p, index=False, encoding="utf-8")
    print("  table -> " + item + ".csv", flush=True)
    return p


def cache_dir(ds):
    """Cache namespace of a dataset: the tagged cache/<ds>__<tag> if one exists,
    otherwise the untagged legacy cache/<ds>.  Never assume a fixed tag string.
    """
    import glob as _glob
    root = path(S.EXP, "cache")
    tags = sorted(_glob.glob(path(root, ds + "__*")))
    return tags[-1] if tags else path(root, ds)


def norm_method(m):
    """Display name -> canonical METHOD_ORDER slot (RReliefF -> ReliefF)."""
    m = S.ID2DISP.get(m, m)
    return S.ORDER_ALIAS.get(m, m)


def primary_k(ds, task):
    return set(S.k_levels(ds, task))


# ---------------------------------------------------------------------------
# matrices recomputed from the CURRENT production cache (FSR <= 50%)
# ---------------------------------------------------------------------------
def cac_matrix(task, datasets=None, display_columns=False):
    dss = datasets or S.DATASETS[task]
    rows = {}
    for ds in dss:
        f = path(RES, ds, "summary_%s_cac.csv" % ds)
        if not os.path.exists(f):
            continue
        s = read(f)
        s = s[s["k"].isin(primary_k(ds, task))]
        for m, v in s.groupby("metric")["CACsp_mean"].mean().items():
            rows.setdefault(norm_method(m), {})[ds] = float(v)
    methods = S.order_methods(rows.keys())
    cols = [S.DS_DISPLAY[d] if display_columns else d for d in dss]
    mat = pd.DataFrame(
        [[rows[m].get(ds, np.nan) for ds in dss] for m in methods],
        columns=cols)
    mat.insert(0, "method", methods)
    return mat


def rbp_matrix(task, datasets=None, display_columns=False):
    dss = datasets or S.DATASETS[task]
    rows = {}
    for ds in dss:
        f = path(RES, ds, "summary_%s_rbp.csv" % ds)
        if not os.path.exists(f):
            continue
        s = read(f)
        s = s[s["k"].isin(primary_k(ds, task))]
        s["m"] = s["method"].map(norm_method)
        for m, v in s.groupby("m")["RBP_mean"].mean().items():
            rows.setdefault(m, {})[ds] = float(v)
    methods = S.order_methods(rows.keys())
    cols = [S.DS_DISPLAY[d] if display_columns else d for d in dss]
    mat = pd.DataFrame(
        [[rows[m].get(ds, np.nan) for ds in dss] for m in methods],
        columns=cols)
    mat.insert(0, "method", methods)
    return mat


# ---------------------------------------------------------------------------
# main figures
# ---------------------------------------------------------------------------
def prep_main_fig1():
    """Concept schematic: explicit box coordinates, so draw_main_fig1 is pure."""
    stages = [
        dict(step=1, x=0.02, y=0.62, w=0.17, h=0.22, colour_role="neutral",
             title="Random subsets", detail="S1 ... Sq,  q = 200"),
        dict(step=2, x=0.22, y=0.62, w=0.17, h=0.22, colour_role="cac",
             title="Criterion score", detail="l(S)"),
        dict(step=3, x=0.22, y=0.30, w=0.17, h=0.22, colour_role="acc",
             title="Task accuracy", detail="a(S)"),
        dict(step=4, x=0.42, y=0.46, w=0.20, h=0.22, colour_role="cac",
             title="CAC", detail="direction-corrected Spearman rho"),
        dict(step=5, x=0.66, y=0.46, w=0.20, h=0.22, colour_role="neutral",
             title="Validity decision", detail="|rho| > 1.96 / sqrt(q-1) = 0.139"),
        dict(step=6, x=0.89, y=0.46, w=0.09, h=0.22, colour_role="acc",
             title="Use / reject", detail="valid / invalid"),
    ]
    edges = [(1, 2), (1, 3), (2, 4), (3, 4), (4, 5), (5, 6)]
    foot = [
        dict(x=0.02, y=0.08, w=0.44, h=0.14, colour_role="acc",
             title="Traditional evaluation", detail="a single selected subset S*"),
        dict(x=0.50, y=0.08, w=0.48, h=0.14, colour_role="cac",
             title="CAC (this work)", detail="validity of the criterion itself; complements accuracy-based evaluation"),
    ]
    stages_df = pd.DataFrame(stages)
    stages_df["cx"] = stages_df.x + stages_df.w / 2.0
    stages_df["cy"] = stages_df.y + stages_df.h / 2.0
    stages_df["x_left"] = stages_df.x
    stages_df["x_right"] = stages_df.x + stages_df.w
    save_data("main-fig1", "stages", stages_df)
    save_data("main-fig1", "edges", pd.DataFrame(edges, columns=["src", "dst"]))
    foot_df = pd.DataFrame(foot)
    foot_df["cx"] = foot_df.x + foot_df.w / 2.0
    foot_df["cy"] = foot_df.y + foot_df.h / 2.0
    save_data("main-fig1", "footer", foot_df)
    return ["main-fig1__stages.csv", "main-fig1__edges.csv", "main-fig1__footer.csv"]


def prep_main_fig2():
    """Method-level descriptive means (NOT an association analysis)."""
    ov = read(path(RES, "overview.csv"))
    pts, groups = [], []
    for ti, task in enumerate(S.TASKS):
        g = ov[ov.task == task].copy()
        g["m"] = g["method"].map(norm_method)
        order = S.order_methods(g["m"])
        g = g.drop_duplicates("m").set_index("m").loc[order].reset_index()
        for x, r in enumerate(g.itertuples()):
            pts.append(dict(task=task, task_title=S.TNAMES[ti], x=x,
                            method=r.m, supervised=int(r.supervised),
                            mean_cac=float(r.mean_cac),
                            mean_acc=float(r.mean_acc)))
        for sup in (1, 0):
            sub = g[g.supervised == sup]
            if sub.empty:
                continue
            groups.append(dict(task=task, supervised=sup,
                               group_mean_cac=float(sub.mean_cac.mean()),
                               group_mean_acc=float(sub.mean_acc.mean()),
                               mean_cac_text="mean %s = %.3f" % (
                                   "sup" if sup else "unsup",
                                   float(sub.mean_cac.mean())),
                               mean_acc_text="mean %s = %.3f" % (
                                   "sup" if sup else "unsup",
                                   float(sub.mean_acc.mean())),
                               sep_x=float((g.supervised == 1).sum() - 0.5),
                               n_methods=len(sub)))
    ptab = pd.DataFrame(pts)
    # Fixed, shared axis ranges for ALL six panels (user 2026-11-16):
    # CAC -0.2..0.8, task accuracy 0.4..0.9.  Absolute values are comparable
    # across tasks, so every panel uses exactly the same window.
    axes = [dict(task=task, cac_lo=-0.2, cac_hi=0.8,
                 acc_lo=0.4, acc_hi=0.9) for task in S.TASKS]
    save_data("main-fig2", "points", ptab)
    save_data("main-fig2", "groups", pd.DataFrame(groups))
    save_data("main-fig2", "axes", pd.DataFrame(axes))
    return ["main-fig2__points.csv", "main-fig2__groups.csv",
            "main-fig2__axes.csv"]


def prep_main_fig3():
    """Split violins + method-level RBP boxplots; everything precomputed."""
    rv = read(path(RES, "rbp_values.csv"))
    sm = read(path(RES, "rbp_summary.csv"))
    nul = read(path(RES, "rbp_null_all_tasks.csv"))
    nul = nul[nul.null_mode == "independent"]

    dots, density, groups = [], [], []
    for ti, task in enumerate(S.TASKS):
        g = rv[rv.task == task]
        for sup, side, seed in ((1, -1, 11 + ti * 2 + 1),
                                (0, +1, 11 + ti * 2 + 0)):
            v = g.loc[g.supervised == sup, "rbp"].to_numpy(dtype=float)
            v = v[np.isfinite(v)]
            if len(v) < 3:
                groups.append(dict(task=task, task_title=S.TNAMES[ti],
                                   supervised=sup, side=side, mean=np.nan,
                                   n=len(v), label="n/a"))
                continue
            rng = np.random.default_rng(seed)
            jit = side * 0.42 * 0.55 * rng.random(len(v))
            for yv, xj in zip(v, jit):
                dots.append(dict(task=task, supervised=sup, rbp=float(yv),
                                 x_jitter=float(xj)))
            lo = max(0.0, float(v.min()) - 4.0)
            hi = min(100.0, float(v.max()) + 4.0)
            ygrid = np.linspace(lo, hi, 260)
            d = gaussian_kde(v, bw_method=0.22)(ygrid)
            d = d / max(d.max(), 1e-12)
            med, mean = float(np.median(v)), float(v.mean())
            for yv, dv in zip(ygrid, d):
                density.append(dict(task=task, supervised=sup, side=side,
                                    y=float(yv), density=float(dv),
                                    median=med, mean=mean))
            groups.append(dict(task=task, task_title=S.TNAMES[ti],
                               supervised=sup, side=side, mean=mean,
                               n=len(v), label="%.1f  (n=%d)" % (mean, len(v))))

    forest_rows = []
    glist = [("classification", 1, "Cls sup"), ("classification", 0, "Cls unsup"),
             ("regression", 1, "Reg sup"), ("regression", 0, "Reg unsup"),
             ("clustering", 0, "Clu unsup")]
    for i, (task, sup, lab) in enumerate(glist):
        r = nul[(nul.task == task) & (nul.supervised == sup)].iloc[0]
        obs = float(sm[(sm.task == task) & (sm.supervised == sup)]["mean"].iloc[0])
        lo, hi = float(r.L4_band_lo), float(r.L4_band_hi)
        p = float(r.p_two_sided)
        verdict = "n.s." if p >= 0.05 else ("above random" if obs > 50 else "below random")
        p_txt = "p < 0.001" if p < 0.001 else "p = %.3f" % p
        forest_rows.append(dict(y=len(glist) - 1 - i, label=lab,
                                observed_mean=obs, band_lo=lo, band_hi=hi,
                                anchor=hi if obs > hi else lo,
                                p_two_sided=p, verdict=verdict, p_text=p_txt,
                                colour_role="super" if sup else "unsup",
                                verdict_text="%s  (%s)" % (verdict, p_txt)))

    l3 = nul[(nul.task == "classification") & (nul.supervised == 1)].iloc[0]
    l4 = nul[(nul.task == "classification") & (nul.supervised == 1)].iloc[0]
    bands = [
        dict(y=2, label="single unit", band_lo=2.5, band_hi=97.5,
             colour_role="neutral", alpha=0.22),
        dict(y=1, label="method mean L3", band_lo=float(l3.L3_band_lo),
             band_hi=float(l3.L3_band_hi), colour_role="super", alpha=0.42),
        dict(y=0, label="group mean L4", band_lo=float(l4.L4_band_lo),
             band_hi=float(l4.L4_band_hi), colour_role="cac", alpha=0.68),
    ]
    # Panel d = the si-fig17 method-level RBP box statistics.  Computed here
    # from the same production source so the drawer only reads a table.
    vals = {}
    for ds in S.ALL_DS:
        if ds.startswith("syn_"):
            continue          # real datasets only, same scope as panels a-c
        f = path(RES, ds, "summary_%s_rbp.csv" % ds)
        if not os.path.exists(f):
            continue
        task = S.task_of(ds)
        s = read(f)
        s = s[s["k"].isin(primary_k(ds, task))]
        s["m"] = s["method"].map(norm_method)
        for m, gg in s.groupby("m"):
            vals.setdefault(m, []).append(float(gg["RBP_mean"].mean()))
    box = []
    for m in S.order_methods(vals.keys()):
        v = np.array(vals[m], dtype=float)
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        iqr = q3 - q1
        inside = v[(v >= q1 - 1.5 * iqr) & (v <= q3 + 1.5 * iqr)]
        box.append(dict(method=m, x=int(S.METHOD_ORDER.index(m)),
                        supervised=int(m in S.SUPER_CLS),
                        q1=float(q1), med=float(med), q3=float(q3),
                        wlo=float(inside.min()), whi=float(inside.max()),
                        n=len(v)))
    x_all = [r["x"] for r in box]
    for r in box:
        r["x_min"], r["x_max"] = min(x_all), max(x_all)

    save_data("main-fig3", "dots", pd.DataFrame(dots))
    save_data("main-fig3", "density", pd.DataFrame(density))
    save_data("main-fig3", "groups", pd.DataFrame(groups))
    save_data("main-fig3", "forest", pd.DataFrame(forest_rows))
    save_data("main-fig3", "bands", pd.DataFrame(bands))
    save_data("main-fig3", "box", pd.DataFrame(box))
    return ["main-fig3__dots.csv", "main-fig3__density.csv",
            "main-fig3__groups.csv", "main-fig3__forest.csv",
            "main-fig3__bands.csv", "main-fig3__box.csv"]


def prep_si_fig2():
    st = read(path(RES, "stability_summary.csv")).set_index("task")
    shapes = ["o", "s", "^"]
    rows = []
    for ti, task in enumerate(S.TASKS):
        for mi, (m, _) in enumerate(S.METRICS):
            acc = float(st.loc[task, m + "_acc"])
            cac = float(st.loc[task, m + "_cac"])
            gap = cac - acc
            rows.append(dict(task=task, task_short=S.TSHORT[ti],
                             task_name=S.TNAMES[ti],
                             task_colour=S.TASK_COLS[task],
                             task_tint=S.TASK_TINTS[task],
                             metric=m,
                             metric_index=mi, acc_stability=acc,
                             cac_stability=cac, gap=gap,
                             shape=shapes[mi], linestyle=["-", "--", ":"][ti],
                             colour_role="cac" if gap >= 0 else "acc",
                             gap_text="%+.3f" % gap,
                             label="%s  %s" % (S.TSHORT[ti], m)))
    df = pd.DataFrame(rows)
    ti = df.task.map({t: i for i, t in enumerate(S.TASKS)})
    # Panel b is a FIXED order: cls -> reg -> clu, and MC -> RC -> DC inside
    # each task.  It is deliberately NOT sorted by gap magnitude.
    df["bar_rank"] = ti * 3 + df.metric_index
    df["bar_y"] = float(len(df) - 1) - df["bar_rank"]
    df["gap_rank"] = np.arange(len(df))       # kept for provenance only
    # Axis bounds are layout quantities: precompute them here, never in draw.
    df["y_max"] = float(len(df) - 1)
    # Vertical drop from each point to the y=x divider; the printed number is
    # exactly CAC stability minus TA stability.
    df["drop_x"] = df.acc_stability
    df["drop_y0"] = df.cac_stability
    df["drop_y1"] = df.acc_stability
    df["label_dx"] = 0.022
    df["label_dy"] = 0.0
    crowded = (df.task == "clustering") & (df.metric == "MC")
    df.loc[crowded, "label_dx"] = 0.040
    df.loc[crowded, "label_dy"] = -0.055
    # Separate the two nearby RC labels (+0.219 regression, +0.166 classification).
    rc_reg = (df.task == "regression") & (df.metric == "RC")
    df.loc[rc_reg, "label_dy"] = 0.055
    df["gap_label_x"] = df.acc_stability + df.label_dx
    df["gap_label_y"] = (df.acc_stability + df.cac_stability) / 2.0 + df.label_dy
    df["gap_label_colour"] = np.where(df.gap >= 0, S.C_CAC, S.C_ACC)
    df = df.sort_values(["task", "metric_index"]).reset_index(drop=True)
    meta = pd.DataFrame([dict(
        x_lo=0.14, x_hi=0.99, y_lo=0.14, y_hi=1.01,
        xticks="0.2|0.4|0.6|0.8|1.0", yticks="0.2|0.4|0.6|0.8|1.0",
        xlabel="TA stability", ylabel="CAC stability",
        diag_label="CAC stability = TA stability",
        # Exact display-space slope of the x=y line for the fixed half-width
        # layout (86 x 86 mm canvas, axes box 0.15/0.19/0.79/0.71).
        diag_angle=float(math.degrees(math.atan2(
            (86.0 * 0.71) / (1.01 - 0.14),
            (86.0 * 0.79) / (0.99 - 0.14)))))])
    save_data("si-fig3", None, df)
    save_data("si-fig3", "meta", meta)
    return [data_name("si-fig3"), data_name("si-fig3", "meta")]


def prep_main_fig4():
    cac = read(path(RES, "fsr_sensitivity_fullfsr.csv"))
    acc = read(path(RES, "fsr_acc_trend_fullfsr.csv"))
    ma = read(path(RES, "fsr_method_acc_agg_fullfsr.csv"))
    rows = []
    for task in S.TASKS:
        c, a, m = cac[cac.task == task], acc[acc.task == task], ma[ma.task == task]
        for _, r in c.iterrows():
            lvl = int(r.level)
            fsr = 10.0 * lvl
            rows += [
                dict(task=task, panel="cac", level=lvl, fsr_pct=fsr,
                     series="sup", value=float(r.sup_mean),
                     lo=float(r.sup_q25), hi=float(r.sup_q75), axis="left",
                     colour_role="super"),
                dict(task=task, panel="cac", level=lvl, fsr_pct=fsr,
                     series="unsup", value=float(r.uns_mean),
                     lo=float(r.uns_q25), hi=float(r.uns_q75), axis="left",
                     colour_role="unsup"),
                dict(task=task, panel="cac", level=lvl, fsr_pct=fsr,
                     series="random_acc_range", value=float(r.rng_mean),
                     lo=float(r.rng_q25), hi=float(r.rng_q75), axis="right",
                     colour_role="acc"),
            ]
        for _, r in a.iterrows():
            lvl = int(r.level)
            rows.append(dict(task=task, panel="ta", level=lvl, fsr_pct=10.0 * lvl,
                             series="random_subset", value=float(r.acc_mean),
                             lo=float(r.acc_lo), hi=float(r.acc_hi), axis="left",
                             colour_role="acc"))
        for _, r in m.iterrows():
            lvl = int(r.level)
            fsr = 10.0 * lvl
            rows += [
                dict(task=task, panel="ta", level=lvl, fsr_pct=fsr,
                     series="sup", value=float(r.sup_mean),
                     lo=float(r.sup_q25), hi=float(r.sup_q75), axis="left",
                     colour_role="super"),
                dict(task=task, panel="ta", level=lvl, fsr_pct=fsr,
                     series="unsup", value=float(r.uns_mean),
                     lo=float(r.uns_q25), hi=float(r.uns_q75), axis="left",
                     colour_role="unsup"),
            ]
    df = pd.DataFrame(rows)
    save_data("main-fig4", None, df)
    return [data_name("main-fig4")]


def prep_main_fig5():
    if VARDECOMP_SOURCE == "archived":
        tb = read(path(PAPER_MAIN, "Table_Exp3_1.csv"))
        frames = {}
        for _, r in tb.iterrows():
            frames[(r["Task"], r["Metric"])] = np.array(
                [float(r[c]) for c in ["A (%)", "D (%)", "R (%)", "M (%)",
                                       "A\u00d7D (%)", "A\u00d7R (%)",
                                       "A\u00d7M (%)", "Residual (%)"]])
    else:
        vd = read(path(RES, "vardecomp_mech_pairs_full.csv"))
        frames = {}
        for _, r in vd.iterrows():
            task = r["task"].capitalize()
            metric = "CAC" if r["metric"] == "CAC" else "ACC"
            frames[(task, metric)] = np.array([
                float(r["method_pct"]), float(r["dataset_pct"]),
                float(r["fsr_pct"]), float(r["model_pct"]),
                float(r["md_pct"]), float(r["mf_pct"]), float(r["mm_pct"]),
                float(r["df_pct"] + r["dm_pct"] + r["fm_pct"]
                      + r["high_order_pct"])])
    rows = []
    for task in S.TNAMES:
        va = np.maximum(frames[(task, "ACC")], 0.0)
        vc = np.maximum(frames[(task, "CAC")], 0.0)
        va = va / va.sum() * 100.0
        vc = vc / vc.sum() * 100.0
        ea, ec = np.r_[0, np.cumsum(va)], np.r_[0, np.cumsum(vc)]
        for j in range(8):
            rows.append(dict(task=task, factor_index=j, factor=S.FCODES[j],
                             factor_label=S.FLABS[j], colour=S.FCOLS[j],
                             acc_share=float(va[j]), cac_share=float(vc[j]),
                             acc_lo=float(ea[j]), acc_hi=float(ea[j + 1]),
                             cac_lo=float(ec[j]), cac_hi=float(ec[j + 1]),
                             algorithm_effect_acc=float(va[0]),
                             algorithm_effect_cac=float(vc[0]),
                             acc_text_x=0.12, cac_text_x=0.88,
                             acc_text_y=float((ea[j] + ea[j + 1]) / 2.0),
                             cac_text_y=float((ec[j] + ec[j + 1]) / 2.0),
                             acc_label=("%.1f" % va[j]) if va[j] >= 3.0 else "",
                             cac_label=("%.1f" % vc[j]) if vc[j] >= 3.0 else ""))
    tab = pd.DataFrame(rows)
    # De-clutter: when two printed shares would land within 3 percentage
    # points on the same bar, keep the larger one only.
    for task in S.TNAMES:
        for side, ycol, lcol, scol in (("acc", "acc_text_y", "acc_label", "acc_share"),
                                       ("cac", "cac_text_y", "cac_label", "cac_share")):
            g = tab[tab.task == task].sort_values(ycol)
            kept_y = -1e9
            for idx, r in g.iterrows():
                y = float(r[ycol])
                if str(r[lcol]) and abs(y - kept_y) < 3.0:
                    tab.loc[idx, lcol] = ""
                else:
                    kept_y = y
    leg = []
    for j in range(8):
        g = tab[tab.factor_index == j]
        leg.append(dict(factor_index=j, colour=S.FCOLS[j],
                        label=S.FLABS[j]))
    save_data("main-fig5", None, tab)
    save_data("main-fig5", "legend", pd.DataFrame(leg))
    return [data_name("main-fig5"), data_name("main-fig5", "legend")]


def prep_si_fig9():
    # Full-precision copy of the same decomposition (results/variance_units_precise.csv)
    # is preferred, so the one-decimal segment labels round from the exact share
    # rather than from the two-decimal rounding of variance_units.csv.
    prec = path(RES, "variance_units_precise.csv")
    u = read(prec if os.path.exists(prec) else path(RES, "variance_units.csv"))
    u = u[u.unit.isin(["Ranked TA", "RBP"])]
    cols = ["method", "dataset", "fsr", "model", "md", "mf", "mm", "high_order"]
    # One compact single-axis layout: six bars (3 tasks x 2 units), narrow
    # bars comparable to main-fig5, with a small gap between task groups.
    BAR_W, UNIT_GAP, GROUP_STEP = 0.26, 0.52, 1.45
    task_idx = {t: i for i, t in enumerate(S.TNAMES)}
    unit_idx = {"Ranked TA": 0, "RBP": 1}
    rows = []
    for _, r in u.iterrows():
        ti, ui = task_idx[r.task.capitalize()], unit_idx[r.unit]
        x = ti * GROUP_STEP + ui * UNIT_GAP
        centre = ti * GROUP_STEP + 0.5 * UNIT_GAP
        vals = np.array([float(r[c]) for c in cols])
        cum = np.r_[0, np.cumsum(vals)]
        for j in range(8):
            rows.append(dict(task=r.task.capitalize(), unit=r.unit,
                             factor_index=j, factor=S.FCODES[j],
                             factor_label=S.FLABS[j], colour=S.FCOLS[j],
                             share=float(vals[j]),
                             cum_lo=float(cum[j]), cum_hi=float(cum[j + 1]),
                             x=float(x), group_centre=float(centre),
                             bar_width=float(BAR_W),
                             xtick_label=(("Ranked\nTA" if r.unit == "Ranked TA"
                                           else "RBP") if j == 0 else ""),
                             segment_label=("%.1f" % vals[j]) if vals[j] >= 3.0 else "",
                             label_side=("in" if vals[j] >= 5.0 else "out")))
    df = pd.DataFrame(rows).sort_values(
        ["task", "unit", "factor_index"]).reset_index(drop=True)
    df["x_min"], df["x_max"] = float(df.x.min()), float(df.x.max())
    save_data("si-fig15", None, df)
    return [data_name("si-fig15")]


# ---------------------------------------------------------------------------
# Extended Data figures
# ---------------------------------------------------------------------------
def prep_ed_fig4():
    """Two panels: pooled rho heatmap and pooled trend.

    The method-level CAC/TA panel was dropped (see draw.ed-fig4): main-fig2
    already carries that comparison, and its numbers now sit in Section 2.2.
    The pooled (not group-centred) estimate is used throughout, as requested.
    All statistics and label layout are computed here; the drawer only reads.
    """
    cells = read(path(CORR, "within_dk_cells.csv"))
    present = set(cells.dataset.unique())
    # Panel a/b now cover the same 18 datasets as panel c: 11 classification
    # plus 7 regression.  Clustering stays out (no supervised/unsupervised
    # contrast, which is the point of this analysis).
    cls_present = [d for d in S.CLS_DS if d in present]
    reg_present = [d for d in S.DATASETS["regression"] if d in present]
    rest = sorted(present - set(cls_present) - set(reg_present))
    dsets = (cls_present + reg_present + rest)[::-1]
    task_of = {d: t for t, lst in S.DATASETS.items() for d in lst}

    def hexcol(v):
        t = min(1.0, max(0.0, float(v) / 0.90))
        return "#%02X%02X%02X" % tuple(
            int(round(255 * c)) for c in S.CMAP_CAC(t)[:3])

    rows = []
    for r, ds in enumerate(dsets):
        g = cells[cells.dataset == ds].set_index("k_rank")
        for kr in range(1, 6):
            if kr not in g.index:
                continue
            v = float(g.loc[kr, "rho_all"])
            rows.append(dict(dataset=ds, display=S.DS_DISPLAY.get(ds, ds),
                             task=task_of.get(ds, "classification"),
                             row=r, k_rank=kr, rho=v, colour=hexcol(v),
                             text_colour=S.text_on(hexcol(v)),
                             value_text="%.2f" % v))
    save_data("ed-fig4", "heatmap", pd.DataFrame(rows))

    # Panel b: one line per task, with a dataset-level bootstrap band.  Each
    # (dataset, k) cell contributes one rho, so resampling cells within a task
    # is the dataset-clustered resample.
    def boot_ci(vals, B=4000, seed=11):
        v = np.asarray(vals, float)
        v = v[np.isfinite(v)]
        rng = np.random.default_rng(seed)
        m = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(B)]
        return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))

    tr_rows = []
    for (task, kr), g in cells.groupby(["task", "k_rank"]):
        lo, hi = boot_ci(g.rho_all.values)
        tr_rows.append(dict(task=task, k_rank=int(kr),
                            fsr_pct=10.0 * float(kr),
                            rho=float(g.rho_all.mean()), lo=lo, hi=hi,
                            n=int(len(g))))
    save_data("ed-fig4", "trend", pd.DataFrame(tr_rows))

    # Panel c (method-level mean CAC / TA at FSR = 10%) has been removed: it
    # duplicated main-fig2 at a narrower aggregation and could not be read off
    # a shared axis (CAC sd 0.25-0.28 against TA sd 0.026-0.043 across methods).
    meta = pd.DataFrame([dict(n_datasets=len(dsets),
                              heat_title="CAC–TA correlation, pooled",
                              trend_title="CAC–TA correlation by FSR level",
                              x_label="FSR",
                              y_heat="Dataset",
                              y_trend="Mean within-cell Spearman rho")])
    save_data("ed-fig4", "meta", meta)
    return ["ed-fig4__heatmap.csv", "ed-fig4__trend.csv",
            "ed-fig4__meta.csv"]


def prep_ed_fig3():
    """Cell-level CAC and task-accuracy split violins by task and supervision.

    A cell is one (real dataset, primary FSR level, downstream model, criterion)
    combination at q = 200.  Each cell contributes one direction-corrected
    Spearman CAC and the corresponding task accuracy TA: OA for classification,
    RA for regression and ACC for clustering.  Only the first five FSR levels
    enter, matching the main-text scope.  The drawer only reads these
    plot-ready tables; all density and summary arithmetic is here.
    """
    from common import real_datasets, is_sup

    dots, density, groups = [], [], []
    dots_ta, density_ta, groups_ta = [], [], []

    for ti, task in enumerate(S.TASKS):
        fcac, fta = [], []
        for ds in real_datasets(task):
            ks = primary_k(ds, task)
            f = path(RES, ds, "cac_sensitivity_%s.csv" % ds)
            if os.path.exists(f):
                d = read(f)
                d = d[(d.q == 200) & (d.k.isin(ks))].copy()
                if not d.empty:
                    d["supervised"] = d["metric"].map(
                        lambda m: int(is_sup(m, task)))
                    fcac.append(d[["supervised", "cac_spearman"]]
                                .rename(columns={"cac_spearman": "value"}))
            fr = path(RES, ds, "rbp_%s.csv" % task)
            if os.path.exists(fr):
                r = read(fr)
                r = r[r.k.isin(ks)].copy()
                if not r.empty:
                    r["supervised"] = r["method"].map(
                        lambda m: int(is_sup(m, task)))
                    r["value"] = pd.to_numeric(r["acc_raw"], errors="coerce")
                    if task == "regression":
                        r.loc[r["value"] < REGR_ANOM_THR, "value"] = np.nan
                    fta.append(r[["supervised", "value"]])

        g_cac = (pd.concat(fcac, ignore_index=True) if fcac else
                 pd.DataFrame(columns=["supervised", "value"]))
        g_ta = (pd.concat(fta, ignore_index=True) if fta else
                pd.DataFrame(columns=["supervised", "value"]))
        for tag, g, lo_lim, hi_lim, seed0, out in (
            ("cac", g_cac, -1.0, 1.0, 31, (dots, density, groups)),
            ("ta", g_ta, 0.0, 1.0, 131,
             (dots_ta, density_ta, groups_ta)),
        ):
            for sup, side, seed in ((1, -1, seed0 + ti * 2 + 1),
                                    (0, +1, seed0 + ti * 2 + 0)):
                sub = g[g.supervised == sup] if len(g) else g
                v = (sub["value"].to_numpy(dtype=float)
                     if len(sub) else np.array([]))
                v = v[np.isfinite(v)]
                if len(v) < 3:
                    out[2].append(dict(task=task, task_title=S.TNAMES[ti],
                                       supervised=sup, side=side, mean=np.nan,
                                       median=np.nan, share_in_band=np.nan,
                                       n=len(v), label="n/a"))
                    continue
                rng = np.random.default_rng(seed)
                jit = side * 0.42 * 0.55 * rng.random(len(v))
                for yv, xj in zip(v, jit):
                    out[0].append(dict(task=task, supervised=sup,
                                       **{tag: float(yv)},
                                       x_jitter=float(xj)))
                lo = max(lo_lim, float(v.min()) - 0.04)
                hi = min(hi_lim, float(v.max()) + 0.04)
                ygrid = np.linspace(lo, hi, 300)
                dk = gaussian_kde(v, bw_method=0.22)(ygrid)
                dk = dk / max(dk.max(), 1e-12)
                med, mean = float(np.median(v)), float(v.mean())
                share = (float(np.mean(np.abs(v) <= 0.139))
                         if tag == "cac" else np.nan)
                for yv, dv in zip(ygrid, dk):
                    out[1].append(dict(task=task, supervised=sup, side=side,
                                       y=float(yv), density=float(dv),
                                       median=med, mean=mean))
                out[2].append(dict(task=task, task_title=S.TNAMES[ti],
                                   supervised=sup, side=side, mean=mean,
                                   median=med, share_in_band=share, n=len(v),
                                   label="%.3f  (n=%d)" % (mean, len(v))))

    save_data("ed-fig3", "dots", pd.DataFrame(dots))
    save_data("ed-fig3", "density", pd.DataFrame(density))
    save_data("ed-fig3", "groups", pd.DataFrame(groups))
    save_data("ed-fig3", "dots_ta", pd.DataFrame(dots_ta))
    save_data("ed-fig3", "density_ta", pd.DataFrame(density_ta))
    save_data("ed-fig3", "groups_ta", pd.DataFrame(groups_ta))
    return ["ed-fig3__dots.csv", "ed-fig3__density.csv",
            "ed-fig3__groups.csv", "ed-fig3__dots_ta.csv",
            "ed-fig3__density_ta.csv", "ed-fig3__groups_ta.csv"]


def prep_ed_fig1():
    """ONE 24 x 30 CAC matrix: tasks are contiguous dataset rows, not sub-panels.

    Everything the drawer needs (square-cell geometry, fill colour, printed
    value, task bands, separators, axis labels and captions) is computed here.
    """
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.colors import TwoSlopeNorm
    cmap = S.CMAP_DIV

    mats = {t: cac_matrix(t).set_index("method") for t in S.TASKS}
    rows, bands, task_rows, ds_rows = [], [], [], []
    for task in S.TASKS:
        mat = mats[task]
        for ds in S.DATASETS[task]:
            if ds not in mat.columns or mat[ds].isna().all():
                continue
            task_rows.append(task)
            ds_rows.append(ds)
    r = 0
    for task in S.TASKS:
        idx = [i for i, x in enumerate(task_rows) if x == task]
        bands.append(dict(task=task, label=S.TNAMES[S.TASKS.index(task)],
                          y0=min(idx) - 0.5, y1=max(idx) + 0.5,
                          colour=S.TASK_COLS[task],
                          # narrow strip: a deeper tint than the 1:1 wash keeps
                          # it readable against the teal cells
                          tint=S.tint(S.TASK_COLS[task], 0.70)))
    norm = TwoSlopeNorm(vmin=-0.6, vcenter=0.0, vmax=1.0)
    for i, (ds, task) in enumerate(zip(ds_rows, task_rows)):
        col = mats[task][ds].reindex(S.METHOD_ORDER)
        for j, meth in enumerate(S.METHOD_ORDER):
            v = col.get(meth, np.nan)
            if pd.isna(v):
                continue
            v = float(v)
            rgb = cmap(norm(v))
            fill = "#%02X%02X%02X" % tuple(int(round(255 * c)) for c in rgb[:3])
            rows.append(dict(row=i, col=j, dataset=ds,
                             display=S.DS_DISPLAY.get(ds, ds),
                             task=task, method=meth, cac=v,
                             fill=fill,
                             value_text=short_label(v),
                             # 'ink' schemes keep a mid-tone ramp; schemes with
                             # dark ramp ends (BrBG) flip the label by luminance
                             text_colour=("ink" if S.PAL.get("cell_text", "ink") == "ink"
                                          else S.text_on(fill))))
    seps = [i - 0.5 for i in range(1, len(ds_rows))
            if task_rows[i] != task_rows[i - 1]]
    nrow, ncol = len(ds_rows), len(S.METHOD_ORDER)
    fig_h = 158.0
    left, width, bottom = 0.190, 0.700, 0.245
    height = width * (180.0 / fig_h) * (nrow / ncol)
    meta = pd.DataFrame([dict(
        n_rows=nrow, n_cols=ncol, height_mm=fig_h,
        left=left, width=width, bottom=bottom, height=height,
        band_left=0.048, band_width=0.018, cax_left=0.915,
        cax_width=0.013, vmin=-0.6, vcenter=0.0, vmax=1.0,
        xlim_lo=-0.5, xlim_hi=ncol - 0.5,
        ylim_lo=nrow - 0.5, ylim_hi=-0.5,
        cb_lo=-0.6, cb_hi=1.0,
        title="Mean CAC of each method across datasets",
        footer="",
        cb_label="Mean CAC")])
    save_data("ed-fig1", "cells", pd.DataFrame(rows))
    save_data("ed-fig1", "bands", pd.DataFrame(bands))
    save_data("ed-fig1", "seps", pd.DataFrame(dict(y=seps)))
    save_data("ed-fig1", "meta", meta)
    return ["ed-fig1__cells.csv", "ed-fig1__bands.csv",
            "ed-fig1__seps.csv", "ed-fig1__meta.csv"]


def ta_matrix(task, datasets=None):
    """Mean task accuracy per (dataset, method), the TA counterpart of cac_matrix().

    Source: cache/<ds>/fsacc/<crit>_<h1>_k<k>_<h2>_<MODEL>.npy, one scalar per
    downstream model.  Accuracy is averaged over the models within one k and
    then over the primary (FSR <= 50%) k levels, so the cell carries exactly the
    same support as the CAC cell in ed-fig1.  Regression drops model-failure
    outliers (accuracy < REGR_ANOM_THR) as NaN, same rule as the analysis code.
    """
    import re as _re
    fs_re = _re.compile(
        r"^(?P<crit>.+)_(?P<h1>[0-9a-f]{6,})_k(?P<k>\d+)"
        r"(?:_(?P<h2>[0-9a-f]{6,})_(?P<model>[A-Za-z0-9_.\-]+))?\.npy$")
    dss = datasets or S.DATASETS[task]
    rows = {}
    for ds in dss:
        d = path(cache_dir(ds), "fsacc")
        if not os.path.isdir(d):
            continue
        ks = primary_k(ds, task)
        per = {}
        for fn in os.listdir(d):
            m = fs_re.match(fn)
            if not m or int(m.group("k")) not in ks:
                continue
            v = np.load(path(d, fn)).astype(float).ravel()
            per.setdefault((int(m.group("k")), m.group("crit")), []).extend(v.tolist())
        per_crit = {}
        for (k, crit), vals in per.items():
            a = np.asarray(vals, dtype=float)
            if task == "regression":
                a[a < REGR_ANOM_THR] = np.nan
            if np.isfinite(a).any():
                per_crit.setdefault(crit, []).append(float(np.nanmean(a)))
        for crit, vs in per_crit.items():
            rows.setdefault(norm_method(crit), {})[ds] = float(np.mean(vs))
    methods = S.order_methods(rows.keys())
    mat = pd.DataFrame([[rows.get(m, {}).get(ds, np.nan) for ds in dss]
                        for m in methods], columns=dss)
    mat.insert(0, "method", methods)
    return mat


def prep_ed_fig2():
    """ONE 24 x 30 mean-TA matrix: the accuracy twin of ed-fig1.

    Colour limits are 0.00-1.00 on the SAME diverging card as ed-fig1, so the
    two end colours of the two matrices coincide (dark brown = worst, dark teal
    = best) and only the intermediate positions are rescaled: a TA of 0.5 sits
    on the neutral middle of the card, exactly where CAC = 0 sits in ed-fig1.
    """
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.colors import Normalize
    cmap = S.CMAP_DIV
    VLO, VHI = 0.0, 1.0
    norm = Normalize(vmin=VLO, vmax=VHI)

    mats = {t: ta_matrix(t).set_index("method") for t in S.TASKS}
    rows, bands, task_rows, ds_rows = [], [], [], []
    for task in S.TASKS:
        mat = mats[task]
        for ds in S.DATASETS[task]:
            if ds not in mat.columns or mat[ds].isna().all():
                continue
            task_rows.append(task)
            ds_rows.append(ds)
    for task in S.TASKS:
        idx = [i for i, x in enumerate(task_rows) if x == task]
        bands.append(dict(task=task, label=S.TNAMES[S.TASKS.index(task)],
                          y0=min(idx) - 0.5, y1=max(idx) + 0.5,
                          colour=S.TASK_COLS[task],
                          tint=S.tint(S.TASK_COLS[task], 0.70)))
    n_over = n_under = n_in = 0
    for i, (ds, task) in enumerate(zip(ds_rows, task_rows)):
        col = mats[task][ds].reindex(S.METHOD_ORDER)
        for j, meth in enumerate(S.METHOD_ORDER):
            v = col.get(meth, np.nan)
            if pd.isna(v):
                continue
            v = float(v)
            if v > VHI:
                n_over += 1
            elif v < VLO:
                n_under += 1
            else:
                n_in += 1
            rgb = cmap(norm(v))
            fill = "#%02X%02X%02X" % tuple(int(round(255 * c)) for c in rgb[:3])
            rows.append(dict(row=i, col=j, dataset=ds,
                             display=S.DS_DISPLAY.get(ds, ds),
                             task=task, method=meth, ta=v,
                             fill=fill,
                             value_text=short_label(v),
                             text_colour=S.text_on(fill)))
    seps = [i - 0.5 for i in range(1, len(ds_rows))
            if task_rows[i] != task_rows[i - 1]]
    nrow, ncol = len(ds_rows), len(S.METHOD_ORDER)
    fig_h = 158.0
    left, width, bottom = 0.190, 0.700, 0.245
    height = width * (180.0 / fig_h) * (nrow / ncol)
    meta = pd.DataFrame([dict(
        n_rows=nrow, n_cols=ncol, height_mm=fig_h,
        left=left, width=width, bottom=bottom, height=height,
        band_left=0.048, band_width=0.018, cax_left=0.915,
        cax_width=0.013, vmin=VLO, vmax=VHI,
        xlim_lo=-0.5, xlim_hi=ncol - 0.5,
        ylim_lo=nrow - 0.5, ylim_hi=-0.5,
        cb_lo=VLO, cb_hi=VHI, extend="neither",
        cb_ticks="0,0.2,0.4,0.6,0.8,1",
        n_over=n_over, n_under=n_under, n_in=n_in,
        title="Mean task accuracy of each method across datasets",
        footer="",
        cb_label="Mean TA")])
    save_data("ed-fig2", "cells", pd.DataFrame(rows))
    save_data("ed-fig2", "bands", pd.DataFrame(bands))
    save_data("ed-fig2", "seps", pd.DataFrame(dict(y=seps)))
    save_data("ed-fig2", "meta", meta)
    return ["ed-fig2__cells.csv", "ed-fig2__bands.csv",
            "ed-fig2__seps.csv", "ed-fig2__meta.csv"]


def prep_si_fig6_retired():
    """Nemenyi rank ladder: mean CAC rank per method, with the CD segment.

    Reads results/supplementary_analysis/s1_ranks.csv and s1_friedman.csv, both written
    by analysis/statistical_comparison.py (the intermediates are kept there, so this
    figure is reproducible without recomputing the tests).
    """
    r = read(path(S.SI_E02, "results", "s1_ranks.csv"))
    fr = read(path(S.SI_E02, "results", "s1_friedman.csv"))
    rows, panels = [], []
    for pi, task in enumerate(S.TASKS):
        d = r[r.task == task].sort_values("mean_rank").reset_index(drop=True)
        cd = float(fr[fr.task == task].cd.iloc[0])
        best = float(d.mean_rank.iloc[0])
        k = int(d.n_methods.iloc[0])
        sup = S.sup_set(task)
        panels.append(dict(panel=pi, task=task, label=S.TNAMES[pi],
                           cd=cd, n_datasets=int(d.n_datasets.iloc[0]),
                           n_methods=k, best_rank=best,
                           friedman_p=float(fr[fr.task == task].friedman_p.iloc[0]),
                           test_sig=int(float(fr[fr.task == task].friedman_p.iloc[0]) < 0.05),
                           x_lo=0.5, x_hi=k + 0.5))
        for i, row in d.iterrows():
            rows.append(dict(panel=pi, y=i + 1, method=row.method,
                             mean_rank=float(row.mean_rank),
                             seg_end=float(min(row.mean_rank + cd, k + 0.5)),
                             supervised=int(row.method in sup),
                             separable=int(row.mean_rank > best + cd)))
    save_data("si-fig8", "points", pd.DataFrame(rows))
    save_data("si-fig8", "panels", pd.DataFrame(panels))
    return ["si-fig8__points.csv", "si-fig8__panels.csv"]


def prep_si_fig7_retired():
    """Dataset-bootstrap check of the four-way variance decomposition.

    Reads results/supplementary_analysis/s6_ci.csv (written by analysis/supplementary_analysis_s6.py
    together with the 1000-replicate matrix).  Six panels: three tasks x two
    units; every factor carries its point estimate and the 2.5/97.5 percentile
    of the cluster bootstrap over datasets.
    """
    ci = read(path(RES, "supplementary_analysis", "s6_ci.csv"))
    order = {"method": 0, "dataset": 1, "fsr": 2, "model": 3,
             "md": 4, "mf": 5, "mm": 6, "high_order": 7}
    rows = []
    for _, r in ci.iterrows():
        j = order[str(r.factor)]
        rows.append(dict(task=str(r.task), unit=str(r.unit),
                         col=S.TASKS.index(str(r.task)),
                         row=0 if str(r.unit) == "Ranked TA" else 1,
                         factor_index=j, factor=S.FCODES[j], label=S.FLABS[j],
                         colour=S.FCOLS[j],
                         y=8 - j, point=float(r.point), lo=float(r.lo),
                         hi=float(r.hi), boot_mean=float(r.boot_mean),
                         boot_sd=float(r.boot_sd), n_boot=int(r.n_boot)))
    df = pd.DataFrame(rows)
    save_data("si-fig9", None, df)
    return [data_name("si-fig9")]


def short_label(v):
    v = float(v)
    if abs(v) < 0.005:
        return "0"
    t = "%.2f" % v
    return t.replace("0.", ".").replace("-.", "-.")


def prep_si_fig1():
    """Synthetic (method, k) cells: FR headroom against the CAC criterion.

    One unit = one method at one k (k = 10, 20, 30, 40, 50), so a task holds
    30 x 5 units.  FR is the information share of the k selected features
    (original definition, no Core-FR).  The plotted abscissa re-expresses FR as
    the fraction of the headroom between a random k-subset and the best
    possible k-subset, so the five k levels can share one axis; a unit counts
    as valid when its CAC clears the 0.139 null band.  Group summaries and the
    rank AUC are computed here, the drawer only reads the tables.
    """
    import glob
    from scipy.stats import mannwhitneyu

    ks = (10, 20, 30, 40, 50)
    cells = []
    for task, ds in (("classification", "syn_cls"), ("regression", "syn_reg")):
        arr = np.load(path(S.EXP, "data", ds, "data.npz"), allow_pickle=True)
        w = np.asarray(arr["w"], dtype=float)
        total, p = float(w.sum()), int(len(w))
        cd = cache_dir(ds)

        def canon(base):
            """Cache file stem -> METHOD_ORDER slot (stems carry a hash suffix)."""
            for key, disp in S.ID2DISP.items():
                if base == key or base.startswith(key + "_"):
                    return norm_method(disp)
            return None

        rank, sel = {}, {}
        for f in glob.glob(path(cd, "ranking", "*.npy")):
            c = canon(os.path.basename(f)[:-4])
            if c in S.METHOD_ORDER:
                rank[c] = np.load(f).astype(int)
        for f in glob.glob(path(cd, "selection", "*_k*.npy")):
            base, kk = os.path.basename(f)[:-4].rsplit("_k", 1)
            c = canon(base)
            if c in S.METHOD_ORDER:
                sel[(c, int(kk))] = np.load(f).astype(int)
        sm = read(path(RES, ds, "summary_%s_cac.csv" % ds))
        sm["m"] = sm["metric"].map(norm_method)
        cac = {(m, int(k)): float(v) for m, k, v
               in zip(sm["m"], sm["k"], sm["CACsp_mean"])}
        sup = set(S.sup_set(task))
        # canonical and alias spellings both count (RReliefF -> ReliefF)
        sup |= {norm_method(x) for x in sup}
        w_desc = np.sort(w)[::-1]
        for m in S.METHOD_ORDER:
            for k in ks:
                idx = sel.get((m, k))
                if idx is None and m in rank:
                    idx = rank[m][:k]
                if idx is None or len(idx) < k or (m, k) not in cac:
                    continue
                f_sel = float(w[idx].sum() / total)
                rand = k / p
                oracle = float(w_desc[:k].sum() / total)
                cells.append(dict(
                    task=task, method=m, k=k, fr=f_sel, cac=cac[(m, k)],
                    rand=rand, oracle=oracle,
                    head=(f_sel - rand) / (oracle - rand),
                    eff=(f_sel - rand) / (1 - rand),
                    valid=int(cac[(m, k)] > 0.139),
                    supervised=int(m in sup)))
    cells = pd.DataFrame(cells)
    save_data("si-fig2", "cells", cells)

    band = (-0.10, 0.35)          # zone in which the two ridges cross
    rows = []
    for task, g in cells.groupby("task"):
        a = g.loc[g.valid == 1, "head"].to_numpy(float)
        b = g.loc[g.valid == 0, "head"].to_numpy(float)
        auc = float(mannwhitneyu(a, b).statistic / (len(a) * len(b)))
        for grp, s in (("valid", a), ("invalid", b)):
            q1, q2, q3 = np.percentile(s, [25, 50, 75])
            rows.append(dict(task=task, group=grp, n=len(s),
                             q25=float(q1), median=float(q2), q75=float(q3),
                             auc=auc,
                             band_share=float(np.mean((s >= band[0]) &
                                                      (s <= band[1])))))
    stats = pd.DataFrame(rows)
    save_data("si-fig2", "stats", stats)
    return ["si-fig2__cells.csv", "si-fig2__stats.csv"]


def prep_si_fig3():
    lines, scatter = [], []
    for task in S.TASKS:
        per_method = {}
        for ds in S.DATASETS[task]:
            f = path(RES, ds, "cac_%s.csv" % task)
            if not os.path.exists(f):
                continue
            d = read(f)
            d = d[d["k"].isin(primary_k(ds, task))]
            d["m"] = d["metric"].map(norm_method)
            g = d.groupby("m")[["cac_spearman", "cac_kendall"]].mean()
            for m, r in g.iterrows():
                per_method.setdefault(m, []).append(
                    (float(r.cac_spearman), float(r.cac_kendall)))
                scatter.append(dict(task=task, dataset=ds, method=m,
                                    spearman=float(r.cac_spearman),
                                    kendall=float(r.cac_kendall),
                                    supervised=int(m in S.sup_set(task))))
        present = S.order_methods(per_method.keys())
        xs = [S.METHOD_ORDER.index(m) for m in present]
        x_min, x_max = min(xs), max(xs)
        for m in present:
            a = np.array(per_method[m])
            lines.append(dict(task=task, method=m,
                              x=S.METHOD_ORDER.index(m),
                              x_min=x_min, x_max=x_max,
                              spearman=float(a[:, 0].mean()),
                              kendall=float(a[:, 1].mean()),
                              supervised=int(m in S.sup_set(task))))
    s = pd.DataFrame(scatter)
    r_s = float(spearmanr(s.spearman, s.kendall).statistic)
    t_k = float(kendalltau(s.spearman, s.kendall).statistic)
    lo = float(min(s.spearman.min(), s.kendall.min()))
    hi = float(max(s.spearman.max(), s.kendall.max()))
    save_data("si-fig5", "lines", pd.DataFrame(lines))
    save_data("si-fig5", "scatter", s)
    save_data("si-fig5", "stats", pd.DataFrame([dict(r_s=r_s, tau_k=t_k,
                                                     n=len(s), lim_lo=lo,
                                                     lim_hi=hi)]))
    return ["si-fig5__lines.csv", "si-fig5__scatter.csv", "si-fig5__stats.csv"]


def prep_si_fig4():
    """Mean CAC versus q, on the q grid shared by every dataset.

    Each sensitivity run carries, besides the common grid 25..200, one extra
    q of its own (heart_disease 13, spambase 57, ...).  Those extras are a
    single-dataset reading, so averaging over them would mix 1 dataset with 11;
    only the intersection of the per-dataset q sets is kept, which also keeps
    the sample size constant across q.

    The band is the standard error of the plotted mean across datasets (each
    dataset first averaged over its methods): how much the task-level number
    wobbles from one dataset to the next.
    """
    rows = []
    for task in S.TASKS:
        sup = S.sup_set(task)
        frames = []
        for ds in S.DATASETS[task]:
            f = path(RES, ds, "cac_sensitivity_%s.csv" % ds)
            if not os.path.exists(f):
                continue
            d = read(f)
            d = d[d["k"].isin(primary_k(ds, task))]
            d["m"] = d["metric"].map(norm_method)
            frames.append((ds, d))
        if not frames:
            continue
        grid = set.intersection(*[set(int(v) for v in d["q"].unique())
                                  for _, d in frames])
        bucket = {}
        for ds, d in frames:
            d = d[d["q"].astype(int).isin(grid)]
            for (q, m), v in d.groupby(["q", "m"])["cac_spearman"].mean().items():
                grp = "sup" if m in sup else "unsup"
                bucket.setdefault((int(q), grp), {}).setdefault(ds, []).append(float(v))
        for (q, grp), perds in sorted(bucket.items()):
            dsmean = np.array([np.mean(v) for v in perds.values()])
            vals = np.concatenate([np.asarray(v) for v in perds.values()])
            se = (float(dsmean.std(ddof=1) / np.sqrt(len(dsmean)))
                  if len(dsmean) > 1 else 0.0)
            m = float(vals.mean())
            p25, p75 = float(np.percentile(vals, 25)), float(np.percentile(vals, 75))
            rows.append(dict(task=task, q=q, group=grp, mean_cac=m, se=se,
                             lo=m - se, hi=m + se, p25=p25, p75=p75,
                             iqr=p75 - p25, n=len(vals), n_ds=len(dsmean)))
    save_data("si-fig6", None, pd.DataFrame(rows))
    return [data_name("si-fig6")]


_Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949,
        8: 3.031, 9: 3.102, 10: 3.164, 11: 3.219, 12: 3.268, 13: 3.313,
        14: 3.354, 15: 3.391, 16: 3.426, 17: 3.458, 18: 3.489, 19: 3.517,
        20: 3.544, 21: 3.569, 22: 3.593, 23: 3.615, 24: 3.637, 25: 3.657,
        26: 3.678, 27: 3.696, 28: 3.714, 29: 3.732, 30: 3.749}


def _q_student(k):
    if k in _Q05:
        return _Q05[k]
    lo = max(x for x in _Q05 if x < k)
    hi = min(x for x in _Q05 if x > k)
    return _Q05[lo] + (_Q05[hi] - _Q05[lo]) * (k - lo) / (hi - lo)


def _is_supervised(method, task):
    """Family flag for the rank table.

    Regression runs RReliefF, but the CAC tables keep the metric name
    "ReliefF"; every other figure counts it as supervised, so the alias is
    resolved here as well (otherwise regression splits 13/17 instead of 14/16).
    """
    if method in S.sup_set(task):
        return 1
    if task == "regression" and method in ("ReliefF", "RReliefF"):
        return 1
    return 0


def friedman_rank_table():
    """Return (long rank table, per-task summary) recomputed from production."""
    ranks, summary = [], []
    for task in S.TASKS:
        dss = [d for d in S.DATASETS[task] if not d.startswith("syn_")]
        mats = {}
        for ds in dss:
            s = read(path(RES, ds, "summary_%s_cac.csv" % ds))
            s = s[s["k"].isin(primary_k(ds, task))]
            s["m"] = s["metric"].map(norm_method)
            mats[ds] = s.groupby("m")["CACsp_mean"].mean()
        dfm = pd.DataFrame(mats).T.dropna(axis=1, how="any")
        k, n = dfm.shape[1], dfm.shape[0]
        rk = dfm.rank(axis=1, ascending=False, method="average").mean(axis=0)
        chi2v, p = friedmanchisquare(*[dfm[c].values for c in dfm.columns])
        f_id = (n - 1) * chi2v / (n * (k - 1) - chi2v)
        # Demšar (2006) critical difference: q_alpha * sqrt(k(k+1) / (6N)).
        # _q_student() already returns q_alpha = Q(0.05, k, inf) / sqrt(2), so the
        # divisor must be 6N; using 12N here divided the CD by a further sqrt(2).
        cd = _q_student(k) * np.sqrt(k * (k + 1) / (6.0 * n))
        for m in S.order_methods(rk.index):
            ranks.append(dict(task=task, method=m,
                              supervised=_is_supervised(m, task),
                              mean_rank=float(rk[m])))
        p_text = "%.1e" % p if p < 0.001 else "%.3f" % p
        xticks = [1, 5, 10, 15, 20, 25, 30] if k == 30 else [1, 4, 8, 12, 16]
        summary.append(dict(task=task, n_datasets=n, n_methods=k,
                            friedman_chi2=float(chi2v), friedman_F=float(f_id),
                            friedman_p=float(p), friedman_p_text=p_text,
                            df1=k - 1, df2=(n - 1) * (k - 1), CD=float(cd),
                            best_rank=float(rk.min()),
                            clique_hi=float(rk.min() + cd),
                            xtick_text=",".join(str(v) for v in xticks)))
    return pd.DataFrame(ranks), pd.DataFrame(summary)


ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
BINS = list(range(2, 21))
PARAM_PANELS = (("heart", "mRMR", "a"), ("heart", "CMIM", "b"),
                ("spambase", "mRMR", "c"), ("spambase", "CMIM", "d"))
PARAM_DEFAULT = {"mRMR": 1.0, "CMIM": 10.0}


ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
BINS = list(range(2, 21))
PARAM_PANELS = (("heart", "mRMR", "a"), ("heart", "CMIM", "b"),
                ("spambase", "mRMR", "c"), ("spambase", "CMIM", "d"))
PARAM_DEFAULT = {"mRMR": 1.0, "CMIM": 10.0}


ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
BINS = list(range(2, 21))
PARAM_PANELS = (("heart", "mRMR", "a"), ("heart", "CMIM", "b"),
                ("spambase", "mRMR", "c"), ("spambase", "CMIM", "d"))
PARAM_DEFAULT = {"mRMR": 1.0, "CMIM": 10.0}


def prep_si_fig13():
    """Hyper-parameter tiers of two criteria on two datasets (three lowest k pooled).

    Source: results/param_tuning_cross_k.csv (52 rows: 2 datasets x 2 criteria x
    every scanned setting, CAC / TA / RBP averaged over the three lowest k).
    """
    raw = read(path(S.SI_E10, "results", "param_tuning_cross_k.csv"))
    raw = raw[raw["dataset"] != "spambase"].copy()
    # Spambase rows refreshed after the 2026-12-28 loader fix (k = 6, 12, 18).
    grid = read(path(S.SI_E10, "results", "cmim_bins", "cmim_bins_grid_spambase.csv"))
    grid = grid[grid["k"].isin([6, 12, 18])]
    cg = grid.groupby("n_bins", as_index=False)[["CAC", "TA"]].mean()
    cg.insert(0, "method", "CMIM"); cg.insert(1, "dataset", "spambase"); cg["RBP"] = np.nan
    cg = cg.rename(columns={"n_bins": "param"})[raw.columns]
    mr = read(path(S.SI_E10, "code", "mrmr_param_spambase", "mrmr_alpha_cells.csv"))
    mr = mr[(mr["family"] == "MI") & (mr["k"].isin([6, 12, 18]))]
    mg = mr.groupby("param", as_index=False)[["CAC", "TA", "RBP"]].mean()
    mg.insert(0, "method", "mRMR"); mg.insert(1, "dataset", "spambase")
    mg = mg[raw.columns]
    raw = pd.concat([raw, cg, mg], ignore_index=True)
    frames = []
    for ds, method, ch in PARAM_PANELS:
        g = raw[(raw["dataset"] == ds) & (raw["method"] == method)].copy()
        allowed = ALPHAS if method == "mRMR" else BINS
        g = g[g["param"].isin(allowed)].sort_values("param").reset_index(drop=True)
        g["pos"] = np.arange(len(g))
        g["default"] = np.isclose(g["param"], PARAM_DEFAULT[method]).astype(int)
        g["panel"] = ch
        g["method"] = method
        g["dataset"] = ds
        frames.append(g[["panel", "dataset", "method", "param", "pos",
                         "CAC", "TA", "default"]])
    save_data("si-fig16", None, pd.concat(frames, ignore_index=True))
    return [data_name("si-fig16")]


# ---------------------------------------------------------------------------
# SI figures
# ---------------------------------------------------------------------------
def prep_si_fig14():
    rows = []
    for task in S.TASKS:
        for ds in S.DATASETS[task]:
            f = path(RES, ds, "summary_%s_cac.csv" % ds)
            if not os.path.exists(f):
                continue
            s = read(f)
            # Scope: PRIMARY FSR<=50% (first five k levels) for every asset
            # except main-fig4, which is explicitly the 10-90% FULLFSR trend.
            s = s[s["k"].isin(primary_k(ds, task))]
            s["m"] = s["metric"].map(norm_method)
            ks = sorted(s.k.unique())
            sup = S.sup_set(task)
            piv = s.pivot_table(index="k", columns="m", values="CACsp_mean")
            for i, k in enumerate(ks):
                fsr = 10.0 * (i + 1)
                for m in piv.columns:
                    rows.append(dict(dataset=ds, display=S.DS_DISPLAY[ds],
                                     task=task, k=int(k), fsr_pct=fsr,
                                     series=m, cac=float(piv.loc[k, m]),
                                     role="method_sup" if m in sup else "method_uns"))
                sm = piv.loc[k, [c for c in piv.columns if c in sup]]
                um = piv.loc[k, [c for c in piv.columns if c not in sup]]
                rows.append(dict(dataset=ds, display=S.DS_DISPLAY[ds],
                                 task=task, k=int(k), fsr_pct=fsr,
                                 series="__sup_mean__",
                                 cac=float(sm.mean()) if len(sm) else np.nan,
                                 role="mean_sup"))
                rows.append(dict(dataset=ds, display=S.DS_DISPLAY[ds],
                                 task=task, k=int(k), fsr_pct=fsr,
                                 series="__uns_mean__", cac=float(um.mean()),
                                 role="mean_uns"))
    save_data("si-fig5", None, pd.DataFrame(rows))
    return [data_name("si-fig5")]


def prep_si_fig15():
    """Per-dataset CAC-FSR curves with that dataset's own DC contribution.

    Scope and matrices are those of analysis/stability.py: the first five PRIMARY
    k levels, criteria read from summary_<ds>_cac.csv, synthetic sets excluded
    (real_datasets).  At every level the criteria are ranked by CAC inside each
    dataset and a dataset is scored by its mean Spearman correlation with the
    other datasets of the same task, keeping only the criteria present in all of
    them.  Averaged over the five levels this is exactly the per-block term of
    Kendall's W: the dataset mean equals (m*W-1)/(m-1), so the panel value states
    how much that dataset contributes to the reported DC.
    """
    from scipy.stats import spearmanr

    cells, rows = {}, []
    for task in S.TASKS:
        for ds in S.DATASETS[task]:
            if ds.startswith("syn_"):
                continue          # the two synthetic sets belong to the S2 validity run
            f = path(RES, ds, "summary_%s_cac.csv" % ds)
            if not os.path.exists(f):
                continue
            s = read(f)
            s = s[s["k"].isin(primary_k(ds, task))]
            s["m"] = s["metric"].map(norm_method)
            piv = s.pivot_table(index="k", columns="m", values="CACsp_mean")
            sup = S.sup_set(task)
            for i, k in enumerate(sorted(piv.index)):
                fsr = 10.0 * (i + 1)
                for m in piv.columns:
                    cells[(ds, fsr, m)] = float(piv.loc[k, m])
                    rows.append(dict(dataset=ds, display=S.DS_DISPLAY[ds], task=task,
                                     k=int(k), fsr_pct=fsr, series=m,
                                     cac=float(piv.loc[k, m]),
                                     role="method_sup" if m in sup else "method_uns"))
                sm = piv.loc[k, [c for c in piv.columns if c in sup]]
                um = piv.loc[k, [c for c in piv.columns if c not in sup]]
                rows.append(dict(dataset=ds, display=S.DS_DISPLAY[ds], task=task,
                                 k=int(k), fsr_pct=fsr, series="__sup_mean__",
                                 cac=float(sm.mean()) if len(sm) else np.nan,
                                 role="mean_sup"))
                rows.append(dict(dataset=ds, display=S.DS_DISPLAY[ds], task=task,
                                 k=int(k), fsr_pct=fsr, series="__uns_mean__",
                                 cac=float(um.mean()), role="mean_uns"))

    df = pd.DataFrame(rows)
    rho = {}
    for task in S.TASKS:
        for fsr in (10.0, 20.0, 30.0, 40.0, 50.0):
            sub = df[(df.task == task) & (df.fsr_pct == fsr)
                     & df.role.isin(["method_sup", "method_uns"])]
            if sub.empty:
                continue
            mat = sub.pivot_table(index="dataset", columns="series", values="cac")
            mat = mat.dropna(axis=1, how="any").dropna(axis=0, how="any")
            if mat.shape[0] < 3 or mat.shape[1] < 3:
                continue
            rk = mat.rank(axis=1)          # per-dataset criterion order, ties averaged
            for ds in rk.index:
                others = rk.drop(index=ds)
                r = np.mean([spearmanr(rk.loc[ds], others.loc[o])[0]
                             for o in others.index])
                rho.setdefault(ds, []).append(float(r))
    df["rho"] = df.dataset.map(lambda s: float(np.mean(rho[s])) if s in rho else np.nan)

    save_data("si-fig4", None, df)
    for task in S.TASKS:
        v = df[df.task == task].drop_duplicates("dataset").rho
        print("  %-15s mean rho = %.3f  median = %.3f  (n=%d, range %.3f-%.3f)"
              % (task, v.mean(), v.median(), len(v), v.min(), v.max()))
    return [data_name("si-fig4")]


def prep_si_fig17_retired():
    vals = {}
    for ds in S.ALL_DS:
        if ds.startswith("syn_"):
            continue          # real datasets only, same scope as main-fig3
        f = path(RES, ds, "summary_%s_rbp.csv" % ds)
        if not os.path.exists(f):
            continue
        task = S.task_of(ds)
        s = read(f)
        s = s[s["k"].isin(primary_k(ds, task))]
        s["m"] = s["method"].map(norm_method)
        for m, g in s.groupby("m"):
            vals.setdefault(m, []).append(float(g["RBP_mean"].mean()))
    rows = []
    for m in S.order_methods(vals.keys()):
        v = np.array(vals[m], dtype=float)
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        iqr = q3 - q1
        inside = v[(v >= q1 - 1.5 * iqr) & (v <= q3 + 1.5 * iqr)]
        rows.append(dict(method=m, x=S.METHOD_ORDER.index(m),
                         supervised=int(m in S.SUPER_CLS),
                         q1=float(q1), med=float(med), q3=float(q3),
                         wlo=float(inside.min()), whi=float(inside.max()),
                         n=len(v)))
    x_all = [r["x"] for r in rows]
    for r in rows:
        r["x_min"], r["x_max"] = min(x_all), max(x_all)
    save_data("si-fig17", None, pd.DataFrame(rows))
    return [data_name("si-fig17")]


# ---------------------------------------------------------------------------
# registry
# ---------------------------------------------------------------------------
def prep_si_fig8():
    """S7 permutation null: 500 shuffles of the method label, per task and unit.

    The decomposition is the archived one (vardecomp_mech.py, run of 2026-12-03);
    only the method label is shuffled inside every (dataset, FSR band, model)
    block, so whatever share rides on "being method X" must fall back to the
    scale of the shuffle noise.  Both units (CAC, TA) are read back from
    that run, never recomputed here, so the plotted values are exactly the ones
    the text and Table S12 quote.
    """
    METRICS = ["CAC", "ACC"]
    summ = read(path(RES, "vardecomp_mech_perm.csv"))
    dist = read(path(RES, "vardecomp_mech_perm_dist.csv"))
    summ = summ[summ["metric"].isin(METRICS)].copy()
    dist = dist[dist["metric"].isin(METRICS)].copy()
    torder = {t: i for i, t in enumerate(S.TASKS)}
    for d in (summ, dist):
        d["row"] = d["task"].map(torder)
        d["task_name"] = d["task"].map(dict(zip(S.TASKS, S.TNAMES)))
        d["colour"] = d["task"].map(S.TASK_COLS)
    summ["excess"] = summ["obs_method_pct"] / summ["perm_p99"]
    summ["p_label"] = summ["p_value"].map(
        lambda v: "p < 0.002" if v < 1.0 / 501.0 else "p = %.3f" % v)
    summ = summ.sort_values(["metric", "row"])

    # Ridgeline input: kernel density of log10(share) on a common grid, normalised
    # to its own maximum so every ridge has the same height regardless of n.
    from scipy.stats import gaussian_kde
    grid_log = np.linspace(-2.2, 1.1, 300)
    rows = []
    for (metric, task), g in dist.groupby(["metric", "task"]):
        v = np.log10(np.clip(g.perm_method_pct.to_numpy(float), 10 ** -2.4, None))
        dens = gaussian_kde(v, bw_method=0.32)(grid_log)
        dens = dens / dens.max()
        for gl, dd in zip(grid_log, dens):
            rows.append(dict(metric=metric, task=task, row=int(torder[task]),
                             share=float(10 ** gl), density=float(dd)))
    dens_df = pd.DataFrame(rows)
    save_data("si-fig14", "summary", summ)
    save_data("si-fig14", "null", dist)
    save_data("si-fig14", "density", dens_df)


def prep_si_fig5():
    """CAC recomputed with balanced accuracy and macro-F1 as the task target.

    Source: the 2026-12-06 rebuild, results/metric_cac/
    (11 classification datasets x 30 methods x 9 k x 5 models = 14,850 cells
    per metric, derived from the raw-prediction cache; nothing is refitted).
    The macro-F1 column is used as the F1 target, matching the caption.

    Two levels are produced:
      points : method-level CAC, averaged over k and models (330 rows)
      gap    : dataset-level OA - bACC and OA - macro-F1, with a 95% interval
               from 1000 bootstrap resamples of the 30 method-level values
    """
    src = path(S.SI_E05, "results", "metric_cac", "cac_metrics_gap.csv")
    u = read(path(S.SI_E05, "results", "metric_cac", "cac_metrics_unit.csv"))
    u = u[u.metric == "OA"]
    pts = read(src).drop(columns=["cac_f1"]).rename(
        columns={"cac_oa": "cac_oa", "cac_bacc": "cac_bacc", "cac_macrof1": "cac_f1"})
    pts["method"] = pts["method"].map(norm_method)
    pts["ds_display"] = pts["dataset"].map(lambda d: S.DS_DISPLAY.get(d, d))
    pts = pts.drop_duplicates(["dataset", "method"]).sort_values(["dataset", "method"])

    rng = np.random.default_rng(20261205)
    rows = []
    for ds, g in pts.groupby("dataset"):
        oa = g.cac_oa.to_numpy(float)
        row = dict(dataset=ds, ds_display=S.DS_DISPLAY.get(ds, ds), n_method=len(g),
                   cac_oa=float(oa.mean()), cac_bacc=float(g.cac_bacc.mean()),
                   cac_f1=float(g.cac_f1.mean()))
        for label, col in (("bacc", "cac_bacc"), ("f1", "cac_f1")):
            d = oa - g[col].to_numpy(float)
            bs = np.array([d[rng.integers(0, d.size, d.size)].mean()
                           for _ in range(1000)])
            row["d_" + label] = float(d.mean())
            row["d_%s_lo" % label] = float(np.percentile(bs, 2.5))
            row["d_%s_hi" % label] = float(np.percentile(bs, 97.5))
        rows.append(row)
    gap = pd.DataFrame(rows).sort_values("d_bacc")
    gap["y"] = np.arange(len(gap))
    from scipy.stats import spearmanr
    meta = pd.DataFrame([
        dict(what="n_cells", value=float(len(u))),
        dict(what="n_points", value=float(len(pts))),
        dict(what="rho_oa_bacc", value=float(spearmanr(pts.cac_oa, pts.cac_bacc)[0])),
        dict(what="rho_oa_f1", value=float(spearmanr(pts.cac_oa, pts.cac_f1)[0])),
        dict(what="mean_gap_bacc", value=float(gap.d_bacc.mean())),
        dict(what="max_abs_gap_bacc",
             value=float((pts.cac_oa - pts.cac_bacc).abs().max())),
    ])
    save_data("si-fig7", "points", pts)
    save_data("si-fig7", "gap", gap)
    save_data("si-fig7", "meta", meta)


def prep_si_fig6():
    """Downstream tuning, one hyper-parameter set per cell (2026-12-05 run).

    Cell = (dataset, k, model): spambase and sonar, k = 6/12/18, SVM and RFC.
    Inside a cell the downstream model is tuned once on the training side
    (3-fold CV averaged over five probe subsets of the 200 random subsets),
    refitted, and applied to the same 200 subsets; identical to the default
    model in everything except that accuracy.  CAC and CAC-tuned therefore
    differ only in the per-subset accuracy that enters the correlation.

    Source: results/supplementary_analysis/tuned_cac/cac_tuned_long.csv
    (12 cells x 30 criteria = 360 rows).  Supervision family from
    results/overview.csv, so the colour split matches every other figure.
    """
    L = read(path(S.SI_E05, "results", "tuned_cac", "cac_tuned_long.csv"))
    ov = read(path(RES, "overview.csv"))
    ov = ov[ov.task == "classification"].drop_duplicates("method")
    sup = dict(zip(ov.method, ov.supervised.astype(int)))
    L["supervised"] = L["criterion"].map(sup).astype(int)
    L["delta"] = L["cac_tuned"] - L["cac_default"]
    L["ds_display"] = L["dataset"].map(lambda s: S.DS_DISPLAY.get(s, s))
    L["ds_order"] = L["dataset"].map({"spambase": 0, "sonar": 1})
    L = L.sort_values(["ds_order", "k", "model", "supervised", "criterion"])
    cols = ["dataset", "ds_display", "k", "model", "criterion", "supervised",
            "cac_default", "cac_tuned", "delta"]
    save_data("si-fig9", "points", L[cols].reset_index(drop=True))

    # Ridgeline input: one kernel density per supervision family on a shared
    # grid, scaled by a COMMON maximum so a wider group reads as flatter.
    grid = np.linspace(-0.30, 0.30, 301)
    curves, groups = [], []
    for s in (1, 0):
        v = L.loc[L.supervised == s, "delta"].to_numpy(float)
        d = gaussian_kde(v, bw_method=0.28)(grid)
        curves.append((s, d, v))
    dmax = max(float(d.max()) for _, d, _ in curves)
    dens_rows = []
    for s, d, v in curves:
        dn = d / dmax
        for xv, yv in zip(grid, dn):
            dens_rows.append(dict(supervised=s, delta=float(xv),
                                  density=float(yv)))
        groups.append(dict(supervised=s, n=int(v.size),
                           median=float(np.median(v)),
                           mean=float(v.mean()),
                           q25=float(np.percentile(v, 25)),
                           q75=float(np.percentile(v, 75)),
                           frac_abs_gt_0p05=float((np.abs(v) > 0.05).mean())))
    save_data("si-fig9", "density", pd.DataFrame(dens_rows))
    save_data("si-fig9", "groups", pd.DataFrame(groups))

    rho_all = spearmanr(L.cac_default, L.cac_tuned)[0]
    per_cell = L.groupby(["dataset", "k", "model"]).apply(
        lambda g: spearmanr(g.cac_default, g.cac_tuned)[0], include_groups=False)
    meta = pd.DataFrame([
        dict(what="n_points", value=float(len(L))),
        dict(what="n_cells", value=float(L.groupby(["dataset", "k", "model"]).ngroups)),
        dict(what="rho_all", value=float(rho_all)),
        dict(what="rho_sup", value=float(
            spearmanr(L.loc[L.supervised == 1, "cac_default"],
                      L.loc[L.supervised == 1, "cac_tuned"])[0])),
        dict(what="rho_unsup", value=float(
            spearmanr(L.loc[L.supervised == 0, "cac_default"],
                      L.loc[L.supervised == 0, "cac_tuned"])[0])),
        dict(what="rho_cell_median", value=float(per_cell.median())),
        dict(what="mean_abs_delta", value=float(L.delta.abs().mean())),
        dict(what="max_abs_delta", value=float(L.delta.abs().max())),
    ])
    save_data("si-fig9", "meta", meta)


def prep_si_fig18_retired():
    """Reading resolution of one (dataset, method, k) cell: test set vs subsets.

    Two independent noise terms are separated from the cached per-subset
    predictions (rawpred, q = 200) and the test-set size:
      se_sub   : standard error across the 200 held-out subsets (selection noise)
      se_binom : sqrt(p(1-p)/n_test) of the same accuracy (sampling noise)
    The resolution of a single reading is the larger of the two; two independent
    readings differ beyond noise only when |d| > sqrt(2) * SE.
    """
    cells = read(os.path.join(RES, "supplementary_analysis", "s9_cells.csv"))
    ts = read(os.path.join(RES, "supplementary_analysis", "s9_testset_se.csv"))
    ts = ts.sort_values("n_test").reset_index(drop=True)
    ts["y"] = np.arange(len(ts))
    ts["ds_display"] = ts["dataset"].map(lambda s: S.DS_DISPLAY.get(s, s))
    ts["two_reading"] = np.sqrt(2.0) * ts["se_binom"]
    overall = read(os.path.join(RES, "supplementary_analysis", "s9_overall.csv"))
    meta = pd.DataFrame([
        dict(what="n_dataset", value=float(len(ts))),
        dict(what="se_sub_median", value=float(ts.se_sub.median())),
        dict(what="se_binom_median", value=float(ts.se_binom.median())),
        dict(what="se_binom_min", value=float(ts.se_binom.min())),
        dict(what="se_binom_max", value=float(ts.se_binom.max())),
        dict(what="ratio_median", value=float((ts.se_binom / ts.se_sub).median())),
        dict(what="two_reading", value=float(np.sqrt(2.0) * ts.se_binom.median())),
        dict(what="n_cells", value=float(len(cells))),
    ])
    save_data("si-fig18", "testset", ts)
    save_data("si-fig18", "meta", meta)


def prep_si_fig7():
    """CAC resampling noise on sonar and spambase: split axis versus pool axis.

    Ported from the 2026-12-01 draft script (plot_noise_range_both.py) that had
    been kept outside the package, so this figure had no builder here.  Each
    method carries the baseline CAC from the production cache and the +-1 SD
    interval of sixteen split draws (seeds 42, 101-115) and sixteen pool draws
    (1001-1006 and 1100-1271); CAC is averaged over the three lowest k before
    the replicates are summarised.  Data come from the 2026-12-09 campaign, in
    which both axes were recomputed under one implementation.
    """
    import glob
    import sys as _sys

    _sys.path.insert(0, path(S.EXP, "analysis"))
    from common import ID2DISP, SUPER_CLS

    KS = [6, 12, 18]
    SV = path(S.SI_E07, "resampling_campaign")
    specs = [
        dict(ds="sonar", tag="a", title="CAC resampling noise \u2014 sonar",
             sub="p = 60, n$_{test}$ = 125",
             prod=path(RES, "sonar", "summary_sonar_cac.csv"),
             split=sorted(glob.glob(path(SV, "data", "sonar_split", "*",
                                         "cac_replicate_sonar_s*.csv"))),
             pool=sorted(glob.glob(path(SV, "data", "sonar_pool", "*",
                                        "cac_pool_axis_sonar.csv"))),
             seeds=None),
        dict(ds="spambase", tag="b", title="CAC resampling noise \u2014 spambase",
             sub="p = 57, n$_{test}$ = 2,761",
             prod=path(RES, "spambase", "summary_spambase_cac.csv"),
             split=sorted(glob.glob(path(SV, "data", "spambase_split", "*",
                                         "cac_replicate_spambase_s*.csv"))),
             pool=sorted(glob.glob(path(SV, "data", "spambase_pool", "*",
                                        "cac_pool_axis_spambase.csv"))),
             seeds=None),
    ]

    def reps(paths, repcol, seeds=None):
        frames = []
        for p in paths:
            d = pd.read_csv(p, encoding="utf-8-sig").rename(
                columns={"cac_sp_mean": "CACsp_mean"})
            d["metric"] = d["method"].map(lambda s: ID2DISP.get(s, s))
            d = d[d.k.isin(KS)]
            if seeds is not None:
                d = d[d[repcol].isin(seeds)]
            frames.append(d)
        return (pd.concat(frames, ignore_index=True)
                .groupby([repcol, "metric"])["CACsp_mean"].mean().unstack())

    base, sp, po = {}, {}, {}
    for spec in specs:
        prod = pd.read_csv(spec["prod"], encoding="utf-8-sig")
        prod["metric"] = prod["metric"].replace({"MRMR": "mRMR"})
        base[spec["ds"]] = prod[prod.k.isin(KS)].groupby("metric")["CACsp_mean"].mean()
        sp[spec["ds"]] = reps(spec["split"], "seed", spec["seeds"])
        po[spec["ds"]] = reps(spec["pool"], "pool")

    present = set(base["sonar"].index) & set(base["spambase"].index)
    methods = S.order_methods(list(present))

    rows = []
    for spec in specs:
        ds = spec["ds"]
        for m in methods:
            sd = sp[ds][m].dropna() if m in sp[ds].columns else pd.Series(dtype=float)
            pd_ = po[ds][m].dropna() if m in po[ds].columns else pd.Series(dtype=float)
            rows.append(dict(
                dataset=ds, tag=spec["tag"], title=spec["title"],
                subtitle=spec["sub"], method=m,
                supervised=int(m in SUPER_CLS),
                base=float(base[ds].get(m, np.nan)),
                split_mean=float(sd.mean()) if sd.size else np.nan,
                split_sd=float(sd.std(ddof=1)) if sd.size > 1 else np.nan,
                split_n=int(sd.size),
                pool_mean=float(pd_.mean()) if pd_.size else np.nan,
                pool_sd=float(pd_.std(ddof=1)) if pd_.size > 1 else np.nan,
                pool_n=int(pd_.size)))
    save_data("si-fig13", None, pd.DataFrame(rows))
    return [data_name("si-fig13")]


PREP_FUNCS = {
    "main-fig1": prep_main_fig1, "main-fig2": prep_main_fig2,
    "main-fig3": prep_main_fig3, "main-fig4": prep_main_fig4,
    "main-fig5": prep_main_fig5,
    "ed-fig1": prep_ed_fig1, "ed-fig2": prep_ed_fig2,
    "ed-fig3": prep_ed_fig3,
    "ed-fig4": prep_ed_fig4,
    "si-fig2": prep_si_fig1, "si-fig3": prep_si_fig2,
    "si-fig4": prep_si_fig15, "si-fig5": prep_si_fig3,
    "si-fig6": prep_si_fig4, "si-fig7": prep_si_fig5,
    "si-fig9": prep_si_fig6, "si-fig13": prep_si_fig7,
    "si-fig14": prep_si_fig8, "si-fig15": prep_si_fig9,
    "si-fig16": prep_si_fig13,
}
