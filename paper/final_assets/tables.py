# -*- coding: utf-8 -*-
"""CSV table builders for final_assets.

One function per table.  Tables are the deliverable themselves (CSV only); the
plot-ready data behind FIGURES lives in prep.py / data/.  Every function can be
called on its own from build.py, e.g. ``python build.py ed-table3``.
"""
from __future__ import annotations

import os
import re
import zipfile
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd

import style as S
import prep as P

NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
T = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t"


def read_xlsx(path):
    """Minimal xlsx reader (no openpyxl in the venv): shared strings + sheet1."""
    z = zipfile.ZipFile(path)
    shared = []
    if "xl/sharedStrings.xml" in z.namelist():
        root = ET.fromstring(z.read("xl/sharedStrings.xml"))
        for si in root.findall("m:si", NS):
            shared.append("".join(t.text or "" for t in si.iter(T)))
    root = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
    out = []
    for row in root.findall(".//m:sheetData/m:row", NS):
        cells = {}
        for c in row.findall("m:c", NS):
            col = re.match(r"[A-Z]+", c.get("r")).group()
            v = c.find("m:v", NS)
            isel = c.find("m:is", NS)
            if c.get("t") == "s" and v is not None:
                val = shared[int(v.text)]
            elif c.get("t") == "inlineStr" and isel is not None:
                val = "".join(x.text or "" for x in isel.iter(T))
            elif v is not None:
                val = v.text
            else:
                val = ""
            cells[col] = val
        if cells:
            cols = sorted(cells, key=lambda x: (len(x), x))
            out.append([cells[c] for c in cols])
    return out


def copy_csv(src, item, rename=None):
    df = P.read(src)
    if rename:
        df = df.rename(columns=rename)
    return P.save_table(item, df)


# ---------------------------------------------------------------------------
# main-text tables
# ---------------------------------------------------------------------------
def build_ed_table1():
    """Table 1: 24 datasets, 5 columns.  Dorothea -> Ovarian Cancer (P0-1)."""
    rows = read_xlsx(os.path.join(S.PAPER_MAIN, "Table1.xlsx"))
    header, body = rows[0], rows[1:]
    out = []
    for r in body:
        if r[0] == "Dorothea":
            # X (253, 15154), 2 classes: fseval/datasets.py::ovarian, OpenML 22112159
            r = ["Ovarian Cancer", "classification", "253", "15154", "2"]
        out.append(dict(zip(header, r)))
    df = pd.DataFrame(out)[header]
    return P.save_table("ed-table1", df)


def build_ed_table2():
    """Table 2: 30 methods in METHOD_ORDER, 6 columns."""
    src = P.read(os.path.join(S.PAPER_SUPP,
                              "supplementary_table_T2_methods_overview.csv"))
    src["key"] = src.method_id.map(P.norm_method)
    src["rank"] = src.key.map(S.method_rank)
    src = src.sort_values("rank").reset_index(drop=True)
    df = pd.DataFrame({
        "No.": np.arange(1, len(src) + 1),
        "Algorithm": src.display_name,
        "Category": src.category,
        "Mechanism": src.mechanism,
        "Citation": src.citation,
        "Open source availability": src.open_source_availability,
    })
    return P.save_table("ed-table2", df)


def build_ed_table3():
    """Table 3: method-level RBP, recomputed from the CURRENT rbp_values.csv."""
    rbp = P.read(os.path.join(S.RES, "rbp_values.csv"))
    rbp["m"] = rbp["method"].map(P.norm_method)
    m = rbp.groupby(["task", "m"])["rbp"].mean().reset_index()
    rows = []
    for meth in S.METHOD_ORDER:
        row = {"Algorithm": meth}
        for task in S.TASKS:
            b = m[(m.task == task) & (m.m == meth)]["rbp"]
            row[task.capitalize()] = float(b.iloc[0]) if len(b) else np.nan
        rows.append(row)
    return P.save_table("ed-table3", pd.DataFrame(rows))


# ---------------------------------------------------------------------------
# Extended Data tables
# ---------------------------------------------------------------------------
def build_si_table24():
    """ED Table 1: 90 within-(dataset,k) cells + the L0-L5 bias ladder.

    Covers the 11 classification and 7 regression datasets, matching
    ed-fig3 a/b.
    """
    c = P.read(os.path.join(S.CORR, "within_dk_cells.csv"))
    ordered = S.CLS_DS + list(S.DATASETS["regression"])
    c["order"] = c.dataset.map({d: i for i, d in enumerate(ordered)})
    c = c.sort_values(["order", "k_rank"]).drop(columns="order")
    cells = pd.DataFrame({
        "Dataset": c.dataset.map(S.DS_DISPLAY).fillna(c.dataset),
        "k rank": c.k_rank,
        "k": c.k,
        "n methods": c.n_methods,
        "rho (all 30)": c.rho_all,
        "Kendall tau": c.tau_all,
        "rho (group-centred)": c.rho_group_centered,
        "rho (supervised)": c.rho_supervised,
        "rho (unsupervised)": c.rho_unsupervised,
        "rho (CAC vs RBP)": c.rho_cac_rbp,
        "Mean task accuracy": c.ta_mean,
        "Mean CAC": c.cac_mean,
    })
    p1 = P.save_table("si-table24", cells)
    ladder = P.read(os.path.join(S.CORR, "within_dk_summary.csv"))
    p2 = P.save_table("si-table24__ladder", ladder)
    return [p1, p2]


def build_si_table25():
    """ED Table 2: CMIM binning robustness check on three datasets."""
    out = []
    # Heart Disease (single-case demonstration)
    boot = P.read(os.path.join(S.CMIM, "cmim_bins_bootstrap.csv"))
    ana = P.read(os.path.join(S.CMIM, "cmim_bins_analysis.csv")).set_index("k")
    mech = P.read(os.path.join(S.CMIM, "cmim_bins_mechanism.csv"))
    rows_per_3 = float(mech[mech.n_bins == 3]["rows_per_triple_bin"].iloc[0])
    for _, r in boot.iterrows():
        k = int(r.k)
        d = float(r.delta_point)
        p = float(r.p_two_sided)
        out.append(dict(dataset="Heart Disease", n_test=179, k=k,
                        auto_bins=3, cac_max_bins=int(ana.loc[k, "n_bins_max_CAC"]),
                        delta_TA_vs_fixed_10=d, ci_low=float(r.ci_low),
                        ci_high=float(r.ci_high), p_two_sided=p,
                        significant=bool(p < 0.05),
                        verdict=_verdict(d, p), rows_per_triple_bin=rows_per_3))
    # Sonar / Spambase (robustness check)
    ma = P.read(os.path.join(S.CMIM, "cmim_bins_multi_analysis.csv"))
    mb = P.read(os.path.join(S.CMIM, "cmim_bins_multi_bootstrap.csv"))
    mb = mb[mb.contrast == "maxCAC_vs_fixed=10"].set_index(["dataset", "k"])
    for _, r in ma.iterrows():
        key = (r.dataset, int(r.k))
        if key not in mb.index:
            continue
        b = mb.loc[key]
        d, p = float(b.delta_point), float(b.p_two_sided)
        out.append(dict(dataset=r.dataset.capitalize(), n_test=int(r.n_test),
                        k=int(r.k), auto_bins=int(r.auto_bins),
                        cac_max_bins=int(r.n_bins_max_CAC),
                        delta_TA_vs_fixed_10=d, ci_low=float(b.ci_low),
                        ci_high=float(b.ci_high), p_two_sided=p,
                        significant=bool(p < 0.05),
                        verdict=_verdict(d, p),
                        rows_per_triple_bin=float(r.rows_per_triple_bin_at_CACmax)))
    df = pd.DataFrame(out).sort_values(["dataset", "k"]).reset_index(drop=True)
    return P.save_table("si-table25", df)


def _verdict(delta, p):
    if p >= 0.05:
        return "n.s."
    return "positive" if delta > 0 else "negative (boundary failure)"


# ---------------------------------------------------------------------------
# SI tables (independent CSV files, numbered si-table1 ... si-table15)
# ---------------------------------------------------------------------------
def _compute_supplementary_table1():
    """Supplementary Table 1: Friedman test + Nemenyi post hoc, all tasks, CAC and TA.

    Datasets are blocks, methods are treatments; ranks are the mean over
    datasets of the within-dataset rank (1 = most consistent).  The critical
    difference is Demšar's CD at alpha = 0.05, q_alpha * sqrt(k(k+1)/(6N)),
    with q_alpha = Q(0.05, k, inf) / sqrt(2).  Nemenyi pairs are only counted
    when the global Friedman null is rejected (clustering: p > 0.05).
    """
    from scipy.stats import friedmanchisquare

    rows = []
    for task in S.TASKS:
        dss = [d for d in S.DATASETS[task] if not d.startswith("syn_")]
        for metric, build in (("CAC", P.cac_matrix), ("TA", P.ta_matrix)):
            mat = build(task, datasets=dss).set_index("method")
            mat = mat.dropna(axis=1, how="all").dropna(axis=0, how="all")
            n, k = mat.shape[1], mat.shape[0]
            rk = mat.rank(axis=0, ascending=False, method="average").mean(axis=1)
            chi2, p = friedmanchisquare(*[mat.loc[m].to_numpy() for m in mat.index])
            f_id = (n - 1) * chi2 / (n * (k - 1) - chi2)
            cd = P._q_student(k) * np.sqrt(k * (k + 1) / (6.0 * n))
            ms = list(mat.index)
            sup = {m for m in ms if P._is_supervised(m, task)}
            n_cross = len(sup) * (k - len(sup))
            n_within = len(sup) * (len(sup) - 1) // 2 + (k - len(sup)) * (k - len(sup) - 1) // 2
            sig = cross = within = 0
            if p < 0.05:
                for i in range(k):
                    for j in range(i + 1, k):
                        if abs(rk[ms[i]] - rk[ms[j]]) > cd:
                            sig += 1
                            if (ms[i] in sup) != (ms[j] in sup):
                                cross += 1
                            else:
                                within += 1
            if p >= 0.05:
                sig_txt = cross_txt = within_txt = "n.s."
            else:
                sig_txt = "%d/%d" % (sig, k * (k - 1) // 2)
                cross_txt = "%d/%d" % (cross, n_cross) if n_cross else "—"
                within_txt = "%d/%d" % (within, n_within)
            rows.append({
                "Task": task.capitalize(),
                "Metric": metric,
                "Methods": k,
                "Datasets": n,
                "Friedman chi2": round(float(chi2), 2),
                "Friedman F": round(float(f_id), 2),
                "p": "%.1e" % p if p < 1e-3 else "%.2f" % p,
                "CD (alpha = 0.05)": round(float(cd), 2),
                "Significant pairs": sig_txt,
                "Supervised-unsupervised": cross_txt,
                "Within-group": within_txt,
            })
    return P.save_table("Supplementary-Table 1", pd.DataFrame(rows))



def build_supplementary_table1():
    """Supplementary Table 1; fall back to the shipped copy if cache is absent."""
    try:
        return _compute_supplementary_table1()
    except Exception as exc:
        src = os.path.join(getattr(S, "PRECOMPUTED", ""), "tables",
                           "Supplementary-Table 1.csv")
        if not os.path.exists(src):
            raise
        import shutil
        os.makedirs(S.TABLEDIR, exist_ok=True)
        dst = os.path.join(S.TABLEDIR, "Supplementary-Table 1.csv")
        shutil.copyfile(src, dst)
        print("WARNING: recompute failed (%s: %s); copied shipped %s"
              % (type(exc).__name__, exc, src), flush=True)
        return dst


def build_si_table2():
    return copy_csv(os.path.join(S.PAPER_SUPP,
                                 "supplementary_table_T2_methods_overview.csv"),
                    "si-table2")


def build_si_table3():
    return P.save_table("si-table3", P.cac_matrix("classification", display_columns=True))


def build_si_table4():
    return P.save_table("si-table4", P.cac_matrix("regression", display_columns=True))


def build_si_table5():
    return P.save_table("si-table5", P.cac_matrix("clustering", display_columns=True))


def build_si_table6():
    return P.save_table("si-table6", P.rbp_matrix("classification", display_columns=True))


def build_si_table7():
    return P.save_table("si-table7", P.rbp_matrix("regression", display_columns=True))


def build_si_table8():
    return P.save_table("si-table8", P.rbp_matrix("clustering", display_columns=True))


def build_si_table9():
    return copy_csv(os.path.join(S.PAPER_SUPP,
                                 "supplementary_table_T5_experiment_configuration.csv"),
                    "si-table9")


def build_si_table10():
    """Friedman + Nemenyi, recomputed from current production CAC matrices."""
    ranks, summ = P.friedman_rank_table()
    lookup = {(r.task, r.method): r.mean_rank for r in ranks.itertuples()}
    rows = []
    for r in summ.itertuples():
        task = r.task
        ms = [x.method for x in ranks[ranks.task == task].itertuples()]
        cnt = {"sup_uns": [0, 0], "sup_sup": [0, 0], "uns_uns": [0, 0]}
        # family flag from the rank table (resolves the regression ReliefF alias)
        sup = set(ranks.loc[(ranks.task == task) & (ranks.supervised == 1), "method"])
        sig_total = 0
        for i in range(len(ms)):
            for j in range(i + 1, len(ms)):
                key = ("sup_uns" if (ms[i] in sup) != (ms[j] in sup)
                       else ("sup_sup" if ms[i] in sup else "uns_uns"))
                cnt[key][1] += 1
                if abs(lookup[(task, ms[i])] - lookup[(task, ms[j])]) > r.CD:
                    sig_total += 1
                    cnt[key][0] += 1
        rows.append(dict(task=task, n_datasets=r.n_datasets,
                         n_methods=r.n_methods,
                         friedman_chi2=r.friedman_chi2, friedman_F=r.friedman_F,
                         friedman_p=r.friedman_p, df1=r.df1, df2=r.df2,
                         CD=r.CD, sig_pairs_total=sig_total,
                         total_pairs=len(ms) * (len(ms) - 1) // 2,
                         sig_sup_uns=cnt["sup_uns"][0],
                         pairs_sup_uns=cnt["sup_uns"][1],
                         sig_sup_sup=cnt["sup_sup"][0],
                         pairs_sup_sup=cnt["sup_sup"][1],
                         sig_uns_uns=cnt["uns_uns"][0],
                         pairs_uns_uns=cnt["uns_uns"][1]))
    return P.save_table("si-table10", pd.DataFrame(rows))


def build_si_table11():
    return copy_csv(os.path.join(S.PAPER_SUPP,
                                 "supplementary_table_T8_synthetic_fr_cac.csv"),
                    "si-table11")


def build_si_table12():
    """Eight-factor variance decomposition (current production values)."""
    vd = P.read(os.path.join(S.RES, "vardecomp_mech_pairs_full.csv"))
    perm = P.read(os.path.join(S.RES, "vardecomp_mech_perm.csv"))
    pm = {(r.task, r.metric): r for r in perm.itertuples()}
    rows = []
    for r in vd.itertuples():
        p = pm.get((r.task, r.metric))
        rows.append(dict(
            Task=r.task.capitalize(), Metric=r.metric,
            **{"A (%)": r.method_pct, "D (%)": r.dataset_pct,
               "R (%)": r.fsr_pct, "M (%)": r.model_pct,
               "A\u00d7D (%)": r.md_pct, "A\u00d7R (%)": r.mf_pct,
               "A\u00d7M (%)": r.mm_pct,
               "Residual (%)": r.df_pct + r.dm_pct + r.fm_pct + r.high_order_pct,
               "Perm obs (%)": p.obs_method_pct if p else np.nan,
               "Perm p99 (%)": p.perm_p99 if p else np.nan,
               "p-value": p.p_value if p else np.nan}))
    return P.save_table("si-table12", pd.DataFrame(rows))


def build_si_table13():
    return copy_csv(os.path.join(S.PAPER_SUPP, "Table_Exp3_S1.csv"), "si-table13")


def build_si_table14():
    return copy_csv(os.path.join(S.PAPER_SUPP, "Table_Exp3_S2.csv"), "si-table14")


def build_si_table15():
    return copy_csv(os.path.join(S.PAPER_SUPP, "Table_Exp3_S3.csv"), "si-table15")


# ---------------------------------------------------------------------------
# registry
# ---------------------------------------------------------------------------
TABLE_FUNCS = {
    "ed-table1": build_ed_table1, "ed-table2": build_ed_table2,
    "ed-table3": build_ed_table3,
    "Supplementary-Table 1": build_supplementary_table1,
}
