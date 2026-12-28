"""Evaluation: CAC (direction-corrected Spearman/Kendall), RBP (random-baseline percentile), Kendall W.

Formulas match the original featureevaluation.py:
    CAC(m, c) = d_m * rho(acc[:, c], l_m(S)), d_m in {+1,-1} = direction of l_m
    RBP(m, c) = 100 * P_random(acc_fs < acc) (empirical percentile in the random-baseline dist, 0-100)
Kendall W (inter-model agreement) uses the tie-corrected standard form:
    W = 12*S / (m^2*(n^3-n) - m*sum(T_i))
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr, rankdata


def compute_cac(accs: np.ndarray, metrics: np.ndarray, directions=None):
    """CAC: direction-corrected Spearman/Kendall per (model, metric), with p-values.
    
    CAC(m, c) = d_m * rho(acc[:, c], l_m(S)), d_m in {+1,-1} = direction of l_m
    (+1 if larger is better, -1 if smaller). No absolute value: rho=+1 and -1 mean
    full agreement / full disagreement; the sign carries direction.
    accs: (q, n_models), metrics: (q, n_fsf); returns (sp, kd, sp_p, kd_p), each (n_models, n_fsf).
    """
    n_models, n_fsf = accs.shape[1], metrics.shape[1]
    if directions is None:
        directions = np.ones(n_fsf)
    directions = np.asarray(directions, dtype=float).reshape(1, n_fsf)
    sp = np.zeros((n_models, n_fsf)); kd = np.zeros((n_models, n_fsf))
    sp_p = np.zeros((n_models, n_fsf)); kd_p = np.zeros((n_models, n_fsf))
    for c in range(n_models):
        for m in range(n_fsf):
            kc, kp = kendalltau(accs[:, c], metrics[:, m])
            sc, sp_ = spearmanr(accs[:, c], metrics[:, m])
            kd[c, m], kd_p[c, m] = directions[0, m] * kc, kp
            sp[c, m], sp_p[c, m] = directions[0, m] * sc, sp_
    return sp, kd, sp_p, kd_p



def compute_rbp(fs_accs: np.ndarray, random_accs: np.ndarray) -> np.ndarray:
    """RBP (Random-Baseline Percentile): empirical percentile (0-100) of method acc in the random-baseline dist.
    
    pct = 100 * (#random < acc + 0.5 * #random == acc) / n_random, per model column;
    ties count half. RBP ~50 means median random-selection accuracy; ->100 (->0)
    means systematically better (worse) than the random baseline.
    """
    n = random_accs.shape[0]
    out = np.zeros_like(fs_accs, dtype=float)
    for col in range(fs_accs.shape[1]):
        dist = np.sort(random_accs[:, col])
        x = fs_accs[:, col]
        less = np.searchsorted(dist, x, side="left")          # #random < x
        lesseq = np.searchsorted(dist, x, side="right")       # #random <= x
        out[:, col] = 100.0 * (less + 0.5 * (lesseq - less)) / n
    return out


def kendall_w(matrix: np.ndarray) -> float:
    """Tie-corrected Kendall concordance W. matrix shape (n_subjects, n_raters): rows = subjects, cols = raters."""
    mat = np.asarray(matrix, dtype=float)
    n_subjects, n_raters = mat.shape
    ranks = np.array([rankdata(mat[:, j]) for j in range(n_raters)]).T  # (subjects, raters)
    R = ranks.sum(axis=1)                # rank sum per subject (over raters)
    S = np.sum((R - R.mean()) ** 2)
    denom = n_raters ** 2 * (n_subjects ** 3 - n_subjects)
    T = 0.0
    for j in range(n_raters):            # tie correction: count per rater column
        _, counts = np.unique(ranks[:, j], return_counts=True)
        T += np.sum(counts ** 3 - counts)
    denom -= n_raters * T
    if denom <= 0:
        return float("nan")
    return float(12 * S / denom)


# ----------------------------------------------------------------------
# Result output
# ----------------------------------------------------------------------
CAC_LONG_COLUMNS = ["k", "metric", "direction", "model",
                    "cac_spearman", "cac_kendall", "spearman_p", "kendall_p"]
RBP_LONG_COLUMNS = ["k", "method", "model", "acc_raw", "rbp"]


def cac_long_rows(k, model_names, fsf_names, sp, kd, sp_p, kd_p, directions=None):
    """CAC long-table rows for one (k, q); run_evaluate rewrites the whole table."""
    rows = []
    if directions is None:
        directions = np.ones(len(fsf_names))
    for m, fsf in enumerate(fsf_names):
        for c, mdl in enumerate(model_names):
            rows.append({"k": k, "metric": fsf, "direction": int(directions[m]), "model": mdl,
                         "cac_spearman": sp[c, m], "cac_kendall": kd[c, m],
                         "spearman_p": sp_p[c, m], "kendall_p": kd_p[c, m]})
    return rows


def write_cac_sensitivity(result_dir, dataset, task, model_names, fsf_names,
                         k_levels, q_sensitivity, cac_cache: dict, directions=None):
    """q-sensitivity long table: rows=(q, k, model, metric), cols=CAC stats.
    
    cac_cache[q][k] = (sp, kd, sp_p, kd_p), each (n_models, n_fsf).
    """
    if directions is None:
        directions = np.ones(len(fsf_names))
    rows = []
    for q in q_sensitivity:
        for k in k_levels:
            sp, kd, sp_p, kd_p = cac_cache[q][k]
            for m, fsf in enumerate(fsf_names):
                for c, mdl in enumerate(model_names):
                    rows.append({"q": q, "k": k, "metric": fsf, "direction": int(directions[m]),
                                 "model": mdl,
                                 "cac_spearman": sp[c, m], "cac_kendall": kd[c, m],
                                 "spearman_p": sp_p[c, m], "kendall_p": kd_p[c, m]})
    df = pd.DataFrame(rows)
    path = os.path.join(result_dir, f"cac_sensitivity_{dataset}.csv")
    df.to_csv(path, index=False)
    return path


def write_rbp_sensitivity(result_dir, dataset, task, model_names, method_ids,
                         k_levels, q_sensitivity, rbp_cache: dict):
    """q-sensitivity RBP long table: rows=(q, k, method, model), cols=RBP and raw acc.
    
    rbp_cache[q][k] = (fs_accs, base_q, meth_done).
    """
    rows = []
    for q in q_sensitivity:
        for k in k_levels:
            fs_accs, base, meth_done = rbp_cache[q][k]
            rbp = compute_rbp(fs_accs, base)          # (n_done, n_models)
            for r, meth in enumerate(meth_done):
                for c, mdl in enumerate(model_names):
                    rows.append({"q": q, "k": k, "method": meth, "model": mdl,
                                 "acc_raw": fs_accs[r, c], "rbp": rbp[r, c]})
    df = pd.DataFrame(rows)
    path = os.path.join(result_dir, f"rbp_sensitivity_{dataset}.csv")
    df.to_csv(path, index=False)
    return path


def rbp_long_rows(k, model_names, method_names, fs_accs, rbp):
    """RBP long-table rows for one (k, q); run_evaluate rewrites the whole table."""
    rows = []
    for r, meth in enumerate(method_names):
        for c, mdl in enumerate(model_names):
            rows.append({"k": k, "method": meth, "model": mdl,
                         "acc_raw": fs_accs[r, c], "rbp": rbp[r, c]})
    return rows


def write_csv_full(path, df):
    """Full-overwrite write: only current results, no merging of historical rows.
    
    All result tables (long / summary / method-level) go through here so the working
    dir always holds only the current configuration; partial reruns leave no stale
    FSR levels or methods.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8")
    return path


def write_long_full(path, rows, columns):
    """Full long-table rewrite: rows are all rows accumulated this run (list of dicts)."""
    return write_csv_full(path, pd.DataFrame(rows, columns=columns))


def write_summary_rbp(result_dir, dataset, task, model_names, method_ids, k_levels,
                     fsacc_cache: dict, baseline_cache: dict):
    """Per-dataset RBP summary CSV (wide): rows=(k, method), cols=per-model RBP (true percentile).
    
    Full overwrite; only the k levels of this evaluate run.
    """
    rows = []
    for k in k_levels:
        base = baseline_cache[k]
        for r, meth in enumerate(method_ids):
            if (meth, k) not in fsacc_cache:
                continue
            rbp = compute_rbp(fsacc_cache[(meth, k)], base)   # (1, n_models)
            row = {"k": k, "method": meth}
            for c, mdl in enumerate(model_names):
                row[f"RBP_{mdl}"] = rbp[0, c]
            row["RBP_mean"] = rbp[0].mean()
            row["RBP_max"] = rbp[0].max()
            rows.append(row)
    df = pd.DataFrame(rows)
    path = os.path.join(result_dir, f"summary_{dataset}_rbp.csv")
    if not df.empty:
        write_csv_full(path, df)
    return path


def write_summary_cac(result_dir, dataset, task, model_names, fsf_names, k_levels, cac_cache: dict,
                     directions=None):
    """Per-dataset CAC summary CSV (wide): rows=(k, metric), cols=per-model CAC.
    
    Full overwrite; only the k levels of this evaluate run.
    """
    if directions is None:
        directions = np.ones(len(fsf_names))
    rows = []
    for k in k_levels:
        sp, kd, _, _ = cac_cache[k]
        for m, fsf in enumerate(fsf_names):
            row = {"k": k, "metric": fsf, "direction": int(directions[m])}
            for c, mdl in enumerate(model_names):
                row[f"CACsp_{mdl}"] = sp[c, m]
                row[f"CACkd_{mdl}"] = kd[c, m]
            row["CACsp_mean"] = np.nanmean(sp[:, m])
            row["CACkd_mean"] = np.nanmean(kd[:, m])
            rows.append(row)
    df = pd.DataFrame(rows)
    path = os.path.join(result_dir, f"summary_{dataset}_cac.csv")
    if not df.empty:
        write_csv_full(path, df)
    return path


def write_kendall_w(result_dir, dataset, task, k_levels, cac_cache: dict, fsf_names):
    """Kendall W summary (one per dataset dir, full overwrite)."""
    rows = []
    for k in k_levels:
        sp, _, _, _ = cac_cache[k]
        # Drop raters/subjects with undefined correlations (e.g. a model with
        # constant accuracy at this k) so Kendall W stays defined.
        arr = np.asarray(sp, dtype=float)
        arr = arr[~np.isnan(arr).any(axis=1)]
        arr = arr[:, ~np.isnan(arr).any(axis=0)]
        # sp shape (n_models, n_metrics)=(raters, subjects) -> transpose to (subjects, raters)
        w = kendall_w(arr.T) if arr.shape[0] >= 2 and arr.shape[1] >= 2 else np.nan
        rows.append({"k": k, "kendall_w": w,
                     "n_metrics": arr.shape[1], "n_models": arr.shape[0]})
    df = pd.DataFrame(rows)
    path = os.path.join(result_dir, f"kendall_w_{task}.csv")
    if not df.empty:
        write_csv_full(path, df)
    return path


def write_method_csvs(result_dir, dataset, task, model_names, fsf_ids, k_levels,
                      cac_cache: dict, rbp_cache: dict, directions=None):
    """Method-level results: one CSV per (dataset, method).
    
    Writes results/<dataset>/methods/<method_id>_<task>.csv; rows = k levels,
    cols = CAC (direction-corrected Spearman/Kendall, per model + mean) and RBP
    (per model + mean). cac_cache[q][k] = (sp, kd, sp_p, kd_p) in fsf_ids order;
    rbp_cache[q][k] = (fs_accs, base, meth_done) in method order.
    """
    outdir = os.path.join(result_dir, "methods")
    os.makedirs(outdir, exist_ok=True)
    q_main = max(cac_cache)
    cac = {k: cac_cache[q_main][k] for k in k_levels}
    rbp = rbp_cache.get(q_main, {})
    if directions is None:
        directions = np.ones(len(fsf_ids))
    for mi, mid in enumerate(fsf_ids):
        rows = []
        for k in k_levels:
            if k not in cac:
                continue
            sp, kd, _, _ = cac[k]
            row = {"k": k, "method": mid, "direction": int(directions[mi])}
            for c, mdl in enumerate(model_names):
                row[f"CACsp_{mdl}"] = sp[c, mi]
                row[f"CACkd_{mdl}"] = kd[c, mi]
            row["CACsp_mean"] = np.nanmean(sp[:, mi])
            row["CACkd_mean"] = np.nanmean(kd[:, mi])
            if k in rbp and mid in rbp[k][2]:
                r = rbp[k][2].index(mid)
                rbp_vals = compute_rbp(rbp[k][0][r:r + 1], rbp[k][1])[0]
                for c, mdl in enumerate(model_names):
                    row[f"RBP_{mdl}"] = rbp_vals[c]
                row["RBP_mean"] = rbp_vals.mean()
            else:
                for c, mdl in enumerate(model_names):
                    row[f"RBP_{mdl}"] = np.nan
                row["RBP_mean"] = np.nan
            rows.append(row)
        if rows:
            df = pd.DataFrame(rows)
            path = os.path.join(outdir, f"{mid}_{task}.csv")
            write_csv_full(path, df)
    return outdir
