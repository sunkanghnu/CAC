"""CAC under a tuned downstream model (one hyper-parameter set per cell).

Cell = (dataset, k, model).  For every cell the downstream model is tuned once
on the training side (3-fold stratified CV, averaged over five probe subsets of
the 200 random subsets), refitted on the full training split, and then applied
to all 200 random subsets.  The per-subset accuracies before/after tuning feed
the same CAC definition as the main experiment:

    CAC(m, c) = d_m * rho(acc[:, c], l_m(S))

Outputs (results/supplementary_analysis/tuned_cac/):
    cell_<ds>_k<k>_<model>.npz   per-subset predictions and accuracies, both views
    params_<ds>_k<k>_<model>.json  CV table and selected configuration
    cac_tuned_long.csv           one row per (dataset, k, model, criterion)
    cac_tuned_summary.csv        per-cell agreement between CAC and CAC-tuned
    run.log

Usage:
    python tuned_cac.py --probe        # one cell, checks the anchor
    python tuned_cac.py --jobs 18
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import time

def _find_experiment_root(start):
    """Locate the directory containing the fseval package."""
    starts = [os.path.abspath(start)]
    env = os.environ.get("CAC_PROJECT_ROOT")
    if env:
        starts.insert(0, os.path.abspath(env))
    for base in starts:
        cur = base
        while True:
            if os.path.isdir(os.path.join(cur, "fseval")):
                return cur
            nested = os.path.join(cur, "experiment")
            if os.path.isdir(os.path.join(nested, "fseval")):
                return nested
            parent = os.path.dirname(cur)
            if parent == cur:
                break
            cur = parent
    raise RuntimeError("fseval package not found from %s" % start)


HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = _find_experiment_root(HERE)
_ROOT = PROJECT_ROOT
if _ROOT not in __import__("sys").path:
    __import__("sys").path.insert(0, _ROOT)

import numpy as np
import pandas as pd
import joblib
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_val_score

from fseval.config import Config
from fseval.pipeline import DatasetExperiment
from fseval.evaluation import compute_cac
from fseval.logging_utils import setup_logging, get_logger
from fseval.metric_sensitivity import _metric_matrix, _eval_one_raw

log = get_logger()

DATASETS = ["spambase", "sonar"]
MODELS = ["SVM", "RFC"]
N_K = 3
N_PROBE = 5
OUT_NAME = "tuned_cac"
GRIDS = {
    "SVM": {"C": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]},
    "RFC": {"max_depth": [4, 8, 16, 32, None], "min_samples_leaf": [1, 2, 4]},
}


def _last_step_name(est):
    if hasattr(est, "steps"):
        return est.steps[-1][0]
    return None


def _grid_for(est, model_name):
    prefix = _last_step_name(est)
    grid = {}
    for key, vals in GRIDS[model_name].items():
        grid[key if prefix is None else "%s__%s" % (prefix, key)] = vals
    return grid


def _expanded(grid):
    keys = list(grid)
    out = [{}]
    for key in keys:
        out = [dict(base, **{key: v}) for base in out for v in grid[key]]
    return out


def _cv_acc(est, X, y, seed):
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    s = cross_val_score(est, X, y, cv=cv, scoring="accuracy", n_jobs=1)
    return float(np.mean(s))


def tune_cell(est_default, grid, X_tr, y_tr, probe_subsets, seed):
    cand = _expanded(grid)
    rows = []
    for order, params in enumerate(cand):
        est = clone(est_default)
        est.set_params(**params)
        scores = [_cv_acc(est, X_tr[:, sel], y_tr, seed) for sel in probe_subsets]
        rows.append({"params": json.dumps(params, sort_keys=True),
                     "mean_cv": float(np.mean(scores)),
                     "sd_cv": float(np.std(scores)),
                     "order": order})
    tab = pd.DataFrame(rows)
    # ties broken toward the simpler configuration (earlier in the grid order)
    tab["mean_cv_r"] = tab["mean_cv"].round(9)
    tab = tab.sort_values(["mean_cv_r", "order"], ascending=[False, True])
    tab = tab.drop(columns=["mean_cv_r"]).reset_index(drop=True)
    best = json.loads(tab.iloc[0]["params"])
    return best, tab.drop(columns=["order"]).reset_index(drop=True)


def _metric_matrix_safe(exp, k, q):
    """Criterion score matrix in fsf_order, tolerating legacy param hashes."""
    import glob
    seed = int(exp.cfg.experiment["random"]["seed"])
    cols = []
    for mid in exp.fsf_order:
        path = exp.cache.metric_path(mid, exp._param_hash_for(mid, "crit"),
                                     exp.task, k, q, seed)
        if not os.path.exists(path):
            import glob
            import re
            pat = re.sub(r"[0-9a-f]{10}", "*", os.path.basename(path))
            hits = sorted(glob.glob(os.path.join(os.path.dirname(path), pat)))
            if not hits:
                raise RuntimeError("missing criterion cache: %s" % path)
            log.warning("[metric] legacy hash %s", os.path.basename(hits[0]))
            path = hits[0]
        col = np.load(path, allow_pickle=False)
        cols.append(np.asarray(col, dtype=float).reshape(-1))
    return np.column_stack(cols)


def _cached_rawpred(exp, k, q, seed, model_name):
    """Load cached raw predictions, tolerating a stale model hash in the name."""
    path = exp.cache.rawpred_path(exp.task, k, q, seed, exp._model_hash(), model_name)
    if not os.path.exists(path):
        import glob
        parts = os.path.basename(path).split("_")
        parts[-2] = "*"
        hits = sorted(glob.glob(os.path.join(os.path.dirname(path), "_".join(parts))))
        if not hits:
            return None, None
        log.warning("[anchor] using cached rawpred with legacy hash: %s",
                    os.path.basename(hits[0]))
        path = hits[0]
    return np.load(path, allow_pickle=False), path


def run_cell(cfg, ds_name, k, model_name, out_dir, force=False):
    tag = "%s_k%d_%s" % (ds_name, k, model_name)
    cell_path = os.path.join(out_dir, "cell_%s.npz" % tag)
    par_path = os.path.join(out_dir, "params_%s.json" % tag)
    if os.path.exists(cell_path) and os.path.exists(par_path) and not force:
        z = np.load(cell_path, allow_pickle=False)
        with open(par_path, encoding="utf-8") as fh:
            meta = json.load(fh)
        log.info("[hit] %s", tag)
        return {"tag": tag, "status": "hit", "acc_default": z["acc_default"],
                "acc_tuned": z["acc_tuned"],
                "anchor_diff": meta.get("anchor_max_abs_diff", 0.0),
                "params": meta.get("best_params"),
                "mean_default": float(z["acc_default"].mean()),
                "mean_tuned": float(z["acc_tuned"].mean())}

    t0 = time.time()
    exp = DatasetExperiment(cfg, ds_name)
    exp.prepare()
    exp.build_models()
    seed = int(cfg.experiment["random"]["seed"])
    q = exp._q_eff(k)
    subsets = exp.cache.load_npy(exp.cache.subsets_path(exp.task, k, q, seed))
    if subsets is None:
        raise RuntimeError("missing subsets %s k=%d" % (ds_name, k))

    X_tr, X_te = exp.ds.X_train, exp.ds.X_test
    y_tr, y_te = exp.ds.y_train, exp.ds.y_test
    classes = np.unique(y_tr)
    pos_idx = 1 if len(classes) == 2 else None
    y_true_idx = np.searchsorted(classes, y_te).astype(np.int16)

    est_default = exp.models[model_name]

    # ---- anchor: default view must reproduce the cached raw predictions -----
    cached, cached_path = _cached_rawpred(exp, k, q, seed, model_name)
    if cached is None:
        raise RuntimeError("missing cached rawpred: %s" % tag)
    if not np.array_equal(cached["y_true"], y_true_idx):
        raise RuntimeError("y_true mismatch against cached rawpred: %s" % tag)
    cached_acc = (cached["pred"] == y_true_idx[None, :]).mean(axis=1)

    probe_idx = np.unique(np.linspace(0, q - 1, N_PROBE).astype(int))
    probe_subsets = [subsets[i] for i in probe_idx]

    best, tab = tune_cell(est_default, _grid_for(est_default, model_name),
                          X_tr, y_tr, probe_subsets, seed)
    est_tuned = clone(est_default)
    est_tuned.set_params(**best)

    pred_d = np.empty((q, len(y_te)), dtype=np.int16)
    pred_t = np.empty((q, len(y_te)), dtype=np.int16)
    sc_d = np.full((q, len(y_te)), np.nan, dtype=np.float32)
    sc_t = np.full((q, len(y_te)), np.nan, dtype=np.float32)
    for i, sel in enumerate(subsets):
        p, s = _eval_one_raw(est_default, X_tr, y_tr, X_te, sel, classes, pos_idx)
        pred_d[i], sc_d[i] = p, s.astype(np.float32)
        p, s = _eval_one_raw(est_tuned, X_tr, y_tr, X_te, sel, classes, pos_idx)
        pred_t[i], sc_t[i] = p, s.astype(np.float32)

    acc_d = (pred_d == y_true_idx[None, :]).mean(axis=1)
    acc_t = (pred_t == y_true_idx[None, :]).mean(axis=1)

    diff = float(np.max(np.abs(acc_d - cached_acc)))
    if diff > 1e-12:
        log.warning("[anchor] %s default OA differs from cache by %.3e", tag, diff)
    else:
        log.info("[anchor] %s default OA reproduces cache exactly", tag)

    np.savez_compressed(cell_path,
                        y_true=y_true_idx, classes=classes,
                        pred_default=pred_d, score_default=sc_d, acc_default=acc_d,
                        pred_tuned=pred_t, score_tuned=sc_t, acc_tuned=acc_t,
                        cached_acc=cached_acc)
    with open(par_path, "w", encoding="utf-8") as fh:
        json.dump({"dataset": ds_name, "k": int(k), "model": model_name,
                   "q": int(q), "best_params": best,
                   "cv_table": tab.to_dict(orient="records"),
                   "anchor_max_abs_diff": diff,
                   "mean_acc_default": float(acc_d.mean()),
                   "mean_acc_tuned": float(acc_t.mean())}, fh, indent=2)
    log.info("[done] %s  %.1fs  params=%s  OA %.4f -> %.4f",
             tag, time.time() - t0, best, acc_d.mean(), acc_t.mean())
    return {"tag": tag, "status": "computed", "acc_default": acc_d,
            "acc_tuned": acc_t, "anchor_diff": diff,
            "params": best, "mean_default": float(acc_d.mean()),
            "mean_tuned": float(acc_t.mean())}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=18)
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--models", nargs="+", default=MODELS)
    args = ap.parse_args(argv)

    root = _ROOT
    os.chdir(root)
    out_dir = os.path.join(HERE, "results", OUT_NAME)
    os.makedirs(out_dir, exist_ok=True)
    setup_logging(level="INFO", log_file=os.path.join(out_dir, "run.log"))
    cfg = Config()

    # cell list: first N_K levels per dataset
    cells = []
    for ds in args.datasets:
        exp = DatasetExperiment(cfg, ds)
        exp.prepare()
        ks = sorted(pd.read_csv(os.path.join(exp.result_dir, "cac_classification.csv"))["k"].unique())[:N_K]
        for k in ks:
            for m in args.models:
                cells.append((ds, k, m))
    if args.probe:
        cells = cells[:1]
    log.info("[plan] %d cell(s): %s", len(cells),
             ", ".join("%s_k%d_%s" % c for c in cells))

    res = Parallel(n_jobs=min(args.jobs, len(cells)), backend="loky", verbose=5)(
        delayed(run_cell)(cfg, ds, k, m, out_dir, args.force) for ds, k, m in cells)

    # ---------------- CAC tables ----------------
    long_rows, summ_rows = [], []
    for (ds, k, m), r in zip(cells, res):
        exp = DatasetExperiment(cfg, ds)
        exp.prepare()
        seed = int(cfg.experiment["random"]["seed"])
        q = exp._q_eff(k)
        L = _metric_matrix_safe(exp, k, q)
        cac_csv = pd.read_csv(os.path.join(exp.result_dir, "cac_classification.csv"))
        cac_csv = cac_csv[(cac_csv["k"] == k) & (cac_csv["model"] == m)]
        disp = [cfg.methods[mid]["display"] for mid in exp.fsf_order]
        dirs = (cac_csv.set_index("metric")["direction"]
                .reindex(disp).to_numpy(dtype=float))
        pub = (cac_csv.set_index("metric")["cac_spearman"]
               .reindex(disp).to_numpy(dtype=float))

        ad, at = r["acc_default"], r["acc_tuned"]
        sp_d = compute_cac(ad[:, None], L, dirs)[0][0]
        sp_t = compute_cac(at[:, None], L, dirs)[0][0]
        diff_pub = float(np.nanmax(np.abs(sp_d - pub)))
        ok = np.isfinite(sp_d) & np.isfinite(sp_t)
        rho_cac = spearmanr(sp_d[ok], sp_t[ok]).statistic if ok.sum() > 2 else np.nan
        rank_d = pd.Series(sp_d[ok]).rank(ascending=False).to_numpy()
        rank_t = pd.Series(sp_t[ok]).rank(ascending=False).to_numpy()
        top5 = len(set(np.argsort(-sp_d[ok])[:5]) & set(np.argsort(-sp_t[ok])[:5]))

        for i, name in enumerate(disp):
            long_rows.append({"dataset": ds, "k": int(k), "model": m,
                              "criterion": name, "direction": int(dirs[i]),
                              "cac_default": sp_d[i], "cac_tuned": sp_t[i],
                              "delta": sp_t[i] - sp_d[i],
                              "cac_published": pub[i]})
        summ_rows.append({"dataset": ds, "k": int(k), "model": m,
                          "n_criterion": int(ok.sum()),
                          "rho_cac_default_tuned": rho_cac,
                          "mean_delta": float(np.nanmean(sp_t - sp_d)),
                          "mean_abs_delta": float(np.nanmean(np.abs(sp_t - sp_d))),
                          "max_abs_delta": float(np.nanmax(np.abs(sp_t - sp_d))),
                          "top5_overlap": top5,
                          "oa_default": r["mean_default"], "oa_tuned": r["mean_tuned"],
                          "oa_gain": r["mean_tuned"] - r["mean_default"],
                          "anchor_max_abs_diff": r.get("anchor_diff", 0.0),
                          "published_cac_max_abs_diff": diff_pub})

    long_path = os.path.join(out_dir, "cac_tuned_long.csv")
    summ_path = os.path.join(out_dir, "cac_tuned_summary.csv")
    pd.DataFrame(long_rows).to_csv(long_path, index=False)
    pd.DataFrame(summ_rows).to_csv(summ_path, index=False)
    log.info("[out] %s", long_path)
    log.info("[out] %s", summ_path)
    print(pd.DataFrame(summ_rows).to_string(index=False))


if __name__ == "__main__":
    main()
