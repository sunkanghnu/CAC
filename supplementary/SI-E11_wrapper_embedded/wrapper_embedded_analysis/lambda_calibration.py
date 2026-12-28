"""Q3: calibrate the elastic-net penalty scale and freeze c* for both tasks.

Rule, registered before any CAC is computed: for each task, scan the candidate
grid on the calibration dataset at its lowest k, and keep the largest c whose
solutions are non-degenerate (share of subsets with at least one active
coefficient >= 0.80) while the mean active count stays <= 0.5 k.  The levels
actually run are c* and c*/10.

The solver scale is measured first: ElasticNet takes our lambda directly, while
LogisticRegression is regularised through C, so the ratio between the penalty
strength it applied and the requested lambda is measured on three subsets and
folded into logit_c before the grid scan.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, THIS_DIR)

import wrapper_embedded_lib as L


def measure_scale(exp, ds, task, k, q, subsets, alpha, logit_c, probe_c=0.2):
    lam = probe_c * L.lam_max(ds.X_train, ds.y_train.astype(float), task, alpha)
    ratios = []
    for S in subsets[:3]:
        Xs = ds.X_train[:, S]
        est = L._fit_penalized(Xs, ds.y_train, task, lam, alpha, logit_c)
        ratios.append(L.effective_scale(est, Xs, ds.y_train, task, lam, alpha))
    ratio = float(np.nanmedian(ratios))
    print("   solver scale probe (logit_c=%g): effective/requested = %.6f"
          % (logit_c, ratio))
    return ratio


def scan(exp, ds, task, k, subsets, alpha, grid, n_jobs, logit_c):
    lam_top = L.lam_max(ds.X_train, ds.y_train.astype(float), task, alpha)
    rows = []
    for c in grid:
        lam = c * lam_top
        obj, active, wall = L.embedded_matrix(ds, subsets, task, lam, alpha,
                                              logit_c, n_jobs, progress=False)
        rows.append({"c": c, "lam": lam, "nonzero_rate": float(np.mean(active > 0)),
                     "mean_active": float(np.mean(active)),
                     "mean_active_frac": float(np.mean(active)) / k,
                     "distinct_obj": int(np.unique(np.round(obj, 12)).size),
                     "wall_s": round(wall, 1)})
        r = rows[-1]
        print("   c=%-5g lam=%-12.4g nonzero=%.3f active=%.2f (%.0f%% of k) distinct=%d"
              % (c, lam, r["nonzero_rate"], r["mean_active"],
                 100 * r["mean_active_frac"], r["distinct_obj"]))
    return lam_top, rows


def verify_kkt(exp, ds, task, k, subsets, alpha, c, logit_c):
    lam = c * L.lam_max(ds.X_train, ds.y_train.astype(float), task, alpha)
    res = []
    for S in subsets[:5]:
        Xs = ds.X_train[:, S]
        est = L._fit_penalized(Xs, ds.y_train, task, lam, alpha, logit_c)
        res.append(L.kkt_residual(est, Xs, ds.y_train, task, lam, alpha))
    return float(np.max(res))


def main():
    cfg = L.load_config()
    exp = L.experiment_cfg()
    pr = cfg["protocol"]
    alpha, n_jobs = pr["alpha"], pr["n_jobs"]
    qc = L.out_dir(cfg, "qc")
    results = {}

    for task in ("classification", "regression"):
        cal = cfg["embedded"]["calibration"][task]
        name, k = cal["name"], cal["k"]
        ds, cache, tag = L.prepare_dataset(exp, name)
        q = dict(L.k_levels(cache, ds.task, pr["subset_seed"]))[k]
        subsets = L.load_subsets(cache, ds.task, k, q, pr["subset_seed"])
        print("[%s] %s k=%d q=%d, p=%d, n_train=%d"
              % (task, name, k, q, ds.n_features, ds.X_train.shape[0]))

        logit_c = 1.0
        if task == "classification":
            ratio = measure_scale(exp, ds, task, k, q, subsets, alpha, 1.0)
            # the solver's effective penalty is proportional to logit_c, so the
            # correction is its reciprocal; verified below on the same probe.
            logit_c = float(round(1.0 / ratio, 4))
            chk = measure_scale(exp, ds, task, k, q, subsets, alpha, logit_c)
            print("   logit_c frozen at %.4f, residual scale = %.6f" % (logit_c, chk))
            if abs(chk - 1.0) > 0.02:
                raise RuntimeError("logit_c calibration did not converge (scale %.4f)" % chk)

        lam_top, rows = scan(exp, ds, task, k, subsets, alpha,
                             cfg["embedded"]["c_grid"], n_jobs, logit_c)
        ok = [r for r in rows
              if r["nonzero_rate"] >= cfg["embedded"]["nonzero_rate_min"]
              and r["mean_active_frac"] <= cfg["embedded"]["active_frac_max"]]
        if not ok:
            raise RuntimeError("no admissible c for %s; extend the grid" % task)
        c_star = max(r["c"] for r in ok)
        c_low = c_star / 10.0
        stop = [r for r in rows if r["c"] == c_star][0]
        kres = verify_kkt(exp, ds, task, k, subsets, alpha, c_star, logit_c)
        print("   c*=%-5g (%g/%g), nonzero=%.3f, KKT residual at c* = %.3e"
              % (c_star, c_star, c_low, stop["nonzero_rate"], kres))
        results[task] = {"dataset": name, "k": k, "q": q, "p": int(ds.n_features),
                         "n_train": int(ds.X_train.shape[0]), "alpha": alpha,
                         "lam_max": lam_top, "logit_c": logit_c, "grid": rows,
                         "c_star": c_star, "c_levels": [c_star, c_low],
                         "kkt_residual": kres}

    cfg["embedded"]["c_star"] = {"classification": results["classification"]["c_star"],
                                 "regression": results["regression"]["c_star"]}
    cfg["embedded"]["c_levels"] = {"classification": results["classification"]["c_levels"],
                                   "regression": results["regression"]["c_levels"]}
    cfg["embedded"]["logit_c"] = results["classification"]["logit_c"]
    L.save_config(cfg)
    L.save_json(os.path.join(qc, "lam_calibration.json"), results)
    print("config frozen: c* cls=%g reg=%g, logit_c=%g"
          % (results["classification"]["c_star"], results["regression"]["c_star"],
             results["classification"]["logit_c"]))


if __name__ == "__main__":
    main()
