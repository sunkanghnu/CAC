"""Q1 provenance reproduction and Q2 leakage assertions for the F6 protocol.

Q1: recompute a published filter CAC (Variance, one of the 30 criteria) from the
    cached criterion vector and the cached random-baseline TA, and compare with
    results/<dataset>/cac_<task>.csv.  Agreement at 1e-12 proves that the subset
    grid, the TA cache and the CAC implementation used here are the same objects
    the paper reports.
Q2: prove the wrapper criterion reads training rows only, by asserting that
    replacing the test matrices changes nothing.
"""
from __future__ import annotations

import csv
import os
import sys

import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, THIS_DIR)

import wrapper_embedded_lib as L

TOL = 1e-12
Q1_CASES = [("spambase", "classification", 6, 200), ("ovarian", "classification", 10, 200)]
Q1_METHOD = "variance"


def published_rows(exp, ds_name, task):
    path = os.path.join(exp.result_dir, ds_name, "cac_%s.csv" % task)
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def q1(exp):
    out = []
    for ds_name, task, k, q in Q1_CASES:
        ds, cache, tag = L.prepare_dataset(exp, ds_name)
        mdir = os.path.dirname(cache.metric_path("x", "y", task, k, q, 42))
        cands = [f for f in os.listdir(mdir)
                 if f.startswith("metric_%s_" % Q1_METHOD) and "_k%d_q%d_s42" % (k, q) in f]
        if len(cands) != 1:
            out.append({"case": ds_name, "status": "FAIL", "why": "metric file hits %d" % len(cands)})
            continue
        crit = np.load(os.path.join(mdir, cands[0])).astype(float).reshape(-1, 1)
        models = list(L.task_models(exp, exp.dataset(ds_name)).keys())
        ta = np.column_stack([L.baseline_ta(cache, task, k, q, 42, m) for m in models])
        rows = [r for r in published_rows(exp, ds_name, task)
                if r["metric"].lower() == Q1_METHOD and r["k"] == str(k)]
        cells, worst = {}, 0.0
        for r in rows:
            m = r["model"]
            if m not in models:
                continue
            got = L.cac_cells(ta[:, [models.index(m)]], crit, [m], [Q1_METHOD], [float(r["direction"])])[0]
            ref = float(r["cac_spearman"])
            d = abs(got["cac_spearman"] - ref)
            worst = max(worst, d)
            cells[m] = {"recomputed": got["cac_spearman"], "published": ref, "absdiff": d}
        ok = worst < TOL and len(cells) == len(models)
        out.append({"case": "%s/k%d" % (ds_name, k), "tag": tag, "status": "PASS" if ok else "FAIL",
                    "worst_absdiff": worst, "cells": cells, "metric_file": cands[0]})
        print("Q1 %-16s worst|diff| = %.3e  %s" % (ds_name, worst, "PASS" if ok else "FAIL"))
    return out


def q2(exp, cfg):
    name, k = cfg["smoke"]["classification"]["name"], cfg["smoke"]["classification"]["k"]
    ds, cache, tag = L.prepare_dataset(exp, name)
    kv = dict(L.k_levels(cache, ds.task, 42))
    q = kv[k]
    subsets = L.load_subsets(cache, ds.task, k, q, 42)[:1]
    models = L.task_models(exp, exp.dataset(name))
    names, mat, _ = L.wrapper_matrix(ds, models, subsets, cfg["protocol"]["folds"],
                                     cfg["protocol"]["fold_seed"], 1, progress=False)
    ref = mat[0].copy()

    rng = np.random.default_rng(7)
    saved_x, saved_y = ds.X_test.copy(), ds.y_test.copy()
    ds.X_test = rng.normal(size=saved_x.shape)
    ds.y_test = rng.permutation(saved_y)
    names2, mat2, _ = L.wrapper_matrix(ds, models, subsets, cfg["protocol"]["folds"],
                                       cfg["protocol"]["fold_seed"], 1, progress=False)
    ds.X_test, ds.y_test = saved_x, saved_y
    diff = float(np.max(np.abs(mat2[0] - ref)))
    ok = diff < 1e-12
    print("Q2 test-side invariance: max|diff| = %.2e  %s" % (diff, "PASS" if ok else "FAIL"))

    # Independent recomputation of the same subset without wrapper_embedded_lib's parallel path.
    from sklearn.base import clone
    folds = L.fold_partition(ds.X_train.shape[0], cfg["protocol"]["folds"], cfg["protocol"]["fold_seed"])
    S = subsets[0]
    Xs = ds.X_train[:, S]
    manual = []
    for mname in names2:
        vals = []
        for tr, va in folds:
            m = clone(models[mname])
            m.fit(Xs[tr], ds.y_train[tr])
            vals.append(L.task_score(ds.y_train[va], m.predict(Xs[va]), ds.task))
        manual.append(float(np.mean(vals)))
    diff2 = float(np.max(np.abs(np.asarray(manual) - ref)))
    ok2 = diff2 < 1e-12
    print("Q2 manual recomputation of subset 0: max|diff| = %.2e  %s"
          % (diff2, "PASS" if ok2 else "FAIL"))
    return {"dataset": name, "k": k, "test_invariance_maxdiff": diff,
            "manual_maxdiff": diff2, "status": "PASS" if (ok and ok2) else "FAIL",
            "models": names2, "values": [float(v) for v in ref]}


def main():
    cfg = L.load_config()
    exp = L.experiment_cfg()
    qc_dir = L.out_dir(cfg, "qc")
    r1 = q1(exp)
    r2 = q2(exp, cfg)
    payload = {"q1": r1, "q2": r2,
               "status": "PASS" if all(r["status"] == "PASS" for r in r1) and r2["status"] == "PASS" else "FAIL"}
    L.save_json(os.path.join(qc_dir, "provenance_qc.json"), payload)
    print("overall:", payload["status"])
    return 0 if payload["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
