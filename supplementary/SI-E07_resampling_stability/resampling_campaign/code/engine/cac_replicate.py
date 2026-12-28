"""CAC reproducibility under re-sampling: repeat the metric+ACC evaluation on new random splits.

Object of measurement = CAC itself (not the selector's feature subset).
Per repeat: re-split rows -> rebuild test-side shared stats -> recompute every
criterion column on the SAME fixed 200 candidate subsets -> retrain the 5 models
on the same subsets with the new training rows -> recompute CAC.

Nothing is written into the production cache: stats are built with cache=None,
and the only outputs go to --out.

Usage (run from experiment/):
  python cac_replicate.py --dataset sonar --seeds 42            # validation vs production
  python cac_replicate.py --dataset sonar --seeds 101,102,... --jobs 20
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from joblib import Parallel, delayed
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.getcwd())

from fseval.config import Config
from fseval.evaluation import compute_cac
from fseval.methods import build_selectors
from fseval.pipeline import DatasetExperiment
from fseval.stats import SharedStats
from fseval.statkeys import task_components

SLOW_PAR = ("concrete_ae",)


def _one_crit(sel, stats, Xm, y, Xo, s):
    import torch
    torch.set_num_threads(1)
    return float(sel.criterion(stats, Xm, y, Xo, s))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="sonar")
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--jobs", type=int, default=20)
    ap.add_argument("--out", default=".")
    ap.add_argument("--tag", default="")
    ap.add_argument("--ks", default="")
    args = ap.parse_args()

    seeds = [int(s) for s in str(args.seeds).split(",") if s.strip()]
    t_all = time.time()

    cfg = Config()
    exp = DatasetExperiment(cfg, args.dataset)
    exp.prepare()
    ds0 = exp.ds
    p, n = int(ds0.n_features), int(ds0.X.shape[0])
    task = exp.task
    hd = exp._hd()
    model_items = exp._model_items()
    ids = list(exp.fsf_order)
    ks = [int(k) for k in exp._num_sets() if int(k) < p]
    if str(args.ks).strip():
        keep = {int(x) for x in str(args.ks).split(",") if x.strip()}
        ks = [k for k in ks if k in keep]
    seed_cfg = int(cfg.experiment["random"]["seed"])
    q_cfg = int(cfg.experiment["random"]["q"])
    test_size = exp.ds_cfg.get("split", {}).get("test_size",
                cfg.experiment["split"]["test_size"])
    backend = cfg.experiment["parallel"]["backend"]

    subsets = {}
    for k in ks:
        q_eff = exp._q_eff(k)
        path = exp.cache.subsets_path(task, k, q_eff, seed_cfg)
        subsets[k] = np.asarray(exp.cache.load_npy(path), dtype=int)
    print("[init] %s p=%d n=%d ks=%s models=%s methods=%d test_size=%s"
          % (args.dataset, p, n, ks, [nm for nm, _ in model_items], len(ids), test_size),
          flush=True)

    # canonical feature ranking order of the predictor (only used for the null check)
    rows_out = []
    for sd in seeds:
        t0 = time.time()
        idx = train_test_split(np.arange(n), test_size=test_size, random_state=sd)
        tr, te = idx
        raw_tr, raw_te = ds0.X[tr], ds0.X[te]
        sc = StandardScaler().fit(raw_tr)
        dsb = copy.copy(ds0)
        dsb.X_train, dsb.X_test = sc.transform(raw_tr), sc.transform(raw_te)
        dsb.X_org_train, dsb.X_org_test = raw_tr, raw_te
        dsb.y_train, dsb.y_test = ds0.y[tr], ds0.y[te]

        needed = task_components(cfg, task, exp.fsf_order)
        stats = SharedStats(dsb.X_test, dsb.y_test, dsb.X_org_test, task,
                            ds0.num_clusters, hd, n_jobs=args.jobs, cache=None,
                            namespace="", needed=needed)
        t_stats = time.time() - t0

        selectors = {s.name: s.with_highdim(hd, task, ds0.num_clusters)
                     for s in build_selectors(cfg, task, params_override=exp.params_override)}
        max_k = max(ks)
        for s in selectors.values():
            g = getattr(s, "set_criterion_gate", None)
            if callable(g):
                g(max_k)
        if "cmim" in selectors:
            selectors["cmim"]._metric_rows = int(dsb.X_test.shape[0])

        for k in ks:
            sub = subsets[k]
            n_q = int(sub.shape[0])
            t_k = time.time()
            rows = Parallel(n_jobs=args.jobs, backend=backend)(
                delayed(exp._eval_subset)(dsb, sub[i], model_items, None)
                for i in range(n_q))
            accs = np.array([r[0] for r in rows], dtype=float)   # (q, n_models)

            M = np.zeros((n_q, len(ids)), dtype=float)
            dirs = np.ones(len(ids), dtype=float)
            crit_s = 0.0
            for j, mid in enumerate(ids):
                sel = selectors[mid]
                raw_in = getattr(sel, "input", "standardized") == "raw"
                Xm = dsb.X_org_test if raw_in else dsb.X_test
                tc = time.time()
                fn = getattr(sel, "criterion_column", None)
                if mid in SLOW_PAR and args.jobs > 1:
                    col = np.asarray(Parallel(n_jobs=args.jobs, backend=backend)(
                        delayed(_one_crit)(sel, stats, Xm, dsb.y_test, dsb.X_org_test, sub[i])
                        for i in range(n_q)), dtype=float)
                elif callable(fn):
                    col = np.asarray(fn(stats, Xm, dsb.y_test, dsb.X_org_test, sub),
                                     dtype=float).reshape(-1)
                else:
                    col = np.asarray([sel.criterion(stats, Xm, dsb.y_test, dsb.X_org_test, sub[i])
                                      for i in range(n_q)], dtype=float)
                if col.size != n_q:
                    raise RuntimeError("column size mismatch %s k=%d %d!=%d"
                                       % (mid, k, col.size, n_q))
                M[:, j] = col
                dirs[j] = -1.0 if not getattr(sel, "descending", True) else 1.0
                crit_s += time.time() - tc

            sp, kd, sp_p, kd_p = compute_cac(accs, M, dirs)
            csp = sp.mean(axis=0)      # mean over models, (n_fsf,)
            ckd = kd.mean(axis=0)
            for j, mid in enumerate(ids):
                rec = {"dataset": args.dataset, "seed": sd, "k": k, "method": mid,
                       "cac_sp_mean": csp[j], "cac_kd_mean": ckd[j],
                       "acc_mean": float(accs.mean()), "acc_sd": float(accs.std(ddof=1))}
                for c, (nm, _) in enumerate(model_items):
                    rec["cacsp_" + nm] = float(sp[c, j])
                rows_out.append(rec)

            print("[%s] seed=%d k=%d  accs %.2fs  crit %.1fs  CACsp mean=%.4f  sd_over_methods=%.4f  total=%.1fs"
                  % (args.dataset, sd, k, time.time() - t_k - crit_s, crit_s,
                     float(np.mean(csp)), float(np.std(csp)), time.time() - t_k), flush=True)
        print("[%s] seed=%d done  stats=%.1fs  wall=%.1fs"
              % (args.dataset, sd, t_stats, time.time() - t0), flush=True)

    os.makedirs(args.out, exist_ok=True)
    suffix = ("_" + args.tag) if args.tag else ""
    csv_path = os.path.join(args.out, "cac_replicate_%s%s.csv" % (args.dataset, suffix))
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_out[0].keys()))
        w.writeheader()
        w.writerows(rows_out)
    print("wrote %s (%d rows) in %.1fs" % (csv_path, len(rows_out), time.time() - t_all), flush=True)


if __name__ == "__main__":
    main()
