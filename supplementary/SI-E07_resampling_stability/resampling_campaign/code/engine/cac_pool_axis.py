"""Pool axis: fix the split (production seed 42) and redraw the 200 candidate subsets.

Saves, for every (pool, k): criterion matrix (q x 30), accuracy matrix (q x 5) and the
subsets themselves, so that any later resampling is free. Nothing touches the
production cache: stats are built with cache=None and subsets are drawn in memory.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from joblib import Parallel, delayed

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
    ap.add_argument("--pools", default="1001,1002,1003,1004,1005,1006")
    ap.add_argument("--ks", default="")
    ap.add_argument("--jobs", type=int, default=20)
    ap.add_argument("--out", default=".")
    args = ap.parse_args()

    pools = [int(s) for s in str(args.pools).split(",") if s.strip()]
    t_all = time.time()
    cfg = Config()
    exp = DatasetExperiment(cfg, args.dataset)
    exp.prepare()                      # production split (seed 42)
    ds = exp.ds
    p, n = int(ds.n_features), int(ds.X.shape[0])
    task, hd = exp.task, exp._hd()
    model_items = exp._model_items()
    ids = list(exp.fsf_order)
    ks = [int(k) for k in exp._num_sets() if int(k) < p]
    if str(args.ks).strip():
        keep = [int(t) for t in str(args.ks).split(",") if str(t).strip()]
        ks = [k for k in ks if k in keep]
        if not ks:
            raise SystemExit("--ks %s is not in the k-tier list for this dataset" % args.ks)
    q_cfg = int(cfg.experiment["random"]["q"])
    backend = cfg.experiment["parallel"]["backend"]

    needed = task_components(cfg, task, exp.fsf_order)
    stats = SharedStats(ds.X_test, ds.y_test, ds.X_org_test, task,
                        ds.num_clusters, hd, n_jobs=args.jobs, cache=None,
                        namespace="", needed=needed)
    selectors = {s.name: s.with_highdim(hd, task, ds.num_clusters)
                 for s in build_selectors(cfg, task, params_override=exp.params_override)}
    for s in selectors.values():
        g = getattr(s, "set_criterion_gate", None)
        if callable(g):
            g(max(ks))
    selectors["cmim"]._metric_rows = int(ds.X_test.shape[0])
    print("[init] %s p=%d n=%d n_train=%d n_test=%d pools=%s"
          % (args.dataset, p, n, ds.X_train.shape[0], ds.X_test.shape[0], pools), flush=True)

    os.makedirs(args.out, exist_ok=True)
    rows = []
    for ps in pools:
        t0 = time.time()
        for k in ks:
            sub = exp._draw_subsets(k, exp._q_eff(k), p, ps)
            n_q = int(sub.shape[0])
            t_k = time.time()
            acc_rows = Parallel(n_jobs=args.jobs, backend=backend)(
                delayed(exp._eval_subset)(ds, sub[i], model_items, None) for i in range(n_q))
            accs = np.array([r[0] for r in acc_rows], dtype=float)

            M = np.zeros((n_q, len(ids)), dtype=float)
            dirs = np.ones(len(ids), dtype=float)
            crit_s = 0.0
            for j, mid in enumerate(ids):
                sel = selectors[mid]
                raw_in = getattr(sel, "input", "standardized") == "raw"
                Xm = ds.X_org_test if raw_in else ds.X_test
                tc = time.time()
                fn = getattr(sel, "criterion_column", None)
                if mid in SLOW_PAR and args.jobs > 1:
                    col = np.asarray(Parallel(n_jobs=args.jobs, backend=backend)(
                        delayed(_one_crit)(sel, stats, Xm, ds.y_test, ds.X_org_test, sub[i])
                        for i in range(n_q)), dtype=float)
                elif callable(fn):
                    col = np.asarray(fn(stats, Xm, ds.y_test, ds.X_org_test, sub), dtype=float).reshape(-1)
                else:
                    col = np.asarray([sel.criterion(stats, Xm, ds.y_test, ds.X_org_test, sub[i])
                                      for i in range(n_q)], dtype=float)
                if col.size != n_q:
                    raise RuntimeError("column size mismatch %s k=%d" % (mid, k))
                M[:, j] = col
                dirs[j] = -1.0 if not getattr(sel, "descending", True) else 1.0
                crit_s += time.time() - tc

            sp, kd, sp_p, kd_p = compute_cac(accs, M, dirs)
            csp, ckd = sp.mean(axis=0), kd.mean(axis=0)
            np.savez_compressed(os.path.join(args.out, "poolcell_%s_p%d_k%d.npz" % (args.dataset, ps, k)),
                                metrics=M, accs=accs, subsets=sub,
                                model_names=np.array([nm for nm, _ in model_items]),
                                method_ids=np.array(ids), pool=np.int64(ps), k=np.int64(k),
                                split_seed=np.int64(int(cfg.experiment["random"]["seed"])))
            for j, mid in enumerate(ids):
                rec = {"dataset": args.dataset, "pool": ps, "k": k, "method": mid,
                       "cac_sp_mean": csp[j], "cac_kd_mean": ckd[j],
                       "acc_mean": float(accs.mean()), "acc_sd": float(accs.std(ddof=1))}
                for c, (nm, _) in enumerate(model_items):
                    rec["cacsp_" + nm] = float(sp[c, j])
                rows.append(rec)
            print("[%s] pool=%d k=%d  accs %.2fs  crit %.1fs  CACsp mean=%.4f  sd_methods=%.4f  total=%.1fs"
                  % (args.dataset, ps, k, time.time() - t_k - crit_s, crit_s,
                     float(np.mean(csp)), float(np.std(csp)), time.time() - t_k), flush=True)
        print("[%s] pool=%d done  wall=%.1fs  elapsed=%.1fs"
              % (args.dataset, ps, time.time() - t0, time.time() - t_all), flush=True)

    csv_path = os.path.join(args.out, "cac_pool_axis_%s.csv" % args.dataset)
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("wrote %s (%d rows) in %.1fs" % (csv_path, len(rows), time.time() - t_all), flush=True)


if __name__ == "__main__":
    main()
