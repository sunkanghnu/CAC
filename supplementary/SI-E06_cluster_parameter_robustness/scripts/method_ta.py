# -*- coding: utf-8 -*-
"""Compute method-selected TA accuracy for E1 scaling variants (raw / minmax).

For each dataset and scaling variant, fit the 16 clustering selectors on the
scaled matrix, select top-k features for the first five FSR levels, and evaluate
the five clustering models.  Results are written under
``scaling_sensitivity/full/selected_ta/`` and never touch the main experiment.

z-score method-level TA is taken from the main experiment's rbp tables and
verified against manuscript Fig. 2e; only raw/min-max are computed here.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import glob
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)
import common as c  # noqa: E402
import scaling_sensitivity as e1  # noqa: E402
from fseval.config import Config  # noqa: E402
from fseval.methods import build_selectors  # noqa: E402
from fseval.pipeline import DatasetExperiment  # noqa: E402
from fseval.stats import FSF_ORDER_CLUSTERING  # noqa: E402


def read_selected_ta(exp: DatasetExperiment, dataset: str, variant: str, displays: dict) -> list[dict]:
    model_items = exp._model_items()
    model_names = [n for n, _ in model_items]
    mhs = exp._model_hashes(model_items)
    ks = [int(k) for k in exp._num_sets()]
    rows = []
    for mid in FSF_ORDER_CLUSTERING:
        phf = exp._param_hash_for(mid, "fsacc")
        for k in ks:
            for name in model_names:
                p = exp.cache.fsacc_model_path(mid, phf, k, mhs[name], name)
                if not exp.cache.has(p):
                    raise FileNotFoundError(p)
                arr = np.asarray(exp.cache.load_npy(p), dtype=float).reshape(-1)
                if arr.size != 1:
                    raise RuntimeError(f"{dataset}/{variant}/{mid}/k{k}/{name}: fsacc size {arr.size}")
                rows.append({
                    "dataset": dataset, "variant": variant, "method_id": mid,
                    "method": displays[mid], "k": int(k), "model": name,
                    "ta_acc": float(arr[0]),
                })
    return rows


def process_dataset(dataset: str, variant: str, jobs: int, force: bool):
    # Reuse E1's existing shared-stats caches; restrict FSR to the first five levels.
    out_root = os.path.join(c.ROOT, "scaling_sensitivity", "full")
    cfg = e1.make_config(out_root, variant)
    cfg.experiment["fsr"] = {"num_steps": 5, "start": 0.1, "end": 0.5}
    cfg.experiment["parallel"]["jobs"] = int(jobs)
    exp = DatasetExperiment(cfg, dataset)
    exp.prepare()
    ds = exp.ds
    raw = np.asarray(exp._org_for_side("test"), dtype=float)
    base_scaled = np.asarray(getattr(ds, "X_scaled", ds.X), dtype=float)
    ds.X_scaled = e1.scaled_matrix(raw, variant, base_scaled)
    p = ds.n_features
    max_k = int(np.max(exp._num_sets()))
    seed = int(cfg.experiment["random"]["seed"])
    ids = list(FSF_ORDER_CLUSTERING)
    displays = {m: cfg.methods[m].get("display", m) for m in ids}
    selectors = build_selectors(cfg, "clustering", ids)
    t0 = time.time()
    # _run_one_method writes only into this variant's isolated pipeline cache.
    results = []
    if jobs > 1 and len(selectors) > 1:
        gen = Parallel(n_jobs=jobs, backend="loky", return_as="generator_unordered")(
            delayed(exp._run_one_method)(sel, max_k, p, seed, bool(force))
            for sel in selectors)
        for i, res in enumerate(gen, 1):
            sel, n_cached, n_new, timing = res
            results.append(timing)
            print(f"[{dataset}][{variant}] {i}/{len(selectors)} {sel.name} "
                  f"total={timing['total_s']:.1f}s fit={timing['fit_s']:.1f}s "
                  f"acc={timing['fsacc_s']:.1f}s elapsed={time.time()-t0:.0f}s", flush=True)
    else:
        for i, sel in enumerate(selectors, 1):
            res = exp._run_one_method(sel, max_k, p, seed, bool(force))
            sel, n_cached, n_new, timing = res
            results.append(timing)
            print(f"[{dataset}][{variant}] {i}/{len(selectors)} {sel.name} "
                  f"total={timing['total_s']:.1f}s elapsed={time.time()-t0:.0f}s", flush=True)
    rows = read_selected_ta(exp, dataset, variant, displays)
    out_dir = os.path.join(c.ROOT, "scaling_sensitivity", "full", "selected_ta")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"{variant}_{dataset}.csv")
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8")
    print(f"[{dataset}][{variant}] wrote {out} rows={len(rows)} in {time.time()-t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=["raw", "minmax"])
    ap.add_argument("--datasets", nargs="+", default=c.CLUSTERING_DATASETS)
    ap.add_argument("--jobs", type=int, default=18)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    e1_out = os.path.join(c.ROOT, "scaling_sensitivity", "full")
    c.ensure_dir(os.path.join(e1_out, "selected_ta"))
    c.configure_logging(os.path.join(c.ROOT, "logs", "e1_method_ta.log"))
    for variant in args.variants:
        for ds in args.datasets:
            print(f"===== {variant} / {ds} =====", flush=True)
            process_dataset(ds, variant, args.jobs, args.force)


if __name__ == "__main__":
    main()