"""Experiment 1: full-pipeline feature-scaling sensitivity (z-score / raw / min-max).

Both criterion values and clustering TA are computed on the same scaled matrix.
All clustering partitions are cached as raw (q, n) labels under scaling_sensitivity.

Baseline z-score cells reuse and verify the main experiment cache.  New raw and
min-max variants recompute criteria (for the 13 standardized-input methods) and
all five clustering models; the three raw-input methods (Variance, MDCM, RSPCA)
are definitionally raw and keep their main values.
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
from sklearn.base import clone
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)
import common as c  # noqa: E402
import graph_k_sensitivity as e2_fast  # noqa: E402
from fseval.config import Config  # noqa: E402
from fseval.pipeline import DatasetExperiment, _cluster_labels_to_acc  # noqa: E402
from fseval.methods import build_selectors  # noqa: E402
from fseval.logging_utils import get_logger  # noqa: E402

log = get_logger()

VARIANTS = ["zscore", "raw", "minmax"]
RAW_INPUT_METHODS = {"variance", "mdcm", "rspca"}
BLOCK = 25
TOL = 1e-8


def scaled_matrix(raw: np.ndarray, variant: str, base_scaled: np.ndarray | None = None) -> np.ndarray:
    raw = np.asarray(raw, dtype=float)
    if variant == "zscore":
        return np.array(base_scaled if base_scaled is not None else raw, dtype=float, copy=True)
    if variant == "raw":
        return np.array(raw, dtype=float, copy=True)
    if variant == "minmax":
        lo = np.nanmin(raw, axis=0)
        hi = np.nanmax(raw, axis=0)
        rng = hi - lo
        rng = np.where(rng > 0, rng, 1.0)
        return (raw - lo) / rng
    raise ValueError(variant)


def make_config(out_root, variant: str | None = None):
    cfg = Config()
    if variant is None:
        cache_dir = os.path.join(out_root, "cache", "pipeline")
        result_dir = os.path.join(out_root, "results_pipeline")
    else:
        cache_dir = os.path.join(out_root, "cache", "pipeline", variant)
        result_dir = os.path.join(out_root, "results_pipeline", variant)
    cfg.cache_dir = cache_dir
    cfg.result_dir = result_dir
    os.makedirs(cfg.cache_dir, exist_ok=True)
    os.makedirs(cfg.result_dir, exist_ok=True)
    cfg.experiment["parallel"]["jobs"] = 1
    return cfg


def cell_path(out_root, variant, dataset, fsr_idx, k_subset, q, model):
    d = os.path.join(out_root, "cache", "rawclust", variant, dataset)
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"fsr{fsr_idx}_k{k_subset}_q{q}_{model}.npz")


def part_path(cell_p, lo, hi):
    d = os.path.join(os.path.dirname(cell_p), "parts")
    os.makedirs(d, exist_ok=True)
    base = os.path.basename(cell_p)[:-4]
    return os.path.join(d, f"{base}_part{lo:03d}_{hi:03d}.npz")


def crit_path(out_root, variant, dataset, fsr_idx, k_subset, q, method_id):
    d = os.path.join(out_root, "cache", "criteria", variant, dataset)
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"fsr{fsr_idx}_k{k_subset}_q{q}_{method_id}.npy")


def _fit_block(X, subsets, y, multi, model, lo, hi):
    m = hi - lo
    labels = np.empty((m, X.shape[0]), dtype=np.int16)
    accs = np.empty(m, dtype=float)
    for j, i in enumerate(range(lo, hi)):
        Xs = X[:, subsets[i]]
        lab = np.asarray(clone(model).fit_predict(Xs))
        labels[j] = lab.astype(np.int16, copy=False)
        accs[j] = float(_cluster_labels_to_acc(lab, y, multi, Xs))
    return labels, accs


def ensure_baseline_zscore_cell(out_root, name, fsr_idx, k_subset, q, model, y, single_label):
    cp = cell_path(out_root, "zscore", name, fsr_idx, k_subset, q, model)
    if os.path.exists(cp):
        z = np.load(cp, allow_pickle=False)
        if z["labels"].shape == (q, len(y)) and np.asarray(z["acc"]).shape == (q,):
            return cp
    labels, acc, src = c.load_main_rawclust(name, k_subset, q, model)
    if labels.shape != (q, len(y)):
        raise RuntimeError(f"{name}/{model}: labels shape {labels.shape} != {(q, len(y))}")
    if single_label:
        ari = np.array([adjusted_rand_score(y, lab) for lab in labels], dtype=float)
        nmi = np.array([normalized_mutual_info_score(y, lab, average_method="arithmetic")
                        for lab in labels], dtype=float)
    else:
        ari = np.full(q, np.nan)
        nmi = np.full(q, np.nan)
    np.savez_compressed(cp, labels=labels, acc=np.asarray(acc, dtype=float),
                        ari=ari, nmi=nmi, dataset=np.asarray(name),
                        variant=np.asarray("zscore"), fsr_idx=np.asarray(fsr_idx),
                        k=np.asarray(k_subset), q=np.asarray(q), model=np.asarray(model),
                        source_path=np.asarray(src))
    return cp


def ensure_zscore_cells(out_root, name, levels, y, single_label):
    for fsr_idx, (k_subset, q) in enumerate(levels):
        for model in c.MODEL_ORDER:
            ensure_baseline_zscore_cell(out_root, name, fsr_idx, k_subset, q, model, y, single_label)


def load_e1_ta(out_root, variant, name, fsr_idx, k_subset, q, y, single_label):
    acc_cols, ari_cols, nmi_cols = [], [], []
    for model in c.MODEL_ORDER:
        cp = cell_path(out_root, variant, name, fsr_idx, k_subset, q, model)
        z = np.load(cp, allow_pickle=False)
        acc = np.asarray(z["acc"], dtype=float)
        if "ari" in z and "nmi" in z and np.asarray(z["ari"]).size == q:
            ari = np.asarray(z["ari"], dtype=float)
            nmi = np.asarray(z["nmi"], dtype=float)
        else:
            labels = np.asarray(z["labels"])
            if single_label:
                ari = np.array([adjusted_rand_score(y, lab) for lab in labels], dtype=float)
                nmi = np.array([normalized_mutual_info_score(y, lab, average_method="arithmetic")
                                for lab in labels], dtype=float)
            else:
                ari = np.full(q, np.nan)
                nmi = np.full(q, np.nan)
        acc_cols.append(acc)
        ari_cols.append(ari)
        nmi_cols.append(nmi)
    return (np.column_stack(acc_cols),
            np.column_stack(ari_cols) if single_label else None,
            np.column_stack(nmi_cols) if single_label else None)


def copy_main_criteria_zscore(out_root, name, levels):
    ids, _disp, _dirs = c.clustering_method_meta()
    for fsr_idx, (k_subset, q) in enumerate(levels):
        for mid in ids:
            dst = crit_path(out_root, "zscore", name, fsr_idx, k_subset, q, mid)
            if os.path.exists(dst):
                arr = np.asarray(np.load(dst, allow_pickle=False), dtype=float).reshape(-1)
                if arr.shape == (q,):
                    continue
            arr, _ = c.load_main_metric(name, mid, k_subset, q)
            np.save(dst, arr)


def copy_main_raw_criteria(out_root, name, levels, variant):
    for fsr_idx, (k_subset, q) in enumerate(levels):
        for mid in RAW_INPUT_METHODS:
            dst = crit_path(out_root, variant, name, fsr_idx, k_subset, q, mid)
            if os.path.exists(dst):
                arr = np.asarray(np.load(dst, allow_pickle=False), dtype=float).reshape(-1)
                if arr.shape == (q,):
                    continue
            arr, _ = c.load_main_metric(name, mid, k_subset, q)
            np.save(dst, arr)


def compute_variant_dataset(cfg_base, out_root, variant, name, levels, jobs,
                            verify_zscore_clustering=False, verify_zscore_criteria=False):
    cfg_v = make_config(out_root, variant)
    exp = DatasetExperiment(cfg_v, name)
    exp.prepare()
    ds = exp.ds
    raw = np.asarray(exp._org_for_side("test"), dtype=float)
    base_scaled = np.asarray(getattr(ds, "X_scaled", ds.X), dtype=float)
    X = scaled_matrix(raw, variant, base_scaled)
    ds.X_scaled = X
    y = np.asarray(ds.y)
    multi = ds.multi_lbl_true
    single_label = name in c.SINGLE_LABEL_DATASETS

    # --- clustering partitions ---
    if variant == "zscore":
        ensure_zscore_cells(out_root, name, levels, y, single_label)
        if verify_zscore_clustering:
            exp.build_models()
            items = exp._model_items()
            for fsr_idx, (k_subset, q) in enumerate(levels):
                subsets = c.load_main_subsets(name, k_subset, q)
                for mname, model in items:
                    # Recompute first subset of this level and compare with main partition.
                    lab_new = np.asarray(clone(model).fit_predict(X[:, subsets[0]]))
                    lab_main, acc_main, _ = c.load_main_rawclust(name, k_subset, q, mname)
                    acc_new = float(_cluster_labels_to_acc(lab_new, y, multi, X[:, subsets[0]]))
                    d = abs(acc_new - float(acc_main[0]))
                    qc_path = os.path.join(out_root, "results", "smoke_clustering_zscore_qc.csv")
                    os.makedirs(os.path.dirname(qc_path), exist_ok=True)
                    row = {"dataset": name, "fsr_idx": fsr_idx, "k_subset": k_subset,
                           "q": q, "model": mname, "subset": 0,
                           "acc_new": acc_new, "acc_main": float(acc_main[0]),
                           "abs_diff": d, "passed": bool(d <= 1e-12)}
                    df = pd.DataFrame([row])
                    if os.path.exists(qc_path):
                        old = pd.read_csv(qc_path)
                        df = pd.concat([old, df], ignore_index=True)
                    df.to_csv(qc_path, index=False, encoding="utf-8")
                    if d > 1e-12:
                        raise RuntimeError(f"zscore clustering baseline mismatch {name}/{mname}: {d}")
    else:
        exp.build_models()
        model_items = exp._model_items()
        tasks = []
        cells = []
        for fsr_idx, (k_subset, q) in enumerate(levels):
            subsets = c.load_main_subsets(name, k_subset, q)
            for mname, model in model_items:
                cp = cell_path(out_root, variant, name, fsr_idx, k_subset, q, mname)
                if os.path.exists(cp):
                    z = np.load(cp, allow_pickle=False)
                    if z["labels"].shape == (q, len(y)) and np.asarray(z["acc"]).shape == (q,):
                        continue
                cells.append((fsr_idx, k_subset, q, subsets, mname, model, cp))
        # Enumerate blocks, block-major so slow cells do not tail-pin.
        for ci, (fsr_idx, k_subset, q, subsets, mname, model, cp) in enumerate(cells):
            for lo in range(0, q, BLOCK):
                hi = min(lo + BLOCK, q)
                if os.path.exists(part_path(cp, lo, hi)):
                    continue
                tasks.append((ci, lo, hi))
        tasks.sort(key=lambda t: (t[1], t[0]))
        log.info("[%s][%s] clustering: %d cells, %d blocks, jobs=%d",
                 name, variant, len(cells), len(tasks), jobs)
        done = 0
        t0 = time.time()
        if tasks:
            def _do(ci, lo, hi):
                fsr_idx, k_subset, q, subsets, mname, model, cp = cells[ci]
                labels, accs = _fit_block(X, subsets, y, multi, model, lo, hi)
                pp = part_path(cp, lo, hi)
                tmp = pp + ".tmp.npz"
                np.savez_compressed(tmp, labels=labels, acc=accs, lo=lo, hi=hi)
                os.replace(tmp, pp)
                return ci, lo, hi

            for ci, lo, hi in Parallel(n_jobs=jobs, prefer="processes", return_as="generator_unordered")(
                    delayed(_do)(ci, lo, hi) for ci, lo, hi in tasks):
                done += 1
                if done % 25 == 0 or done == len(tasks):
                    log.info("[%s][%s] blocks %d/%d %.1fs", name, variant, done,
                             len(tasks), time.time() - t0)
        # Combine parts per cell and write final raw-label cache.
        for fsr_idx, k_subset, q, subsets, mname, model, cp in cells:
            parts = []
            for lo in range(0, q, BLOCK):
                hi = min(lo + BLOCK, q)
                pp = part_path(cp, lo, hi)
                if not os.path.exists(pp):
                    raise RuntimeError(f"missing part {pp}")
                z = np.load(pp, allow_pickle=False)
                parts.append((lo, hi, z["labels"], np.asarray(z["acc"], dtype=float)))
            parts.sort(key=lambda t: t[0])
            labels = np.concatenate([p[2] for p in parts], axis=0)
            acc = np.concatenate([p[3] for p in parts], axis=0)
            if labels.shape != (q, len(y)):
                raise RuntimeError(f"{name}/{mname} k={k_subset}: labels {labels.shape}")
            if single_label:
                ari = np.array([adjusted_rand_score(y, lab) for lab in labels], dtype=float)
                nmi = np.array([normalized_mutual_info_score(y, lab, average_method="arithmetic")
                                for lab in labels], dtype=float)
            else:
                ari = np.full(q, np.nan)
                nmi = np.full(q, np.nan)
            np.savez_compressed(cp, labels=labels, acc=acc, ari=ari, nmi=nmi,
                                dataset=np.asarray(name), variant=np.asarray(variant),
                                fsr_idx=np.asarray(fsr_idx), k=np.asarray(k_subset),
                                q=np.asarray(q), model=np.asarray(mname))
            for lo in range(0, q, BLOCK):
                try:
                    os.remove(part_path(cp, lo, min(lo + BLOCK, q)))
                except OSError:
                    pass
        log.info("[%s][%s] clustering done", name, variant)

    # --- criteria side ---
    ids, _displays, _dirs = c.clustering_method_meta(cfg_base)
    if variant == "zscore":
        copy_main_criteria_zscore(out_root, name, levels)
        if verify_zscore_criteria:
            compute_criteria_columns(cfg_base, out_root, variant, name, levels, jobs,
                                     verify_against_main=True, force_recompute=True)
    else:
        copy_main_raw_criteria(out_root, name, levels, variant)
        compute_criteria_columns(cfg_base, out_root, variant, name, levels, jobs,
                                 verify_against_main=False)
    return exp


def _concrete_column_worker(out_root, variant, name, fsr_idx, k_subset, q, cp):
    """Process-isolated Concrete AE column (PyTorch RNG is process-global)."""
    cfg_v = make_config(out_root, variant)
    exp = DatasetExperiment(cfg_v, name)
    exp.prepare()
    ds = exp.ds
    raw = np.asarray(exp._org_for_side("test"), dtype=float)
    base_scaled = np.asarray(getattr(ds, "X_scaled", ds.X), dtype=float)
    X = scaled_matrix(raw, variant, base_scaled)
    ds.X_scaled = X
    exp.fsf_order = ["concrete_ae"]
    # ConcreteAE ignores `stats`; per-method component parsing would otherwise
    # trigger expensive clustering-irrelevant ReliefF kernels in every worker.
    stats = None
    sel = build_selectors(cfg_v, "clustering", ["concrete_ae"],
                          params_override=exp.params_override)[0]
    sel.with_highdim(exp._hd(), exp.task, ds.num_clusters)
    subsets = c.load_main_subsets(name, k_subset, q)
    y_metric = ds.y
    X_org = exp._org_for_side("test")
    fn = getattr(sel, "criterion_column", None)
    if callable(fn):
        vals = np.asarray(fn(stats, X, y_metric, X_org, subsets), dtype=float).reshape(-1)
    else:
        vals = np.asarray([sel.criterion(stats, X, y_metric, X_org, subsets[i])
                           for i in range(q)], dtype=float)
    if vals.shape != (q,):
        raise RuntimeError(f"{name}/concrete_ae k={k_subset}: len {vals.shape} != {q}")
    tmp = cp + ".tmp.npy"
    np.save(tmp, vals)
    os.replace(tmp, cp)
    return "concrete_ae", k_subset


def _normal_column_worker(out_root, variant, name, fsr_idx, k_subset, q, mid, cp, all_ids, max_k):
    """Process-isolated normal criterion column (avoids Python-GIL-bound methods)."""
    cfg_v = make_config(out_root, variant)
    exp = DatasetExperiment(cfg_v, name)
    exp.prepare()
    ds = exp.ds
    raw = np.asarray(exp._org_for_side("test"), dtype=float)
    base_scaled = np.asarray(getattr(ds, "X_scaled", ds.X), dtype=float)
    X = scaled_matrix(raw, variant, base_scaled)
    ds.X_scaled = X
    exp.fsf_order = list(all_ids)
    stats = exp._load_or_build_stats()
    y_metric = ds.y
    X_org = exp._org_for_side("test")
    hd = exp._hd()
    sel = build_selectors(cfg_v, "clustering", [mid],
                          params_override=exp.params_override)[0]
    sel.with_highdim(hd, exp.task, ds.num_clusters)
    gate = getattr(sel, "set_criterion_gate", None)
    if callable(gate):
        gate(max_k)
    Xm = X_org if getattr(sel, "input", "standardized") == "raw" else X
    subsets = c.load_main_subsets(name, k_subset, q)
    if mid in ("laplacian_score", "spectrum", "ndfs"):
        fn_fast = {"laplacian_score": e2_fast.laplacian_criterion_k,
                   "spectrum": e2_fast.spectrum_criterion_k,
                   "ndfs": e2_fast.ndfs_criterion_k}[mid]
        vals = np.asarray([fn_fast(sel, Xm, subsets[i], 5) for i in range(q)],
                          dtype=float).reshape(-1)
    else:
        fn = getattr(sel, "criterion_column", None)
        if callable(fn):
            vals = np.asarray(fn(stats, Xm, y_metric, X_org, subsets), dtype=float).reshape(-1)
        else:
            vals = np.asarray([sel.criterion(stats, Xm, y_metric, X_org, subsets[i])
                               for i in range(q)], dtype=float)
    if vals.shape != (q,):
        raise RuntimeError(f"{name}/{mid} k={k_subset}: criterion len {vals.shape} != {q}")
    tmp = cp + ".tmp.npy"
    np.save(tmp, vals)
    os.replace(tmp, cp)
    return mid, k_subset


def _normal_chunk_worker(out_root, variant, name, fsr_idx, k_subset, q, mid,
                         all_ids, max_k, lo, hi):
    """Process-isolated slice [lo,hi) of a normal criterion column."""
    cfg_v = make_config(out_root, variant)
    exp = DatasetExperiment(cfg_v, name)
    exp.prepare()
    ds = exp.ds
    raw = np.asarray(exp._org_for_side("test"), dtype=float)
    base_scaled = np.asarray(getattr(ds, "X_scaled", ds.X), dtype=float)
    X = scaled_matrix(raw, variant, base_scaled)
    ds.X_scaled = X
    exp.fsf_order = list(all_ids)
    stats = exp._load_or_build_stats()
    y_metric = ds.y
    X_org = exp._org_for_side("test")
    hd = exp._hd()
    sel = build_selectors(cfg_v, "clustering", [mid],
                          params_override=exp.params_override)[0]
    sel.with_highdim(hd, exp.task, ds.num_clusters)
    gate = getattr(sel, "set_criterion_gate", None)
    if callable(gate):
        gate(max_k)
    Xm = X_org if getattr(sel, "input", "standardized") == "raw" else X
    subsets = c.load_main_subsets(name, k_subset, q)
    fn = getattr(sel, "criterion_column", None)
    if callable(fn):
        sub = subsets[lo:hi]
        vals = np.asarray(fn(stats, Xm, y_metric, X_org, sub), dtype=float).reshape(-1)
    else:
        vals = np.asarray([sel.criterion(stats, Xm, y_metric, X_org, subsets[i])
                           for i in range(lo, hi)], dtype=float)
    if vals.shape != (hi - lo,):
        raise RuntimeError(f"{name}/{mid} k={k_subset} [{lo}:{hi}]: len {vals.shape}")
    return mid, k_subset, lo, hi, vals


def _concrete_chunk_worker(out_root, variant, name, fsr_idx, k_subset, q, lo, hi):
    """Process-isolated slice of a Concrete-AE criterion column."""
    cfg_v = make_config(out_root, variant)
    exp = DatasetExperiment(cfg_v, name)
    exp.prepare()
    ds = exp.ds
    raw = np.asarray(exp._org_for_side("test"), dtype=float)
    base_scaled = np.asarray(getattr(ds, "X_scaled", ds.X), dtype=float)
    X = scaled_matrix(raw, variant, base_scaled)
    ds.X_scaled = X
    exp.fsf_order = ["concrete_ae"]
    stats = None
    sel = build_selectors(cfg_v, "clustering", ["concrete_ae"],
                          params_override=exp.params_override)[0]
    sel.with_highdim(exp._hd(), exp.task, ds.num_clusters)
    subsets = c.load_main_subsets(name, k_subset, q)
    y_metric = ds.y
    X_org = exp._org_for_side("test")
    vals = np.empty(hi - lo, dtype=float)
    for j, i in enumerate(range(lo, hi)):
        vals[j] = float(sel.criterion(stats, X, y_metric, X_org, subsets[i]))
    return "concrete_ae", k_subset, lo, hi, vals


def compute_criteria_columns(cfg_base, out_root, variant, name, levels, jobs,
                             verify_against_main=False, force_recompute=False):
    cfg_v = make_config(out_root, variant)
    exp = DatasetExperiment(cfg_v, name)
    exp.prepare()
    ds = exp.ds
    raw = np.asarray(exp._org_for_side("test"), dtype=float)
    base_scaled = np.asarray(getattr(ds, "X_scaled", ds.X), dtype=float)
    X = scaled_matrix(raw, variant, base_scaled)
    if variant == "zscore":
        # Validate our transform reproduces the main standardized view.
        if not np.allclose(X, base_scaled, atol=1e-12, rtol=0):
            raise RuntimeError("zscore transform differs from main ds.X_scaled")
    ds.X_scaled = X
    ids, _displays, _dirs = c.clustering_method_meta(cfg_base)
    methods_to_compute = [m for m in ids if m not in RAW_INPUT_METHODS]
    # Include all 16 methods when building shared stats so Concrete-AE's extra
    # components are cached once in the parent before process workers read them.
    exp.fsf_order = list(ids)
    # Ensure shared stats are computed once in parent before thread workers read them.
    t0 = time.time()
    stats = exp._load_or_build_stats()
    log.info("[%s][%s] shared stats ready %.1fs", name, variant, time.time() - t0)
    y_metric = ds.y
    X_org = exp._org_for_side("test")
    hd = exp._hd()
    max_k = max(k for k, _ in levels)
    cols_normal, cols_concrete = [], []
    for fsr_idx, (k_subset, q) in enumerate(levels):
        subsets = c.load_main_subsets(name, k_subset, q)
        for mid in methods_to_compute:
            cp = crit_path(out_root, variant, name, fsr_idx, k_subset, q, mid)
            if (not force_recompute) and os.path.exists(cp):
                arr = np.asarray(np.load(cp, allow_pickle=False), dtype=float).reshape(-1)
                if arr.shape == (q,):
                    continue
            if mid == "concrete_ae":
                cols_concrete.append((fsr_idx, k_subset, q, subsets, mid, cp))
            else:
                cols_normal.append((fsr_idx, k_subset, q, subsets, mid, cp))
    t0 = time.time()
    log.info("[%s][%s] criterion columns: normal=%d concrete=%d, jobs=%d",
             name, variant, len(cols_normal), len(cols_concrete), jobs)

    def _one(fsr_idx, k_subset, q, subsets, mid, cp):
        sel = build_selectors(cfg_v, "clustering", [mid],
                              params_override=exp.params_override)[0]
        sel.with_highdim(hd, exp.task, ds.num_clusters)
        gate = getattr(sel, "set_criterion_gate", None)
        if callable(gate):
            gate(max_k)
        Xm = X_org if getattr(sel, "input", "standardized") == "raw" else X
        if mid in ("laplacian_score", "spectrum", "ndfs"):
            # Fast argpartition graph implementation, identical to skfeature
            # construct_W binary cosine kNN (verified by z-score QC vs main).
            fn_fast = {"laplacian_score": e2_fast.laplacian_criterion_k,
                       "spectrum": e2_fast.spectrum_criterion_k,
                       "ndfs": e2_fast.ndfs_criterion_k}[mid]
            vals = np.asarray([fn_fast(sel, Xm, subsets[i], 5) for i in range(q)],
                              dtype=float).reshape(-1)
        else:
            fn = getattr(sel, "criterion_column", None)
            if callable(fn):
                vals = np.asarray(fn(stats, Xm, y_metric, X_org, subsets), dtype=float).reshape(-1)
            else:
                vals = np.asarray([sel.criterion(stats, Xm, y_metric, X_org, subsets[i])
                                   for i in range(q)], dtype=float)
        if vals.shape != (q,):
            raise RuntimeError(f"{name}/{mid} k={k_subset}: criterion len {vals.shape} != {q}")
        tmp = cp + ".tmp.npy"
        np.save(tmp, vals)
        os.replace(tmp, cp)
        return mid, k_subset

    other_normal, rep_cols, rep_tasks = [], [], []
    for a in cols_normal:
        if a[4] == "rep_entropy":
            rep_cols.append(a)
            q = a[2]
            for lo in range(0, q, 10):
                hi = min(lo + 10, q)
                pp = a[5] + f".part{lo:03d}_{hi:03d}.npy"
                if not os.path.exists(pp):
                    rep_tasks.append((a, lo, hi, pp))
        else:
            other_normal.append(a)
    if other_normal:
        for _res in Parallel(n_jobs=min(jobs, len(other_normal)), prefer="processes")(
                delayed(_normal_column_worker)(out_root, variant, name,
                                               a[0], a[1], a[2], a[4], a[5],
                                               list(ids), max_k)
                for a in other_normal):
            pass
    if rep_tasks:
        rep_cp = {(a[4], a[1]): a[5] for a in rep_cols}
        for mid, k_subset, lo, hi, vals in Parallel(
                n_jobs=min(jobs, len(rep_tasks)), prefer="processes")(
                delayed(_normal_chunk_worker)(out_root, variant, name,
                                              a[0], a[1], a[2], a[4],
                                              list(ids), max_k, lo, hi)
                for a, lo, hi, pp in rep_tasks):
            pp = rep_cp[(mid, k_subset)] + f".part{lo:03d}_{hi:03d}.npy"
            tmp = pp + ".tmp.npy"
            np.save(tmp, vals)
            os.replace(tmp, pp)
    for fsr_idx, k_subset, q, subsets, mid, cp in rep_cols:
        parts = [np.load(cp + f".part{lo:03d}_{min(lo + 10, q):03d}.npy",
                         allow_pickle=False).reshape(-1)
                 for lo in range(0, q, 10)]
        vals = np.concatenate(parts).astype(float)
        if vals.shape != (q,):
            raise RuntimeError(f"{name}/{mid} k={k_subset}: len {vals.shape} != {q}")
        tmp = cp + ".tmp.npy"
        np.save(tmp, vals)
        os.replace(tmp, cp)
        for lo in range(0, q, 10):
            try:
                os.remove(cp + f".part{lo:03d}_{min(lo + 10, q):03d}.npy")
            except OSError:
                pass
    log.info("[%s][%s] criteria normal stage done %.1fs", name, variant, time.time() - t0)

    if cols_concrete:
        conc_cp = {k_subset: a[5] for a in cols_concrete for k_subset in [a[1]]}
        conc_tasks = []
        for a in cols_concrete:
            q = a[2]
            for lo in range(0, q, 10):
                hi = min(lo + 10, q)
                pp = a[5] + f".part{lo:03d}_{hi:03d}.npy"
                if not os.path.exists(pp):
                    conc_tasks.append((a, lo, hi))
        if conc_tasks:
            for mid, k_subset, lo, hi, vals in Parallel(
                    n_jobs=min(jobs, len(conc_tasks)), prefer="processes")(
                    delayed(_concrete_chunk_worker)(out_root, variant, name,
                                                    a[0], a[1], a[2], lo, hi)
                    for a, lo, hi in conc_tasks):
                pp = conc_cp[k_subset] + f".part{lo:03d}_{hi:03d}.npy"
                tmp = pp + ".tmp.npy"
                np.save(tmp, vals)
                os.replace(tmp, pp)
        for fsr_idx, k_subset, q, subsets, mid, cp in cols_concrete:
            parts = [np.load(cp + f".part{lo:03d}_{min(lo + 10, q):03d}.npy",
                             allow_pickle=False).reshape(-1)
                     for lo in range(0, q, 10)]
            vals = np.concatenate(parts).astype(float)
            if vals.shape != (q,):
                raise RuntimeError(f"{name}/{mid} k={k_subset}: len {vals.shape} != {q}")
            tmp = cp + ".tmp.npy"
            np.save(tmp, vals)
            os.replace(tmp, cp)
            for lo in range(0, q, 10):
                try:
                    os.remove(cp + f".part{lo:03d}_{min(lo + 10, q):03d}.npy")
                except OSError:
                    pass
    log.info("[%s][%s] criteria done %.1fs", name, variant, time.time() - t0)

    if verify_against_main:
        qc_rows = []
        for fsr_idx, (k_subset, q) in enumerate(levels):
            for mid in ids:
                cp = crit_path(out_root, variant, name, fsr_idx, k_subset, q, mid)
                rec = np.asarray(np.load(cp, allow_pickle=False), dtype=float).reshape(-1)
                main_arr, _ = c.load_main_metric(name, mid, k_subset, q)
                d = float(np.max(np.abs(rec - main_arr))) if rec.shape == main_arr.shape else np.inf
                tol = 1e-6 if mid in ("mpmr", "concrete_ae") else TOL
                qc_rows.append({"dataset": name, "variant": variant, "fsr_idx": fsr_idx,
                                "k_subset": k_subset, "q": q, "method_id": mid,
                                "max_abs_diff_vs_main": d, "passed": bool(d <= tol)})
        qdf = pd.DataFrame(qc_rows)
        qp = os.path.join(out_root, "results", "smoke_criteria_zscore_qc.csv")
        os.makedirs(os.path.dirname(qp), exist_ok=True)
        if os.path.exists(qp):
            old = pd.read_csv(qp)
            qdf = pd.concat([old, qdf], ignore_index=True).drop_duplicates(
                subset=["dataset", "fsr_idx", "method_id"], keep="last")
        qdf.to_csv(qp, index=False, encoding="utf-8")
        if not qdf["passed"].all():
            bad = qdf[~qdf["passed"]].sort_values("max_abs_diff_vs_main", ascending=False)
            log.error("zscore criteria QC failures:\n%s", bad.head(20).to_string())
            raise RuntimeError(f"zscore criteria QC failed for {len(bad)} cells")
    return exp


def compute_all_cac(out_root, datasets, variants, levels_by_ds):
    cfg = Config()
    ids, displays, dirs = c.clustering_method_meta(cfg)
    all_rows = []
    for name in datasets:
        exp, _sels, _hd = None, None, None
        # need y only; load without clustering compute
        cfg_tmp = make_config(out_root, "zscore")
        exp = DatasetExperiment(cfg_tmp, name)
        exp.prepare()
        y = np.asarray(exp.ds.y)
        single_label = name in c.SINGLE_LABEL_DATASETS
        for variant in variants:
            for fsr_idx, (k_subset, q) in enumerate(levels_by_ds[name]):
                fsr = c.FSR_NOMINAL[fsr_idx]
                # criteria matrix in canonical 16-method order
                cols = []
                for mid in ids:
                    cp = crit_path(out_root, variant, name, fsr_idx, k_subset, q, mid)
                    if not os.path.exists(cp):
                        raise RuntimeError(f"missing criterion {cp}")
                    cols.append(np.asarray(np.load(cp, allow_pickle=False), dtype=float).reshape(q))
                metrics = np.column_stack(cols)
                ta_acc, ta_ari, ta_nmi = load_e1_ta(out_root, variant, name, fsr_idx,
                                                     k_subset, q, y, single_label)
                ta = {"ACC": ta_acc}
                if single_label and ta_ari is not None:
                    ta["ARI"] = ta_ari
                    ta["NMI"] = ta_nmi
                rows = c.compute_condition_rows(
                    name, fsr_idx, fsr, k_subset, q, metrics, ta,
                    c.MODEL_ORDER, ids, displays, dirs, extra={"scaling": variant})
                all_rows.extend(rows)
    return pd.DataFrame(all_rows)


def summarize_scaling(unit_df, out_root):
    outd = os.path.join(out_root, "results")
    os.makedirs(outd, exist_ok=True)
    unit_path = os.path.join(outd, "unit_scaling.csv")
    unit_df.to_csv(unit_path, index=False, encoding="utf-8")
    g = unit_df.groupby(["scaling", "objective", "method_id", "method"], as_index=False)
    summ = g.agg(
        n_cells=("cac_spearman", "size"),
        n_datasets=("dataset", "nunique"),
        mean_cac=("cac_spearman", "mean"),
        sd_cac=("cac_spearman", "std"),
        mean_abs_cac=("cac_spearman", lambda s: float(np.mean(np.abs(s)))),
        max_abs_cac=("cac_spearman", lambda s: float(np.max(np.abs(s)))),
        frac_abs_gt_015=("cac_spearman", lambda s: float(np.mean(np.abs(s) > 0.139))),
    )
    # Add delta vs zscore at method-level aggregation.
    z = summ[summ["scaling"] == "zscore"][["objective", "method_id", "mean_cac"]]
    z = z.rename(columns={"mean_cac": "zscore_mean_cac"})
    summ = summ.merge(z, on=["objective", "method_id"], how="left")
    summ["delta_vs_zscore"] = summ["mean_cac"] - summ["zscore_mean_cac"]
    summ_path = os.path.join(outd, "summary_scaling_by_method.csv")
    summ.to_csv(summ_path, index=False, encoding="utf-8")
    return unit_path, summ_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--max-levels", type=int, default=5)
    ap.add_argument("--variants", nargs="*", default=VARIANTS)
    ap.add_argument("--jobs", type=int, default=18)
    ap.add_argument("--out-subdir", default="full")
    ap.add_argument("--verify-zscore-clustering", action="store_true")
    ap.add_argument("--verify-zscore-criteria", action="store_true")
    args = ap.parse_args()

    out_root = os.path.join(c.ROOT, "scaling_sensitivity", args.out_subdir)
    c.ensure_dir(out_root)
    c.configure_logging(os.path.join(c.ROOT, "logs", f"scaling_sensitivity_{args.out_subdir}.log"))
    names = args.datasets or c.CLUSTERING_DATASETS
    levels_by_ds = {name: c.parse_subset_levels(name, args.max_levels) for name in names}
    cfg = Config()
    for name in names:
        log.info("===== [%s] variants=%s levels=%d =====", name, args.variants,
                 len(levels_by_ds[name]))
        # Ensure zscore baseline cells/criteria exist (copy from main) for all variants runs.
        if "zscore" in args.variants:
            exp0 = DatasetExperiment(make_config(out_root, "zscore"), name)
            exp0.prepare()
            y0 = np.asarray(exp0.ds.y)
            ensure_zscore_cells(out_root, name, levels_by_ds[name], y0,
                                name in c.SINGLE_LABEL_DATASETS)
            copy_main_criteria_zscore(out_root, name, levels_by_ds[name])
            if args.verify_zscore_clustering or args.verify_zscore_criteria:
                compute_variant_dataset(cfg, out_root, "zscore", name, levels_by_ds[name],
                                        args.jobs,
                                        verify_zscore_clustering=args.verify_zscore_clustering,
                                        verify_zscore_criteria=args.verify_zscore_criteria)
        for variant in args.variants:
            if variant == "zscore":
                continue
            compute_variant_dataset(cfg, out_root, variant, name, levels_by_ds[name],
                                    args.jobs)
        log.info("===== [%s] all requested variants done =====", name)

    # CAC and summaries from what has been computed.
    variants_present = []
    for v in args.variants:
        ok = True
        for name in names:
            for fsr_idx, (k_subset, q) in enumerate(levels_by_ds[name]):
                for mid in c.FSF_ORDER_CLUSTERING:
                    if not os.path.exists(crit_path(out_root, v, name, fsr_idx, k_subset, q, mid)):
                        ok = False
                        break
                if not ok:
                    break
            if not ok:
                break
        if ok:
            variants_present.append(v)
    if variants_present:
        unit_df = compute_all_cac(out_root, names, variants_present, levels_by_ds)
        unit_path, summ_path = summarize_scaling(unit_df, out_root)
        print(f"[done] unit={unit_path} summary={summ_path} rows={len(unit_df)}")
    else:
        print("[done] no complete variants")
    return 0


if __name__ == "__main__":
    sys.exit(main())