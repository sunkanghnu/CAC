"""Experiment 3: clustering-number K and single-factor model-hyperparameter sensitivity.

Reuses main-experiment criterion scores and subsets; only clustering partitions are
recomputed (and cached as raw q x n labels).  Primary model for the K grid is KMS;
silhouette-based K selection uses K in {2,...,6} on a fixed row subsample (<=2000).
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.metrics import (adjusted_rand_score, normalized_mutual_info_score,
                             silhouette_score)

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)
import common as c  # noqa: E402
from fseval.config import Config  # noqa: E402
from fseval.pipeline import DatasetExperiment, _cluster_labels_to_acc  # noqa: E402
from fseval.logging_utils import get_logger  # noqa: E402

log = get_logger()

E3_DATASETS = ["bankruptcy", "obesity", "parkinsons", "ionosphere", "coil20"]
BLOCK = 25
SIL_K_CANDIDATES = [2, 3, 4, 5, 6]
TOL = 1e-12


def make_config(out_root):
    cfg = Config()
    cfg.cache_dir = os.path.join(out_root, "cache", "pipeline")
    cfg.result_dir = os.path.join(out_root, "results_pipeline")
    os.makedirs(cfg.cache_dir, exist_ok=True)
    os.makedirs(cfg.result_dir, exist_ok=True)
    cfg.experiment["parallel"]["jobs"] = 1
    return cfg


def cell_path(out_root, dataset, cond_id, fsr_idx, k_subset, q):
    d = os.path.join(out_root, "cache", "rawclust", dataset, cond_id)
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"fsr{fsr_idx}_k{k_subset}_q{q}.npz")


def part_path(cell_p, lo, hi):
    d = os.path.join(os.path.dirname(cell_p), "parts")
    os.makedirs(d, exist_ok=True)
    base = os.path.basename(cell_p)[:-4]
    return os.path.join(d, f"{base}_part{lo:03d}_{hi:03d}.npz")


def k_grid_for(k_true: int):
    return sorted(set(max(2, int(k_true) + d) for d in (-2, -1, 0, 1, 2)))


def build_conditions(name: str, k_true: int):
    conds = []
    # Baseline 5 models (default main configurations; copied from main rawclust cache).
    for m in c.MODEL_ORDER:
        conds.append({"id": f"baseline_{m}", "type": "baseline", "base_model": m,
                      "K": None, "K_setting": None})
    # K grid (KMeans).
    for K in k_grid_for(k_true):
        conds.append({"id": f"KMS_K{K}", "type": "K_grid", "base_model": "KMS",
                      "K": int(K), "K_setting": int(K)})
    if name != "coil20":
        conds.append({"id": "silhouette_KMS", "type": "silhouette", "base_model": "KMS",
                      "use_K_candidates": SIL_K_CANDIDATES})
    # Single-factor hyperparameters.
    conds.append({"id": "KMS_ninit50", "type": "hyper", "base_model": "KMS",
                  "param": "n_init=50"})
    conds.append({"id": "AGC_average", "type": "hyper", "base_model": "AGC",
                  "param": "linkage=average"})
    conds.append({"id": "SPC_nn20", "type": "hyper", "base_model": "SPC",
                  "param": "n_neighbors=20"})
    conds.append({"id": "DBC_x2", "type": "hyper", "base_model": "DBC",
                  "param": "min_cluster_size,min_samples x2"})
    conds.append({"id": "BIR_thr02", "type": "hyper", "base_model": "BIR",
                  "param": "threshold=0.2", "threshold": 0.2})
    conds.append({"id": "BIR_thr08", "type": "hyper", "base_model": "BIR",
                  "param": "threshold=0.8", "threshold": 0.8})
    return conds


def make_condition_model(cond, base_items):
    base = base_items[cond["base_model"]]
    if cond["type"] == "K_grid":
        return KMeans(n_clusters=int(cond["K"]), n_init=10, random_state=42)
    if cond["type"] == "hyper":
        m = clone(base)
        cid = cond["id"]
        if cid == "KMS_ninit50":
            m.set_params(n_init=50)
        elif cid == "AGC_average":
            m.set_params(linkage="average")
        elif cid == "SPC_nn20":
            m.set_params(n_neighbors=20)
        elif cid == "DBC_x2":
            p = base.get_params()
            mc = p.get("min_cluster_size", 5)
            ms = p.get("min_samples", mc)
            if ms is None:
                ms = mc
            m.set_params(min_cluster_size=int(mc) * 2, min_samples=int(ms) * 2)
        elif cid in ("BIR_thr02", "BIR_thr08"):
            m.set_params(threshold=float(cond["threshold"]))
        else:
            raise ValueError(cid)
        return m
    raise ValueError(f"unexpected condition type {cond['type']}")


def enrich_cell_from_main(out_root, name, cond_id, model_name, fsr_idx, k_subset, q, y):
    cp = cell_path(out_root, name, cond_id, fsr_idx, k_subset, q)
    if os.path.exists(cp):
        z = np.load(cp, allow_pickle=False)
        if z["labels"].shape == (q, len(y)) and np.asarray(z["acc"]).shape == (q,):
            return cp
    labels, acc, src = c.load_main_rawclust(name, k_subset, q, model_name)
    if labels.shape != (q, len(y)):
        raise RuntimeError(f"main rawclust shape mismatch {name}/{model_name} {labels.shape} != {(q, len(y))}")
    ari = np.array([adjusted_rand_score(y, lab) for lab in labels], dtype=float)
    nmi = np.array([normalized_mutual_info_score(y, lab, average_method="arithmetic")
                    for lab in labels], dtype=float)
    np.savez_compressed(cp, labels=labels, acc=np.asarray(acc, dtype=float), ari=ari, nmi=nmi,
                        dataset=np.asarray(name), condition=np.asarray(cond_id),
                        fsr_idx=np.asarray(fsr_idx), k=np.asarray(k_subset),
                        q=np.asarray(q), source_path=np.asarray(src))
    return cp


def _fit_block_normal(X, subsets, y, model, lo, hi, compute_metrics=True):
    m = hi - lo
    labels = np.empty((m, X.shape[0]), dtype=np.int16)
    accs = np.empty(m, dtype=float)
    ari = np.empty(m, dtype=float) if compute_metrics else None
    nmi = np.empty(m, dtype=float) if compute_metrics else None
    for j, i in enumerate(range(lo, hi)):
        Xs = X[:, subsets[i]]
        lab = np.asarray(clone(model).fit_predict(Xs))
        labels[j] = lab.astype(np.int16, copy=False)
        lab = labels[j]
        accs[j] = float(_cluster_labels_to_acc(lab, y, None, Xs))
        if compute_metrics:
            ari[j] = adjusted_rand_score(y, lab)
            nmi[j] = normalized_mutual_info_score(y, lab, average_method="arithmetic")
    return labels, accs, ari, nmi


def _fit_block_silhouette(X, subsets, y, rows_sub, lo, hi, k_candidates):
    m = hi - lo
    labels = np.empty((m, X.shape[0]), dtype=np.int16)
    accs = np.empty(m, dtype=float)
    ari = np.empty(m, dtype=float)
    nmi = np.empty(m, dtype=float)
    k_chosen = np.empty(m, dtype=np.int16)
    sil_best = np.full(m, np.nan, dtype=float)
    Xs_rows = None
    for j, i in enumerate(range(lo, hi)):
        Xs = X[:, subsets[i]]
        best_k, best_score, best_lab = None, -np.inf, None
        for K in k_candidates:
            km = KMeans(n_clusters=int(K), n_init=10, random_state=42)
            lab = np.asarray(km.fit_predict(Xs))
            sub_labels = lab[rows_sub]
            if len(np.unique(sub_labels)) < 2 or len(np.unique(sub_labels)) >= len(sub_labels) - 1:
                score = -np.inf
            else:
                score = float(silhouette_score(Xs[rows_sub], sub_labels))
            if score > best_score:
                best_score, best_k, best_lab = score, int(K), lab
        if best_lab is None:
            # Extremely unlikely fallback: K=2 KMeans.
            best_k = int(k_candidates[0])
            best_lab = np.asarray(KMeans(n_clusters=best_k, n_init=10, random_state=42).fit_predict(Xs))
        labels[j] = best_lab.astype(np.int16, copy=False)
        lab = labels[j]
        accs[j] = float(_cluster_labels_to_acc(lab, y, None, Xs))
        ari[j] = adjusted_rand_score(y, lab)
        nmi[j] = normalized_mutual_info_score(y, lab, average_method="arithmetic")
        k_chosen[j] = best_k
        sil_best[j] = best_score
    return labels, accs, ari, nmi, k_chosen, sil_best


def combine_normal_parts(cp, q, n, dataset, cond_id, fsr_idx, k_subset, condition_meta):
    parts = []
    for lo in range(0, q, BLOCK):
        hi = min(lo + BLOCK, q)
        pp = part_path(cp, lo, hi)
        if not os.path.exists(pp):
            raise RuntimeError(f"missing part {pp}")
        z = np.load(pp, allow_pickle=False)
        parts.append((lo, hi, z["labels"], np.asarray(z["acc"], dtype=float),
                      np.asarray(z["ari"], dtype=float), np.asarray(z["nmi"], dtype=float)))
    parts.sort(key=lambda t: t[0])
    labels = np.concatenate([p[2] for p in parts], axis=0)
    acc = np.concatenate([p[3] for p in parts], axis=0)
    ari = np.concatenate([p[4] for p in parts], axis=0)
    nmi = np.concatenate([p[5] for p in parts], axis=0)
    if labels.shape != (q, n):
        raise RuntimeError(f"labels shape {labels.shape} != {(q, n)}")
    np.savez_compressed(cp, labels=labels, acc=acc, ari=ari, nmi=nmi,
                        dataset=np.asarray(dataset), condition=np.asarray(cond_id),
                        fsr_idx=np.asarray(fsr_idx), k=np.asarray(k_subset),
                        q=np.asarray(q), condition_meta=np.asarray(str(condition_meta)))
    for lo in range(0, q, BLOCK):
        try:
            os.remove(part_path(cp, lo, min(lo + BLOCK, q)))
        except OSError:
            pass


def combine_silhouette_parts(cp, q, n, dataset, cond_id, fsr_idx, k_subset, condition_meta):
    parts = []
    for lo in range(0, q, BLOCK):
        hi = min(lo + BLOCK, q)
        pp = part_path(cp, lo, hi)
        if not os.path.exists(pp):
            raise RuntimeError(f"missing part {pp}")
        z = np.load(pp, allow_pickle=False)
        parts.append((lo, hi, z["labels"], np.asarray(z["acc"], dtype=float),
                      np.asarray(z["ari"], dtype=float), np.asarray(z["nmi"], dtype=float),
                      np.asarray(z["k_chosen"], dtype=np.int16),
                      np.asarray(z["sil_best"], dtype=float)))
    parts.sort(key=lambda t: t[0])
    out = {k: np.concatenate([p[i] for p in parts], axis=0)
           for i, k in [(2, "labels"), (3, "acc"), (4, "ari"), (5, "nmi"),
                        (6, "k_chosen"), (7, "sil_best")]}
    if out["labels"].shape != (q, n):
        raise RuntimeError(f"labels shape {out['labels'].shape} != {(q, n)}")
    np.savez_compressed(cp, dataset=np.asarray(dataset), condition=np.asarray(cond_id),
                        fsr_idx=np.asarray(fsr_idx), k=np.asarray(k_subset),
                        q=np.asarray(q), condition_meta=np.asarray(str(condition_meta)),
                        **out)
    for lo in range(0, q, BLOCK):
        try:
            os.remove(part_path(cp, lo, min(lo + BLOCK, q)))
        except OSError:
            pass


def run_dataset(cfg, out_root, name, levels, jobs, verify_baseline=False):
    exp = DatasetExperiment(make_config(out_root), name)
    exp.prepare()
    ds = exp.ds
    X = np.asarray(getattr(ds, "X_scaled", ds.X), dtype=float)
    y = np.asarray(ds.y)
    n, p = X.shape
    k_true = int(ds.num_clusters)
    exp.build_models()
    base_items = dict(exp._model_items())
    conds = build_conditions(name, k_true)
    log.info("[%s] n=%d p=%d K_true=%d conditions=%d levels=%d",
             name, n, p, k_true, len(conds), len(levels))

    # 1) Baseline cells copied (and enriched with ARI/NMI) from main rawclust cache.
    for cond in conds:
        if cond["type"] == "baseline":
            for fsr_idx, (k_subset, q) in enumerate(levels):
                enrich_cell_from_main(out_root, name, cond["id"], cond["base_model"],
                                      fsr_idx, k_subset, q, y)

    # 2) Smoke verification: recompute subset 0 of first level on baseline models.
    if verify_baseline and levels:
        k_subset, q = levels[0]
        subsets = c.load_main_subsets(name, k_subset, q)
        Xs = X[:, subsets[0]]
        rows = []
        for mname in c.MODEL_ORDER:
            lab = np.asarray(clone(base_items[mname]).fit_predict(Xs))
            acc_new = float(_cluster_labels_to_acc(lab, y, None, Xs))
            _lab, acc_main, _src = c.load_main_rawclust(name, k_subset, q, mname)
            d = abs(acc_new - float(acc_main[0]))
            rows.append({"dataset": name, "fsr_idx": 0, "k_subset": k_subset, "q": q,
                         "model": mname, "subset": 0, "acc_new": acc_new,
                         "acc_main": float(acc_main[0]), "abs_diff": d,
                         "passed": bool(d <= 1e-12)})
        qp = os.path.join(out_root, "results", "smoke_baseline_qc.csv")
        os.makedirs(os.path.dirname(qp), exist_ok=True)
        df = pd.DataFrame(rows)
        if os.path.exists(qp):
            df = pd.concat([pd.read_csv(qp), df], ignore_index=True).drop_duplicates(
                subset=["dataset", "fsr_idx", "model", "subset"], keep="last")
        df.to_csv(qp, index=False, encoding="utf-8")
        if not df["passed"].all():
            raise RuntimeError(f"baseline recompute mismatch: {df[~df['passed']].to_string()}")

    # 3) Enumerate missing cells for normal conditions.
    normal_cells, sil_cells = [], []
    for cond in conds:
        if cond["type"] == "baseline":
            continue
        if cond["type"] == "silhouette":
            model = None
        elif cond["type"] == "K_grid":
            model = make_condition_model(cond, base_items)
        else:
            model = make_condition_model(cond, base_items)
        for fsr_idx, (k_subset, q) in enumerate(levels):
            cp = cell_path(out_root, name, cond["id"], fsr_idx, k_subset, q)
            if os.path.exists(cp):
                z = np.load(cp, allow_pickle=False)
                ok_shape = z["labels"].shape == (q, n) and np.asarray(z["acc"]).shape == (q,)
                if cond["type"] == "silhouette":
                    ok_shape = ok_shape and "k_chosen" in z and np.asarray(z["k_chosen"]).shape == (q,)
                if ok_shape:
                    continue
            # For K grid K==K_true, reuse main KMS baseline labels (same model spec) as a cell.
            if cond["type"] == "K_grid" and int(cond["K"]) == k_true:
                enrich_cell_from_main(out_root, name, cond["id"], "KMS",
                                      fsr_idx, k_subset, q, y)
                continue
            subsets = c.load_main_subsets(name, k_subset, q)
            if cond["type"] == "silhouette":
                sil_cells.append({"cond": cond, "fsr_idx": fsr_idx, "k_subset": k_subset,
                                  "q": q, "subsets": subsets, "cp": cp})
            else:
                normal_cells.append({"cond": cond, "model": model, "fsr_idx": fsr_idx,
                                     "k_subset": k_subset, "q": q, "subsets": subsets, "cp": cp})
    # Build block tasks (block-major for balance).
    tasks = []
    for ci, cell in enumerate(normal_cells):
        q = cell["q"]
        for lo in range(0, q, BLOCK):
            hi = min(lo + BLOCK, q)
            if os.path.exists(part_path(cell["cp"], lo, hi)):
                continue
            tasks.append(("normal", ci, lo, hi))
    for ci, cell in enumerate(sil_cells):
        q = cell["q"]
        for lo in range(0, q, BLOCK):
            hi = min(lo + BLOCK, q)
            if os.path.exists(part_path(cell["cp"], lo, hi)):
                continue
            tasks.append(("sil", ci, lo, hi))
    tasks.sort(key=lambda t: (t[2], t[0], t[1]))
    log.info("[%s] clustering cells: normal=%d silhouette=%d blocks=%d jobs=%d",
             name, len(normal_cells), len(sil_cells), len(tasks), jobs)

    # Fixed row subsample for silhouette (sorted indices, shared by all K/subset).
    rng = np.random.RandomState(c.SEED)
    if n > 2000:
        rows_sub = np.sort(rng.choice(n, size=2000, replace=False))
    else:
        rows_sub = np.arange(n)

    def _do_normal(ci, lo, hi):
        cell = normal_cells[ci]
        labels, accs, ari, nmi = _fit_block_normal(
            X, cell["subsets"], y, cell["model"], lo, hi, compute_metrics=True)
        pp = part_path(cell["cp"], lo, hi)
        tmp = pp + ".tmp.npz"
        np.savez_compressed(tmp, labels=labels, acc=accs, ari=ari, nmi=nmi)
        os.replace(tmp, pp)
        return ("normal", ci, lo, hi)

    def _do_sil(ci, lo, hi):
        cell = sil_cells[ci]
        labels, accs, ari, nmi, k_ch, sil_best = _fit_block_silhouette(
            X, cell["subsets"], y, rows_sub, lo, hi,
            cell["cond"]["use_K_candidates"])
        pp = part_path(cell["cp"], lo, hi)
        tmp = pp + ".tmp.npz"
        np.savez_compressed(tmp, labels=labels, acc=accs, ari=ari, nmi=nmi,
                            k_chosen=k_ch, sil_best=sil_best)
        os.replace(tmp, pp)
        return ("sil", ci, lo, hi)

    t0 = time.time()
    done = 0
    if tasks:
        def _run(task):
            if task[0] == "normal":
                return _do_normal(task[1], task[2], task[3])
            return _do_sil(task[1], task[2], task[3])

        for _res in Parallel(n_jobs=jobs, prefer="processes", return_as="generator_unordered")(
                delayed(_run)(t) for t in tasks):
            done += 1
            if done % 25 == 0 or done == len(tasks):
                log.info("[%s] blocks %d/%d %.1fs", name, done, len(tasks), time.time() - t0)

    for cell in normal_cells:
        cond = cell["cond"]
        fsr_idx, k_subset, q = cell["fsr_idx"], cell["k_subset"], cell["q"]
        cp = cell["cp"]
        meta = {"id": cond["id"], "type": cond["type"], "base_model": cond["base_model"],
                "K": cond.get("K"), "K_setting": cond.get("K_setting"), "param": cond.get("param")}
        combine_normal_parts(cp, q, n, name, cond["id"], fsr_idx, k_subset, meta)
    for cell in sil_cells:
        cond = cell["cond"]
        fsr_idx, k_subset, q = cell["fsr_idx"], cell["k_subset"], cell["q"]
        cp = cell["cp"]
        meta = {"id": cond["id"], "type": cond["type"], "base_model": cond["base_model"],
                "K": None, "K_setting": "silhouette", "param": "silhouette_selected_K"}
        combine_silhouette_parts(cp, q, n, name, cond["id"], fsr_idx, k_subset, meta)
    log.info("[%s] clustering done in %.1fs", name, time.time() - t0)
    return exp, conds


def load_cell(out_root, name, cond_id, fsr_idx, k_subset, q):
    cp = cell_path(out_root, name, cond_id, fsr_idx, k_subset, q)
    if not os.path.exists(cp):
        raise FileNotFoundError(cp)
    return np.load(cp, allow_pickle=False)


def compute_cac_all(out_root, datasets, conds_by_ds, levels_by_ds):
    cfg = Config()
    ids, displays, dirs = c.clustering_method_meta(cfg)
    all_rows, tie_rows, sil_rows = [], [], []
    for name in datasets:
        exp = DatasetExperiment(make_config(out_root), name)
        exp.prepare()
        y = np.asarray(exp.ds.y)
        k_true = int(exp.ds.num_clusters)
        for fsr_idx, (k_subset, q) in enumerate(levels_by_ds[name]):
            fsr = c.FSR_NOMINAL[fsr_idx]
            metrics = np.column_stack([
                c.load_main_metric(name, mid, k_subset, q)[0] for mid in ids
            ])
            for cond in conds_by_ds[name]:
                z = load_cell(out_root, name, cond["id"], fsr_idx, k_subset, q)
                labels = np.asarray(z["labels"])
                acc = np.asarray(z["acc"], dtype=float).reshape(q)
                if "ari" in z and np.asarray(z["ari"]).shape == (q,):
                    ari = np.asarray(z["ari"], dtype=float)
                    nmi = np.asarray(z["nmi"], dtype=float)
                else:
                    ari = np.array([adjusted_rand_score(y, lab) for lab in labels], dtype=float)
                    nmi = np.array([normalized_mutual_info_score(y, lab, average_method="arithmetic")
                                    for lab in labels], dtype=float)
                if cond["type"] == "silhouette":
                    kc = np.asarray(z["k_chosen"], dtype=int)
                    vals, cnts = np.unique(kc, return_counts=True)
                    for v, cnt in zip(vals, cnts):
                        sil_rows.append({"dataset": name, "fsr_idx": fsr_idx, "fsr": fsr,
                                         "k_subset": k_subset, "q": q, "chosen_K": int(v),
                                         "count": int(cnt), "share": float(cnt / q)})
                ta_by_obj = {"ACC": acc[:, None], "ARI": ari[:, None], "NMI": nmi[:, None]}
                for obj, ta in ta_by_obj.items():
                    tv = ta[:, 0]
                    _u, cnts = np.unique(tv, return_counts=True)
                    tied_pairs = float(sum(int(x) * (int(x) - 1) for x in cnts))
                    pair_tot = float(q * (q - 1))
                    tie_rows.append({
                        "dataset": name, "fsr_idx": fsr_idx, "fsr": fsr,
                        "condition_type": cond["type"], "condition": cond["id"],
                        "K_setting": cond.get("K_setting"), "model": cond["base_model"],
                        "objective": obj, "n_unique_ta": int(len(_u)),
                        "tied_pair_fraction": 1.0 - tied_pairs / pair_tot if pair_tot > 0 else np.nan,
                    })
                base_model = cond["base_model"]
                rows = c.compute_condition_rows(
                    name, fsr_idx, fsr, k_subset, q, metrics, ta_by_obj,
                    [base_model], ids, displays, dirs,
                    extra={"condition_type": cond["type"], "condition": cond["id"],
                           "K_setting": cond.get("K_setting"),
                           "base_model": base_model,
                           "K_true": k_true})
                all_rows.extend(rows)
    unit = pd.DataFrame(all_rows)
    tie = pd.DataFrame(tie_rows)
    sil = pd.DataFrame(sil_rows)
    outd = os.path.join(out_root, "results")
    os.makedirs(outd, exist_ok=True)
    unit.to_csv(os.path.join(outd, "unit_e3_k_models.csv"), index=False, encoding="utf-8")
    tie.to_csv(os.path.join(outd, "tie_diagnostics.csv"), index=False, encoding="utf-8")
    sil.to_csv(os.path.join(outd, "silhouette_chosen_k.csv"), index=False, encoding="utf-8")

    g = unit.groupby(["condition_type", "condition", "K_setting", "base_model", "objective",
                      "method_id", "method"], dropna=False, as_index=False)
    summ = g.agg(
        n_cells=("cac_spearman", "size"),
        n_datasets=("dataset", "nunique"),
        mean_cac=("cac_spearman", "mean"),
        sd_cac=("cac_spearman", "std"),
        mean_abs_cac=("cac_spearman", lambda s: float(np.mean(np.abs(s)))),
        max_abs_cac=("cac_spearman", lambda s: float(np.max(np.abs(s)))),
        frac_abs_gt_0139=("cac_spearman", lambda s: float(np.mean(np.abs(s) > 0.139))),
    )
    summ.to_csv(os.path.join(outd, "summary_e3_by_condition.csv"), index=False, encoding="utf-8")
    return unit, summ, tie, sil


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--max-levels", type=int, default=5)
    ap.add_argument("--jobs", type=int, default=18)
    ap.add_argument("--out-subdir", default="full")
    ap.add_argument("--verify-baseline", action="store_true")
    args = ap.parse_args()

    out_root = os.path.join(c.ROOT, "cluster_k_and_model_sensitivity", args.out_subdir)
    c.ensure_dir(out_root)
    c.configure_logging(os.path.join(c.ROOT, "logs", f"cluster_k_and_model_sensitivity_{args.out_subdir}.log"))
    names = args.datasets or E3_DATASETS
    levels_by_ds = {name: c.parse_subset_levels(name, args.max_levels) for name in names}
    cfg = Config()
    conds_by_ds = {}
    for name in names:
        t0 = time.time()
        log.info("===== [%s] E3 start levels=%d =====", name, len(levels_by_ds[name]))
        exp, conds = run_dataset(cfg, out_root, name, levels_by_ds[name], args.jobs,
                                 verify_baseline=args.verify_baseline)
        conds_by_ds[name] = conds
        log.info("===== [%s] E3 done %.1fs =====", name, time.time() - t0)

    # Only compute CAC if every requested dataset has all cells for its conditions/levels.
    complete = True
    for name in names:
        for cond in conds_by_ds[name]:
            for fsr_idx, (k_subset, q) in enumerate(levels_by_ds[name]):
                cp = cell_path(out_root, name, cond["id"], fsr_idx, k_subset, q)
                if not os.path.exists(cp):
                    complete = False
                    log.warning("missing cell %s", cp)
    if complete:
        unit, summ, tie, sil = compute_cac_all(out_root, names, conds_by_ds, levels_by_ds)
        print(f"[done] unit rows={len(unit)} summary rows={len(summ)} silhouette rows={len(sil)}")
    else:
        print("[done] cells incomplete; CAC not computed")
    return 0


if __name__ == "__main__":
    sys.exit(main())