"""Raw-output cache and metric-sensitivity CAC for classification.

Design:
1. For every random subset and classifier, cache the *raw* test outputs:
       rawpred/<task>_k<k>_q<q>_s<seed>_<mh>_<model>.npz
   containing y_true (class indices), pred (class indices), positive-class
   score, classes and model name.
2. Derive OA / bACC / F1 / macro-F1 / AUROC from that cache only.  The
   existing baseline/ OA cache is never overwritten; the derived OA column
   is checked against it before any CAC table is written.
3. Reuse fseval.evaluation.compute_cac unchanged; only the task-accuracy
   matrix changes (OA -> bACC/F1/AUROC).

This module supports binary and multiclass classification.  Binary models
additionally retain a positive-class score for AUROC; multiclass models retain
predicted labels only, so AUROC is NaN and OA/bACC/F1/confusion remain valid.
"""
from __future__ import annotations

import os
import time

import joblib
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.base import clone
from sklearn.metrics import roc_auc_score

from . import evaluation as ev
from .logging_utils import get_logger

log = get_logger()

METRIC_VERSION = "bacc-f1-auroc-v1"
TASK_METRICS = [("OA", "oa"), ("bACC", "bacc"), ("F1", "f1"), ("AUROC", "auroc")]
SUMMARY_METRICS = ["OA", "bACC", "F1", "AUROC"]


def _positive_score(model, X, classes, pos_idx):
    """Score for the chosen positive class (higher = more positive).

    Returns None if the model exposes neither predict_proba nor
    decision_function.  For binary models the score is oriented so that
    larger values always mean "more likely to be classes[pos_idx]".
    """
    if hasattr(model, "predict_proba"):
        proba = np.asarray(model.predict_proba(X))
        if proba.ndim == 2 and proba.shape[1] == 2:
            model_classes = list(getattr(model, "classes_", classes))
            col = int(np.where(np.asarray(model_classes) == classes[pos_idx])[0][0])
            return proba[:, col].astype(np.float64)
    if hasattr(model, "decision_function"):
        d = np.asarray(model.decision_function(X))
        if d.ndim == 1:
            # Binary decision_function is oriented toward model.classes_[1].
            model_classes = list(getattr(model, "classes_", classes))
            if classes[pos_idx] != model_classes[-1]:
                d = -d
            return d.astype(np.float64)
        if d.ndim == 2 and d.shape[1] == 2:
            return d[:, 1].astype(np.float64)
    return None


def _eval_one_raw(model, X_train, y_train, X_test, selected, classes, pos_idx):
    """Fit one cloned model on one subset; return (pred_idx, score).

    Prediction and score are obtained from a single probability/decision call.
    For multiclass models only the predicted label is retained; a scalar
    positive-class score is not defined, so score is NaN.
    """
    m = clone(model)
    m.fit(X_train[:, selected], y_train)
    X_te = X_test[:, selected]
    model_classes = np.asarray(getattr(m, "classes_", classes))

    if hasattr(m, "predict_proba"):
        proba = np.asarray(m.predict_proba(X_te))
        pred = model_classes[np.argmax(proba, axis=1)]
        if proba.ndim == 2 and proba.shape[1] == 2 and pos_idx is not None:
            col = int(np.where(model_classes == classes[pos_idx])[0][0])
            score = proba[:, col].astype(np.float64)
        else:
            score = np.full(len(pred), np.nan, dtype=np.float64)
    elif hasattr(m, "decision_function"):
        d = np.asarray(m.decision_function(X_te))
        if d.ndim == 1:
            pred = model_classes[(d > 0).astype(int)]
            score = d.astype(np.float64)
            if pos_idx is not None and classes[pos_idx] != model_classes[-1]:
                score = -score
        else:
            pred = model_classes[np.argmax(d, axis=1)]
            if d.shape[1] == 2 and pos_idx is not None:
                score = d[:, 1].astype(np.float64)
                if classes[pos_idx] != model_classes[1]:
                    score = -score
            else:
                score = np.full(len(pred), np.nan, dtype=np.float64)
    else:
        pred = np.asarray(m.predict(X_te)).reshape(-1)
        score = np.full(len(pred), np.nan, dtype=np.float64)

    pred_idx = np.searchsorted(classes, pred).astype(np.int16)
    return pred_idx, score


def _run_model_block(payload):
    """Worker: cache raw predictions for one (k, model) block."""
    k = int(payload["k"])
    q = int(payload["q"])
    model_name = payload["model_name"]
    path = payload["path"]
    force = bool(payload.get("force", False))
    if os.path.exists(path) and not force:
        return path, "hit"

    X_train = payload["X_train"]
    X_test = payload["X_test"]
    y_train = payload["y_train"]
    y_test = payload["y_test"]
    classes = payload["classes"]
    pos_idx = int(payload["pos_idx"])
    subsets = payload["subsets"]
    model = payload["model"]

    preds = np.empty((q, len(y_test)), dtype=np.int16)
    scores = np.empty((q, len(y_test)), dtype=np.float32)
    t0 = time.time()
    for i, selected in enumerate(subsets):
        pred_i, score_i = _eval_one_raw(model, X_train, y_train, X_test,
                                        selected, classes, pos_idx)
        preds[i] = pred_i
        scores[i] = score_i.astype(np.float32)
        if (i + 1) % 25 == 0 or i + 1 == q:
            log.info("[rawpred] k=%d %s %d/%d (%.1fs)", k, model_name, i + 1, q,
                     time.time() - t0)

    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(
        path,
        y_true=np.searchsorted(classes, y_test).astype(np.int16),
        pred=preds,
        score=scores,
        classes=np.asarray(classes),
        model=np.asarray(model_name),
    )
    return path, "computed"


def _chunk_path(final_path, chunk, n_chunks):
    stem = final_path[:-4] if final_path.endswith(".npz") else final_path
    return f"{stem}.part{chunk:02d}of{n_chunks:02d}.npz"


def _run_model_chunk(payload):
    """Worker: cache raw predictions for one (k, model, subset-chunk).

    Chunk files are merged into the single per-model npz afterwards.  This
    keeps resume granularity at chunk level and lets SVM/RFC use all cores
    instead of one core per classifier.
    """
    k = int(payload["k"])
    model_name = payload["model_name"]
    path = payload["chunk_path"]
    force = bool(payload.get("force", False))
    if os.path.exists(path) and not force:
        return path, "hit"

    X_train = payload["X_train"]
    X_test = payload["X_test"]
    y_train = payload["y_train"]
    y_test = payload["y_test"]
    classes = payload["classes"]
    pos_idx = int(payload["pos_idx"])
    subsets = payload["subsets"]
    indices = np.asarray(payload["indices"], dtype=np.int64)
    model = payload["model"]

    preds = np.empty((len(indices), len(y_test)), dtype=np.int16)
    scores = np.empty((len(indices), len(y_test)), dtype=np.float32)
    t0 = time.time()
    for j, i in enumerate(indices):
        pred_i, score_i = _eval_one_raw(model, X_train, y_train, X_test,
                                        subsets[int(i)], classes, pos_idx)
        preds[j] = pred_i
        scores[j] = score_i.astype(np.float32)
        if (j + 1) % 10 == 0 or j + 1 == len(indices):
            log.info("[rawpred] k=%d %s chunk %d/%d (%.1fs)",
                     k, model_name, j + 1, len(indices), time.time() - t0)

    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(
        path,
        indices=indices,
        y_true=np.searchsorted(classes, y_test).astype(np.int16),
        pred=preds,
        score=scores,
        classes=np.asarray(classes),
        model=np.asarray(model_name),
    )
    return path, "computed"


def _merge_model_chunks(final_path, chunk_paths, q, model_name):
    """Merge chunk files into one (q, n_test) rawpred npz."""
    preds = None
    scores = None
    y_true = None
    classes = None
    for cp in chunk_paths:
        z = np.load(cp, allow_pickle=False)
        idx = z["indices"]
        if preds is None:
            n_test = z["pred"].shape[1]
            preds = np.empty((q, n_test), dtype=np.int16)
            scores = np.empty((q, n_test), dtype=np.float32)
            y_true = z["y_true"]
            classes = z["classes"]
        preds[idx] = z["pred"]
        scores[idx] = z["score"]
    os.makedirs(os.path.dirname(final_path), exist_ok=True)
    np.savez_compressed(
        final_path,
        y_true=y_true,
        pred=preds,
        score=scores,
        classes=classes,
        model=np.asarray(model_name),
    )
    return final_path


def _classification_metrics(y_true_idx, pred, score, n_classes, pos_idx=None):
    """Vectorized OA/bACC/F1/macro-F1/AUROC.

    y_true_idx: (n,), pred: (q, n), score: (q, n) or None.
    Returns all (q,).

    - OA: exact-match accuracy.
    - bACC: macro recall over classes present in the test set (multiclass
      balanced accuracy; binary balanced accuracy when n_classes=2).
    - F1: positive-class F1 for binary, macro F1 for multiclass.
    - macro_f1: macro F1 consistently.
    - AUROC: only defined for binary with a finite scalar score; NaN otherwise.
    """
    q, n = pred.shape
    eps = 1e-12
    oa = np.mean(pred == y_true_idx[None, :], axis=1)

    tp = np.zeros((q, n_classes), dtype=float)
    fp = np.zeros((q, n_classes), dtype=float)
    fn = np.zeros((q, n_classes), dtype=float)
    support = np.zeros(n_classes, dtype=float)
    for c in range(n_classes):
        true_c = (y_true_idx == c)
        pred_c = (pred == c)
        support[c] = float(true_c.sum())
        tp[:, c] = np.sum(pred_c & true_c[None, :], axis=1)
        fp[:, c] = np.sum(pred_c & (~true_c)[None, :], axis=1)
        fn[:, c] = np.sum((~pred_c) & true_c[None, :], axis=1)

    recall = tp / (tp + fn + eps)
    f1_c = 2.0 * tp / (2.0 * tp + fp + fn + eps)
    present = support > 0
    bacc = recall[:, present].mean(axis=1) if present.any() else np.zeros(q)
    macro_f1 = f1_c[:, present].mean(axis=1) if present.any() else np.zeros(q)
    if n_classes == 2 and pos_idx is not None:
        f1 = f1_c[:, pos_idx]
    else:
        f1 = macro_f1

    if score is None or np.isnan(score).any() or n_classes != 2 or pos_idx is None:
        auroc = np.full(q, np.nan, dtype=float)
        if score is not None and n_classes == 2 and pos_idx is not None:
            pos = (y_true_idx == pos_idx)
            n_pos = int(pos.sum()); n_neg = int((~pos).sum())
            for i in range(q):
                if np.isnan(score[i]).any():
                    continue
                auroc[i] = roc_auc_score(pos.astype(int), score[i])
    else:
        pos = (y_true_idx == pos_idx)
        n_pos = int(pos.sum())
        n_neg = int((~pos).sum())
        ranks = rankdata(score, axis=1)
        auroc = (ranks[:, pos].sum(axis=1) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return {
        "oa": oa.astype(np.float64),
        "bacc": bacc.astype(np.float64),
        "f1": f1.astype(np.float64),
        "macro_f1": macro_f1.astype(np.float64),
        "auroc": auroc.astype(np.float64),
    }


def compute_metrics_for_k(exp, k, q, model_names, force=False):
    """Load rawpred files for one k, compute metrics, validate OA, save npz."""
    seed = int(exp.cfg.experiment["random"]["seed"])
    mh = exp._model_hash()
    classes = None
    y_true = None
    metric_cols = {key: [] for key in ("oa", "bacc", "f1", "macro_f1", "auroc")}

    for name in model_names:
        path = exp.cache.rawpred_path(exp.task, k, q, seed, mh, name)
        if not os.path.exists(path):
            raise RuntimeError("missing rawpred cache: %s" % path)
        z = np.load(path, allow_pickle=False)
        if classes is None:
            classes = z["classes"]
            y_true = z["y_true"]
        if not np.array_equal(y_true, z["y_true"]):
            raise RuntimeError("y_true mismatch across models at k=%d" % k)
        metrics = _classification_metrics(y_true, z["pred"], z["score"],
                                          n_classes=len(classes),
                                          pos_idx=1 if len(classes) == 2 else None)
        for key in metric_cols:
            metric_cols[key].append(metrics[key])

    arrays = {key: np.column_stack(cols) for key, cols in metric_cols.items()}
    old_baseline = exp.cache.load_npy(
        exp.cache.baseline_path(exp.task, k, q, seed, mh))
    if old_baseline is None:
        raise RuntimeError("old OA baseline missing at k=%d" % k)
    if not np.allclose(arrays["oa"], old_baseline, atol=1e-12, rtol=0):
        raise RuntimeError(
            "new OA does not match old baseline at k=%d; "
            "check split/model config before writing CAC tables" % k)
    log.info("[metrics] k=%d OA alignment OK (max abs diff %.2e)",
             k, float(np.max(np.abs(arrays["oa"] - old_baseline))))

    mver = METRIC_VERSION
    path = exp.cache.baseline_multi_path(exp.task, k, q, seed, mh, mver)
    np.savez_compressed(
        path,
        model_names=np.asarray(model_names),
        metric_version=np.asarray(mver),
        oa=arrays["oa"],
        bacc=arrays["bacc"],
        f1=arrays["f1"],
        macro_f1=arrays["macro_f1"],
        auroc=arrays["auroc"],
    )
    log.info("[metrics] saved %s", os.path.basename(path))
    return arrays


def _metric_matrix(exp, k, q):
    seed = int(exp.cfg.experiment["random"]["seed"])
    cols = []
    for mid in exp.fsf_order:
        mp = exp.cache.metric_path(mid, exp._param_hash_for(mid, "crit"),
                                   exp.task, k, q, seed)
        col = exp.cache.load_npy(mp)
        if col is None:
            raise RuntimeError("missing criterion cache: %s" % mp)
        cols.append(np.asarray(col, dtype=float).reshape(-1))
    return np.column_stack(cols)


def build_cac_tables(exp, k_levels, model_names):
    """Compute CAC under OA/bACC/F1/AUROC and write long/summary CSVs."""
    seed = int(exp.cfg.experiment["random"]["seed"])
    from .methods import build_selectors

    selectors = build_selectors(exp.cfg, exp.task, exp.fsf_order, exp.params_override)
    directions = [1 if s.descending else -1 for s in selectors]
    fsf_names = [exp.cfg.methods[mid]["display"] for mid in exp.fsf_order]
    mh = exp._model_hash()

    summary = {}
    long_rows = {label: [] for label, _ in TASK_METRICS}
    for k in k_levels:
        q = exp._q_eff(k)
        path = exp.cache.baseline_multi_path(exp.task, k, q, seed, mh, METRIC_VERSION)
        if not os.path.exists(path):
            raise RuntimeError("missing baseline_multi cache: %s" % path)
        z = np.load(path, allow_pickle=False)
        metric_mat = _metric_matrix(exp, k, q)
        for label, key in TASK_METRICS:
            sp, kd, spp, kdp = ev.compute_cac(z[key], metric_mat, directions)
            rows = ev.cac_long_rows(k, model_names, fsf_names, sp, kd, spp, kdp, directions)
            for row in rows:
                row["task_metric"] = label
                long_rows[label].append(row)
                sk = (k, row["metric"], row["model"])
                summary.setdefault(sk, {})["CAC_" + label] = row["cac_spearman"]
                summary[sk]["p_" + label] = row["spearman_p"]
        log.info("[cac] k=%d computed under %s", k, ",".join(l for l, _ in TASK_METRICS))

    out_dir = exp.result_dir
    cac_cols = ["k", "task_metric", "metric", "direction", "model",
                "cac_spearman", "cac_kendall", "spearman_p", "kendall_p"]
    for label, key in TASK_METRICS:
        p = os.path.join(out_dir, f"cac_{key}_classification.csv")
        pd.DataFrame(long_rows[label], columns=cac_cols).to_csv(p, index=False)
        log.info("[cac] wrote %s", p)

    rows = []
    disp2id = {exp.cfg.methods[m]["display"]: m for m in exp.fsf_order}
    for (k, method, model), vals in summary.items():
        row = {"k": k, "method_id": disp2id.get(method, ""), "method": method, "model": model}
        row.update(vals)
        rows.append(row)
    summary_df = pd.DataFrame(rows).sort_values(["k", "method_id", "model"])
    for label in SUMMARY_METRICS:
        summary_df[f"diff_{label}"] = summary_df[f"CAC_{label}"] - summary_df["CAC_OA"]
    p = os.path.join(out_dir, "metric_sensitivity_summary.csv")
    summary_df.to_csv(p, index=False)
    log.info("[cac] wrote %s", p)

    # Method-level average over models.
    method_df = (summary_df.groupby(["k", "method_id", "method"], as_index=False)
                 [["CAC_OA", "CAC_bACC", "CAC_F1", "CAC_AUROC"]].mean())
    p = os.path.join(out_dir, "metric_method_summary.csv")
    method_df.to_csv(p, index=False)
    log.info("[cac] wrote %s", p)

    # Rank agreement between OA and each alternative, cell level and method level.
    agree = []
    for k, g in summary_df.groupby("k"):
        for label in ("bACC", "F1", "AUROC"):
            x = g["CAC_OA"].to_numpy()
            y = g[f"CAC_{label}"].to_numpy()
            ok = np.isfinite(x) & np.isfinite(y)
            rho, pval = spearmanr(x[ok], y[ok]) if ok.sum() >= 3 else (np.nan, np.nan)
            agree.append({"k": k, "metric_a": "OA", "metric_b": label,
                          "level": "cell", "rho": rho, "p": pval, "n": int(ok.sum())})
        mg = method_df[method_df["k"] == k]
        for label in ("bACC", "F1", "AUROC"):
            x = mg["CAC_OA"].to_numpy()
            y = mg[f"CAC_{label}"].to_numpy()
            ok = np.isfinite(x) & np.isfinite(y)
            rho, pval = spearmanr(x[ok], y[ok]) if ok.sum() >= 3 else (np.nan, np.nan)
            agree.append({"k": k, "metric_a": "OA", "metric_b": label,
                          "level": "method_mean", "rho": rho, "p": pval, "n": int(ok.sum())})
    p = os.path.join(out_dir, "metric_rank_agreement.csv")
    pd.DataFrame(agree).to_csv(p, index=False)
    log.info("[cac] wrote %s", p)
    return summary_df, method_df


def run(exp, jobs=4, k_levels=None, force=False, skip_raw=False):
    """Run raw-output caching, metric derivation, and CAC tables."""
    exp.prepare()
    exp.build_models()
    seed = int(exp.cfg.experiment["random"]["seed"])
    mh = exp._model_hash()
    model_names = list(exp.models.keys())
    if k_levels is None:
        k_levels = [int(k) for k in exp._num_sets()]

    classes = np.unique(exp.ds.y_train)
    if len(classes) < 2:
        raise RuntimeError("classification requires at least two classes")
    pos_idx = 1 if len(classes) == 2 else None
    y_train, y_test = exp.ds.y_train, exp.ds.y_test
    X_train, X_test = exp.ds.X_train, exp.ds.X_test

    for k in k_levels:
        k = int(k)
        q = exp._q_eff(k)
        subsets = exp.cache.load_npy(exp.cache.subsets_path(exp.task, k, q, seed))
        if subsets is None:
            raise RuntimeError("missing subsets cache at k=%d" % k)
        n_chunks = max(1, min(32, q))
        tasks = []
        chunk_map = {}
        for name in model_names:
            final_path = exp.cache.rawpred_path(exp.task, k, q, seed, mh, name)
            if os.path.exists(final_path) and not force:
                log.info("[rawpred] cache hit k=%d %s", k, name)
                continue
            if skip_raw:
                continue
            chunk_paths = [_chunk_path(final_path, c, n_chunks) for c in range(n_chunks)]
            chunk_map[name] = (final_path, chunk_paths)
            for c, chunk_path in enumerate(chunk_paths):
                if os.path.exists(chunk_path) and not force:
                    continue
                idx = np.arange(c, q, n_chunks, dtype=np.int64)
                tasks.append({
                    "k": k, "model_name": name, "model": exp.models[name],
                    "chunk_path": chunk_path, "force": force,
                    "X_train": X_train, "X_test": X_test,
                    "y_train": y_train, "y_test": y_test, "classes": classes,
                    "pos_idx": pos_idx, "subsets": subsets, "indices": idx,
                })
        if tasks:
            backend = exp.cfg.experiment["parallel"].get("backend", "loky")
            joblib.Parallel(n_jobs=min(int(jobs), len(tasks)), backend=backend)(
                joblib.delayed(_run_model_chunk)(t) for t in tasks)
        for name, (final_path, chunk_paths) in chunk_map.items():
            if os.path.exists(final_path) and not force:
                continue
            if not all(os.path.exists(cp) for cp in chunk_paths):
                raise RuntimeError("missing rawpred chunks for k=%d %s" % (k, name))
            _merge_model_chunks(final_path, chunk_paths, q, name)
            log.info("[rawpred] merged k=%d %s", k, name)
        compute_metrics_for_k(exp, k, q, model_names, force=force)

    build_cac_tables(exp, k_levels, model_names)
    return exp
