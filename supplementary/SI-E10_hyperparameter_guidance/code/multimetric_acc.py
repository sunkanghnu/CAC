# -*- coding: utf-8 -*-
"""Alternative classification accuracy targets for the CAC/RBP framework.

Recomputes only the accuracy side. Criterion caches (metrics, ranking,
selection) are read as-is and never modified; no production cache is written.
One fit/predict per (subset, model) yields every metric at once.

Usage (from project root):
  python _scratch_20261111/nmi_review/multimetric_acc.py --probe
  python _scratch_20261111/nmi_review/multimetric_acc.py --datasets heart_disease --ks 10 --limit 20
  python _scratch_20261111/nmi_review/multimetric_acc.py --all
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "experiment"))

from fseval.config import Config                      # noqa: E402
from fseval.pipeline import DatasetExperiment        # noqa: E402
from sklearn.metrics import (accuracy_score, average_precision_score,  # noqa: E402
                             balanced_accuracy_score, cohen_kappa_score,
                             f1_score, jaccard_score, log_loss,
                             matthews_corrcoef, precision_score,
                             recall_score, roc_auc_score)
from sklearn.base import clone                                  # noqa: E402
from sklearn.multiclass import OneVsRestClassifier             # noqa: E402

METRICS = ["OA", "AA", "Kappa", "F1_macro", "F1_weighted", "F1_micro",
           "MCC", "Prec_macro", "Rec_macro", "Jaccard_macro",
           "AUROC", "AUPRC", "NegLogLoss"]

CLF = ["heart_disease", "sonar", "spambase", "student_success", "creditcard",
       "smk_can_187", "arcene", "gisette", "ovarian", "newsgroups20", "syn_cls"]


def eval_all(model, ds, selected) -> dict:
    """One fit/predict -> all metrics. All metrics are 'larger is better'."""
    Xtr = ds.X_train[:, selected]
    Xte = ds.X_test[:, selected]
    model.fit(Xtr, ds.y_train)
    yp = model.predict(Xte)
    y = np.asarray(ds.y_test)
    zd = dict(zero_division=0)
    out = {
        "OA": accuracy_score(y, yp),
        "AA": balanced_accuracy_score(y, yp),
        "Kappa": cohen_kappa_score(y, yp),
        "F1_macro": f1_score(y, yp, average="macro", **zd),
        "F1_weighted": f1_score(y, yp, average="weighted", **zd),
        "F1_micro": f1_score(y, yp, average="micro", **zd),
        "MCC": matthews_corrcoef(y, yp),
        "Prec_macro": precision_score(y, yp, average="macro", **zd),
        "Rec_macro": recall_score(y, yp, average="macro", **zd),
        "Jaccard_macro": jaccard_score(y, yp, average="macro", **zd),
    }
    for name in ("AUROC", "AUPRC", "NegLogLoss"):
        out[name] = np.nan
    proba = None
    if hasattr(model, "predict_proba"):
        try:
            proba = np.asarray(model.predict_proba(Xte), dtype=float)
        except Exception:
            proba = None
    if proba is not None and proba.ndim == 2:
        classes = np.asarray(model.classes_)
        try:
            if proba.shape[1] == 2:
                y_bin = (y == classes[1]).astype(int)
                out["AUROC"] = roc_auc_score(y_bin, proba[:, 1])
                out["AUPRC"] = average_precision_score(y_bin, proba[:, 1])
            else:
                out["AUROC"] = roc_auc_score(y, proba, multi_class="ovr",
                                             average="macro", labels=classes)
                out["AUPRC"] = _macro_ap(y, proba, classes)
            out["NegLogLoss"] = -float(log_loss(y, proba, labels=classes))
        except Exception:
            pass
    elif hasattr(model, "decision_function"):
        try:
            df = np.asarray(model.decision_function(Xte), dtype=float)
            if df.ndim == 1:                       # binary SVC
                classes = np.asarray(model.classes_)
                out["AUROC"] = roc_auc_score(y, df)
                out["AUPRC"] = average_precision_score((y == classes[1]).astype(int), df)
        except Exception:
            pass
    return out


def _macro_ap(y, proba, classes):
    """Macro one-vs-rest average precision."""
    vals = []
    for j, c in enumerate(classes):
        if np.sum(y == c) == 0:
            continue
        vals.append(average_precision_score((y == c).astype(int), proba[:, j]))
    return float(np.mean(vals)) if vals else np.nan


# Baseline caches of these datasets predate the OneVsRestClassifier wrapper in
# DatasetExperiment.build_models(): their LRC column was produced by the plain
# native-multiclass LogisticRegression. The wrapper is absent from _model_hash(),
# so those caches were never regenerated. Reproduce them exactly here.
_LEGACY_PLAIN_LRC = {"student_success"}


def make_exp(cfg, ds_name):
    exp = DatasetExperiment(cfg, ds_name)
    exp.prepare()
    exp.build_models()
    if ds_name in _LEGACY_PLAIN_LRC:
        m = exp.models.get("LRC")
        if isinstance(m, OneVsRestClassifier):
            exp.models["LRC"] = clone(m.estimator)
    return exp


def subsets_for(exp, k):
    seed = int(exp.cfg.experiment["random"]["seed"])
    q = exp._q_eff(k)
    return (exp.cache.load_npy(exp.cache.subsets_path(exp.task, k, q, seed)),
            exp.cache.load_npy(exp.cache.baseline_path(
                exp.task, k, q, seed, exp._model_hash())))


def probe(ds_name="heart_disease", k=10, limit=20):
    """Verify OA reproduces the production baseline, report metric coverage and timing."""
    cfg = Config()
    exp = make_exp(cfg, ds_name)
    subs, old = subsets_for(exp, k)
    model_items = list(exp.models.items())
    print("dataset=%s k=%d q=%d models=%s" %
          (ds_name, k, len(subs), list(exp.models)))
    print("y_test classes:", np.unique(np.asarray(exp.ds.y_test))[:12])
    diffs, samples = [], {}
    t0 = time.time()
    for i in range(min(limit, len(subs))):
        row = [eval_all(m, exp.ds, subs[i]) for _, m in model_items]
        oa = np.array([r["OA"] for r in row])
        diffs.append(np.abs(oa - old[i]))
        for name, m in zip(exp.models, row):
            cells = samples.setdefault(name, {})
            for key, val in m.items():
                cells.setdefault(key, []).append(val)
    dt = time.time() - t0
    D = np.array(diffs)
    print("OA reproduction: max abs diff=%.3g  mismatches(>1e-9)=%d/%d" %
          (D.max(), int((D > 1e-9).sum()), D.size))
    print("timing: %d subsets x %d models = %.2fs  -> est. %.1fs per (k, 200 subsets)" %
          (min(limit, len(subs)), len(model_items), dt,
           dt / min(limit, len(subs)) * 200))
    print("\nmetric availability (non-NaN count / %d):" % min(limit, len(subs)))
    for mname in model_items:
        name = mname[0]
        cells = samples[name]
        print("  %-4s " % name + "  ".join(
            "%s=%d" % (k2, int(np.sum(~np.isnan(v))))
            for k2, v in cells.items()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--datasets", nargs="+", default=None)
    ap.add_argument("--ks", nargs="+", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    if a.probe or a.limit:
        probe(a.datasets[0] if a.datasets else "heart_disease",
              a.ks[0] if a.ks else 10, a.limit or 20)
    elif a.all:
        print("full run not implemented yet; use --probe first")
    else:
        ap.print_help()
