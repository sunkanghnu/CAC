"""Rebuild CAC under OA / bACC / F1 / macro-F1 from the raw-prediction cache.

2026-12-06 run.  Nothing is refitted: every per-subset prediction comes from
cache/<dataset>/rawpred/*.npz, and the derived OA is checked against the
per-model baseline npy before any table is written.

Macro-F1 follows the standard definition: unweighted mean of the per-class F1
over classes present in the test set (binary included).  For binary data this
differs from the positive-class F1 that the paper's earlier 'F1' column used.

Outputs (per dataset):
    results/metric_cac/<dataset>/cac_{oa,bacc,f1,macrof1,auroc}_classification.csv
    results/metric_cac/<dataset>/metric_sensitivity_summary.csv
    results/metric_cac/<dataset>/metric_method_summary.csv
    results/metric_cac/<dataset>/metric_rank_agreement.csv
    results/metric_cac/_unit/<dataset>__unit.csv
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# Locate experiment/ after moving this package to experiment/supplementary/.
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
EXP_DIR = PROJECT_ROOT
if EXP_DIR not in sys.path:
    sys.path.insert(0, EXP_DIR)

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from fseval import evaluation as ev
from fseval import metric_sensitivity as ms
from fseval.config import Config
from fseval.logging_utils import setup_logging
from fseval.methods import build_selectors
from fseval.pipeline import DatasetExperiment

CLASSIFICATION = [
    "creditcard", "gisette", "heart_disease", "newsgroups20_tfidf", "ovarian",
    "prostate", "sonar", "spambase", "student_success", "syn_cls", "tox_171",
]
TASK_METRICS = [("OA", "oa"), ("bACC", "bacc"), ("F1", "f1"),
                ("macroF1", "macro_f1"), ("AUROC", "auroc")]
OUT_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "results", "metric_cac")


def derive(exp, k, q, model_names, mhs, seed):
    """Per-model metric columns at one k, validated against the OA baseline."""
    y_true = classes = None
    cols = {key: [] for _, key in TASK_METRICS}
    for name in model_names:
        path = exp.cache.rawpred_path(exp.task, k, q, seed, mhs[name], name)
        if not os.path.exists(path):
            raise RuntimeError("missing rawpred: %s" % path)
        z = np.load(path, allow_pickle=False)
        if y_true is None:
            y_true, classes = z["y_true"], z["classes"]
        if not np.array_equal(y_true, z["y_true"]):
            raise RuntimeError("y_true mismatch across models at k=%d" % k)
        m = ms._classification_metrics(y_true, z["pred"], z["score"],
                                       n_classes=len(classes),
                                       pos_idx=1 if len(classes) == 2 else None)
        base = exp.cache.load_npy(
            exp.cache.baseline_model_path(exp.task, k, q, seed, mhs[name], name))
        if base is None:
            raise RuntimeError("missing baseline npy for %s k=%d" % (name, k))
        diff = float(np.max(np.abs(m["oa"] - np.asarray(base, dtype=float).reshape(-1))))
        if diff > 1e-12:
            raise RuntimeError("OA mismatch %s k=%d: max abs diff %.2e" % (name, k, diff))
        for _, key in TASK_METRICS:
            cols[key].append(m[key])
    return {key: np.column_stack(v) for key, v in cols.items()}


def metric_path(exp, mid, k, q, seed):
    """Resolve the criterion column actually on disk.

    The parameter hash in the file name is the one in force when the column was
    written; a later config change would give a different hash even though the
    cached values are the ones behind the current results.  Each (method, k)
    has exactly one file, so a glob is unambiguous.
    """
    import glob
    d = os.path.join(exp.cache.root, "metrics")
    pat = os.path.join(d, "metric_%s_*_%s_k%d_q%d_s%d.npy" % (mid, exp.task, k, q, seed))
    hits = sorted(glob.glob(pat))
    if len(hits) != 1:
        raise RuntimeError("%s k=%d: %d criterion files match %s" % (mid, k, len(hits), pat))
    return hits[0]


def run_dataset(cfg, name, out_root, seed=42):
    exp = DatasetExperiment(cfg, name, force=False)
    exp.prepare()
    exp.build_models()
    model_names = list(exp.models.keys())
    mhs = exp._model_hashes()
    ks = [int(k) for k in exp._num_sets()]

    selectors = build_selectors(cfg, exp.task, exp.fsf_order, exp.params_override)
    directions = [1 if s.descending else -1 for s in selectors]
    fsf_names = [cfg.methods[mid]["display"] for mid in exp.fsf_order]

    long_rows = {label: [] for label, _ in TASK_METRICS}
    unit_rows = []
    for k in ks:
        q = exp._q_eff(k)
        cols = derive(exp, k, q, model_names, mhs, seed)
        metrics = []
        for mid in exp.fsf_order:
            p = metric_path(exp, mid, k, q, seed)
            col = exp.cache.load_npy(p)
            if col is None:
                raise RuntimeError("missing criterion cache: %s" % p)
            metrics.append(np.asarray(col, dtype=float).reshape(-1))
        metric_mat = np.column_stack(metrics)
        for label, key in TASK_METRICS:
            sp, kd, spp, kdp = ev.compute_cac(cols[key], metric_mat, directions)
            for row in ev.cac_long_rows(k, model_names, fsf_names, sp, kd, spp, kdp, directions):
                row["task_metric"] = label
                long_rows[label].append(row)
                unit_rows.append({"dataset": name, "method": row["metric"], "k": k,
                                  "q": q, "model": row["model"], "metric": label,
                                  "cac": row["cac_spearman"], "p": row["spearman_p"]})
        print("  [%s] k=%2d q=%d ok" % (name, k, q), flush=True)

    out_dir = os.path.join(out_root, name)
    os.makedirs(out_dir, exist_ok=True)
    cac_cols = ["k", "task_metric", "metric", "direction", "model",
                "cac_spearman", "cac_kendall", "spearman_p", "kendall_p"]
    for label, key in TASK_METRICS:
        fname = "cac_%s_classification.csv" % ("macrof1" if key == "macro_f1" else key)
        pd.DataFrame(long_rows[label], columns=cac_cols).to_csv(
            os.path.join(out_dir, fname), index=False)

    # cell-level summary: one row per (k, method, model)
    summary = {}
    disp2id = {cfg.methods[m]["display"]: m for m in exp.fsf_order}
    for label, _ in TASK_METRICS:
        for r in long_rows[label]:
            sk = (r["k"], r["metric"], r["model"])
            summary.setdefault(sk, {})["CAC_" + label] = r["cac_spearman"]
            summary[sk]["p_" + label] = r["spearman_p"]
    rows = []
    for (k, method, model), vals in summary.items():
        row = {"k": k, "method_id": disp2id.get(method, ""), "method": method, "model": model}
        row.update(vals)
        rows.append(row)
    sdf = pd.DataFrame(rows).sort_values(["k", "method_id", "model"])
    for label, _ in TASK_METRICS:
        sdf["diff_" + label] = sdf["CAC_" + label] - sdf["CAC_OA"]
    sdf.to_csv(os.path.join(out_dir, "metric_sensitivity_summary.csv"), index=False)

    cols4 = ["CAC_" + label for label, _ in TASK_METRICS]
    mdf = sdf.groupby(["k", "method_id", "method"], as_index=False)[cols4].mean()
    mdf.to_csv(os.path.join(out_dir, "metric_method_summary.csv"), index=False)

    agree = []
    for k, g in sdf.groupby("k"):
        for label, _ in TASK_METRICS[1:]:
            for level, frame, col in (("cell", g, "CAC_"),
                                      ("method_mean", mdf[mdf.k == k], "CAC_")):
                x, y = frame["CAC_OA"].to_numpy(float), frame[col + label].to_numpy(float)
                ok = np.isfinite(x) & np.isfinite(y)
                rho, pval = spearmanr(x[ok], y[ok]) if ok.sum() >= 3 else (np.nan, np.nan)
                agree.append({"k": k, "metric_a": "OA", "metric_b": label,
                              "level": level, "rho": rho, "p": pval, "n": int(ok.sum())})
    pd.DataFrame(agree).to_csv(os.path.join(out_dir, "metric_rank_agreement.csv"), index=False)

    udir = os.path.join(out_root, "_unit")
    os.makedirs(udir, exist_ok=True)
    pd.DataFrame(unit_rows).to_csv(os.path.join(udir, name + "__unit.csv"), index=False)
    return len(unit_rows)


def main(argv):
    names = argv or CLASSIFICATION
    cfg = Config()
    for name in names:
        n = run_dataset(cfg, name, OUT_ROOT)
        print("[done] %-22s unit rows=%d" % (name, n), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
