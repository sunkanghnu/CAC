"""CAC under ACC / bACC / ARI / NMI for the clustering task.

Adds a class-balanced accuracy target (bACC, macro recall after the same
Hungarian mapping) next to the published ACC target.  The ACC column is rebuilt
from the stored labels and must reproduce the stored acc exactly, so bACC/ARI/NMI
are only ever written next to a verified baseline.

Inputs / outputs mirror compute_cac.py; bACC lands in
    results/clustering_metrics/<dataset>/cac_bacc_clustering.csv
    results/clustering_metrics/_unit/<dataset>__unit_bacc.csv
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
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from fseval import evaluation as ev
from fseval.config import Config
from fseval.logging_utils import setup_logging, get_logger
from fseval.methods import build_selectors
from fseval.pipeline import DatasetExperiment

try:
    from clustering_metrics.dump_partitions import rawclust_path
    from clustering_metrics.compute_cac import metric_path, partitions
except ImportError:
    from dump_partitions import rawclust_path
    from compute_cac import metric_path, partitions

log = get_logger()

CLUSTERING = ["bankruptcy", "obesity", "parkinsons", "ionosphere", "coil20"]
TASK_METRICS = [("ACC", "acc"), ("bACC", "bacc"), ("ARI", "ari"), ("NMI", "nmi")]
OUT_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "results", "clustering_metrics")


def scored(lab, y, K):
    """overall hit accuracy and macro recall under one Hungarian mapping"""
    lab = np.asarray(lab, dtype=np.int64)
    lab = lab - lab.min()
    n = int(lab.max()) + 1
    cm = np.bincount(lab * K + y, minlength=n * K).reshape(n, K).astype(float)
    r, c = linear_sum_assignment(-cm)
    hit = cm[r, c].sum() / len(y)
    cnt = cm.sum(0)
    rec = np.zeros(K)
    rec[c] = cm[r, c] / np.maximum(cnt[c], 1)
    return hit, rec.mean()


def run_dataset(cfg, name, out_root, seed=42, ks=None):
    exp = DatasetExperiment(cfg, name, force=False)
    exp.prepare()
    exp.build_models()
    model_names = [n for n, _ in exp._model_items()]
    mhs = exp._model_hashes()
    ks = [int(k) for k in (ks or exp._num_sets())]
    y = np.asarray(exp.ds.y).astype(np.int64)
    K = int(y.max()) + 1

    selectors = build_selectors(cfg, exp.task, exp.fsf_order, exp.params_override)
    directions = [1 if s.descending else -1 for s in selectors]
    fsf_names = [cfg.methods[mid]["display"] for mid in exp.fsf_order]

    long_rows = {label: [] for label, _ in TASK_METRICS}
    unit_rows = []
    for k in ks:
        q = exp._q_eff(k)
        parts = partitions(exp, k, q, seed, model_names, mhs)
        metrics = []
        for mid in exp.fsf_order:
            col = exp.cache.load_npy(metric_path(exp, mid, k, q, seed))
            col = np.asarray(col, dtype=float).reshape(-1)
            if len(col) != q:
                raise RuntimeError("%s k=%d: criterion length %d != q %d" % (mid, k, len(col), q))
            metrics.append(col)
        metrics = np.column_stack(metrics)

        acc = np.column_stack([parts[m][1] for m in model_names])
        hit = np.empty_like(acc)
        bac = np.empty_like(acc)
        for j, m in enumerate(model_names):
            for i, lab in enumerate(parts[m][0]):
                h, b = scored(lab, y, K)
                hit[i, j] = h
                bac[i, j] = b
        err = np.abs(hit - acc).max()
        if err > 1e-12:
            raise RuntimeError("%s k=%d: rebuilt ACC differs from stored by %.2e" % (name, k, err))

        cols = {"acc": acc, "bacc": bac}
        cols["ari"] = np.column_stack(
            [np.array([adjusted_rand_score(y, lab) for lab in parts[m][0]]) for m in model_names])
        cols["nmi"] = np.column_stack(
            [np.array([normalized_mutual_info_score(y, lab, average_method="arithmetic")
                       for lab in parts[m][0]]) for m in model_names])

        for label, key in TASK_METRICS:
            sp, kd, spp, kdp = ev.compute_cac(cols[key], metrics, directions)
            for row in ev.cac_long_rows(k, model_names, fsf_names, sp, kd, spp, kdp, directions):
                row["task_metric"] = label
                long_rows[label].append(row)
                unit_rows.append({"dataset": name, "method": row["metric"], "k": k,
                                  "q": q, "model": row["model"], "metric": label,
                                  "cac": row["cac_spearman"], "p": row["spearman_p"]})
        log.info("[%s] k=%2d q=%d ok (ACC rebuilt, max err %.1e)", name, k, q, err)

    out_dir = os.path.join(out_root, name)
    os.makedirs(out_dir, exist_ok=True)
    cac_cols = ["k", "task_metric", "metric", "direction", "model",
                "cac_spearman", "cac_kendall", "spearman_p", "kendall_p"]
    for label, key in TASK_METRICS:
        pd.DataFrame(long_rows[label], columns=cac_cols).to_csv(
            os.path.join(out_dir, "cac4_%s_clustering.csv" % key), index=False)

    udir = os.path.join(out_root, "_unit")
    os.makedirs(udir, exist_ok=True)
    pd.DataFrame(unit_rows).to_csv(os.path.join(udir, name + "__unit4.csv"), index=False)
    return len(unit_rows)


def main(datasets=None, ks=None):
    setup_logging()
    cfg = Config()
    for name in (datasets or CLUSTERING):
        n = run_dataset(cfg, name, OUT_ROOT, ks=ks)
        print("[done] %-14s unit rows=%d" % (name, n), flush=True)
    return 0


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--ks", nargs="*", type=int, default=None)
    a = ap.parse_args()
    sys.exit(main(a.datasets, [int(x) for x in a.ks] if a.ks else None))
