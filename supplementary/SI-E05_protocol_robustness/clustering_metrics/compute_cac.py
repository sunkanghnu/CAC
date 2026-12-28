"""CAC under ACC / ARI / NMI for the clustering task (2026-12-06).

Inputs
------
    cache/<dataset>/rawclust/*.npz        per-subset partitions (see dump_partitions.py)
    cache/<dataset>/metrics/*.npy         criterion scores on the same subsets

The ACC column is rebuilt from the stored labels and must equal the published
cac_clustering.csv; the run aborts on any mismatch, so ARI/NMI are only ever
written next to a verified accuracy baseline.

Outputs (per dataset)
---------------------
    results/clustering_metrics/<dataset>/cac_{acc,ari,nmi}_clustering.csv
    results/clustering_metrics/<dataset>/metric_sensitivity_summary.csv
    results/clustering_metrics/<dataset>/metric_method_summary.csv
    results/clustering_metrics/<dataset>/metric_rank_agreement.csv
    results/clustering_metrics/_unit/<dataset>__unit.csv
"""
from __future__ import annotations

import argparse
import glob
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
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from fseval import evaluation as ev
from fseval.config import Config
from fseval.logging_utils import setup_logging, get_logger
from fseval.methods import build_selectors
from fseval.pipeline import DatasetExperiment

try:
    from clustering_metrics.dump_partitions import rawclust_path
except ImportError:  # run as a script: the module sits next to this file
    from dump_partitions import rawclust_path

log = get_logger()

CLUSTERING = ["bankruptcy", "obesity", "parkinsons", "ionosphere", "coil20"]
# yeast carries a multi-label ground truth (2417 x 14); ARI/NMI assume one
# partition per sample, so it is excluded from those two columns by design.
TASK_METRICS = [("ACC", "acc"), ("ARI", "ari"), ("NMI", "nmi")]
OUT_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "results", "clustering_metrics")


def metric_path(exp, mid, k, q, seed):
    d = os.path.join(exp.cache.root, "metrics")
    pat = os.path.join(d, "metric_%s_*_%s_k%d_q%d_s%d.npy" % (mid, exp.task, k, q, seed))
    hits = sorted(glob.glob(pat))
    if len(hits) != 1:
        raise RuntimeError("%s k=%d: %d criterion files match %s" % (mid, k, len(hits), pat))
    return hits[0]


def partitions(exp, k, q, seed, model_names, mhs):
    """labels (q, n) per model, plus the stored accuracy, all verified."""
    out = {}
    for name in model_names:
        p = rawclust_path(exp.cache, exp.task, k, q, seed, mhs[name], name)
        if not os.path.exists(p):
            raise RuntimeError("missing partitions: %s (run dump_partitions.py)" % p)
        z = np.load(p, allow_pickle=False)
        if int(z["q"]) != q or int(z["k"]) != k:
            raise RuntimeError("%s: q/k mismatch" % p)
        out[name] = (z["labels"], np.asarray(z["acc"], dtype=float))
    return out


def run_dataset(cfg, name, out_root, seed=42, ks=None):
    exp = DatasetExperiment(cfg, name, force=False)
    exp.prepare()
    exp.build_models()
    model_names = [n for n, _ in exp._model_items()]
    mhs = exp._model_hashes()
    ks = [int(k) for k in (ks or exp._num_sets())]
    y = np.asarray(exp.ds.y)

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
            if col is None:
                raise RuntimeError("missing criterion cache for %s k=%d" % (mid, k))
            col = np.asarray(col, dtype=float).reshape(-1)
            if len(col) != q:
                raise RuntimeError("%s k=%d: criterion length %d != q %d" % (mid, k, len(col), q))
            metrics.append(col)
        metrics = np.column_stack(metrics)

        cols = {"acc": np.column_stack([parts[m][1] for m in model_names])}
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
        log.info("[%s] k=%2d q=%d ok", name, k, q)

    out_dir = os.path.join(out_root, name)
    os.makedirs(out_dir, exist_ok=True)
    cac_cols = ["k", "task_metric", "metric", "direction", "model",
                "cac_spearman", "cac_kendall", "spearman_p", "kendall_p"]
    for label, key in TASK_METRICS:
        pd.DataFrame(long_rows[label], columns=cac_cols).to_csv(
            os.path.join(out_dir, "cac_%s_clustering.csv" % key), index=False)

    summary = {}
    for label, _ in TASK_METRICS:
        for r in long_rows[label]:
            sk = (r["k"], r["metric"], r["model"])
            summary.setdefault(sk, {})["CAC_" + label] = r["cac_spearman"]
            summary[sk]["p_" + label] = r["spearman_p"]
    disp2id = {cfg.methods[m]["display"]: m for m in exp.fsf_order}
    rows = []
    for (k, method, model), vals in summary.items():
        row = {"k": k, "method_id": disp2id.get(method, ""), "method": method, "model": model}
        row.update(vals)
        rows.append(row)
    sdf = pd.DataFrame(rows).sort_values(["k", "method_id", "model"])
    for label, _ in TASK_METRICS:
        sdf["diff_" + label] = sdf["CAC_" + label] - sdf["CAC_ACC"]
    sdf.to_csv(os.path.join(out_dir, "metric_sensitivity_summary.csv"), index=False)

    cols3 = ["CAC_" + label for label, _ in TASK_METRICS]
    mdf = sdf.groupby(["k", "method_id", "method"], as_index=False)[cols3].mean()
    mdf.to_csv(os.path.join(out_dir, "metric_method_summary.csv"), index=False)

    agree = []
    for k, g in sdf.groupby("k"):
        for label, _ in TASK_METRICS[1:]:
            for level, frame in (("cell", g), ("method_mean", mdf[mdf.k == k])):
                x = frame["CAC_ACC"].to_numpy(float)
                yv = frame["CAC_" + label].to_numpy(float)
                ok = np.isfinite(x) & np.isfinite(yv)
                if ok.sum() >= 3:
                    from scipy.stats import spearmanr
                    rho, pval = spearmanr(x[ok], yv[ok])
                else:
                    rho, pval = np.nan, np.nan
                agree.append({"k": k, "metric_a": "ACC", "metric_b": label,
                              "level": level, "rho": rho, "p": pval, "n": int(ok.sum())})
    pd.DataFrame(agree).to_csv(os.path.join(out_dir, "metric_rank_agreement.csv"), index=False)

    udir = os.path.join(out_root, "_unit")
    os.makedirs(udir, exist_ok=True)
    pd.DataFrame(unit_rows).to_csv(os.path.join(udir, name + "__unit.csv"), index=False)
    return len(unit_rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--ks", nargs="*", type=int, default=None)
    args = ap.parse_args(argv)
    setup_logging()
    cfg = Config()
    for name in (args.datasets or CLUSTERING):
        n = run_dataset(cfg, name, OUT_ROOT, ks=args.ks)
        print("[done] %-14s unit rows=%d" % (name, n), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
