"""Preflight for the 2026-12-06 macro-F1 CAC rebuild.

Read-only.  For every classification dataset it checks that the raw-prediction
cache on disk matches the *current* configuration (model hash, k grid, q), so
that a rebuild never silently refits 200 subsets of classifiers.

Usage:  python preflight.py [dataset ...]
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

from fseval.config import Config
from fseval.pipeline import DatasetExperiment

CLASSIFICATION = [
    "creditcard", "gisette", "heart_disease", "newsgroups20_tfidf", "ovarian",
    "prostate", "sonar", "spambase", "student_success", "syn_cls", "tox_171",
]


def main(argv):
    names = argv or CLASSIFICATION
    cfg = Config()
    seed = int(cfg.experiment["random"]["seed"])
    print("%-22s %-8s %-5s %-7s %-9s %s" % ("dataset", "mh", "k", "rawpred", "baseline", "missing"))
    bad = []
    for name in names:
        exp = DatasetExperiment(cfg, name, force=False)
        exp.prepare()
        exp.build_models()
        mh = exp._model_hash()
        ks = [int(k) for k in exp._num_sets()]
        models = list(exp.models.keys())
        miss_raw, miss_base, miss_sub = [], [], []
        for k in ks:
            q = exp._q_eff(k)
            if exp.cache.load_npy(exp.cache.subsets_path(exp.task, k, q, seed)) is None:
                miss_sub.append(k)
            for m in models:
                if not os.path.exists(exp.cache.rawpred_path(exp.task, k, q, seed, mh, m)):
                    miss_raw.append("k%d/%s" % (k, m))
                if exp.cache.load_npy(exp.cache.baseline_model_path(exp.task, k, q, seed, mh, m)) is None:
                    miss_base.append("k%d/%s" % (k, m))
        n_raw = len(ks) * len(models)
        print("%-22s %-8s %-5d %-7s %-9s %s" % (
            name, mh, len(ks),
            "%d/%d" % (n_raw - len(miss_raw), n_raw),
            "%d/%d" % (n_raw - len(miss_base), n_raw),
            (miss_raw[:4] + miss_base[:4] + ["subsets k=%s" % miss_sub[:4]]) or "-"))
        if miss_raw or miss_base or miss_sub:
            bad.append(name)
    print("\nOK" if not bad else "\nBLOCKED: " + ", ".join(bad))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
