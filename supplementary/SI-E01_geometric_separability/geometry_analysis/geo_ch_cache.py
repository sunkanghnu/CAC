"""Build caches of two additional geometric functionals (200 random same-size subsets).

Both functionals behave like silhouette: given labels and a subspace they yield a
scale-free scalar:
  ch : Calinski-Harabasz variance ratio = [tr(B)/(c-1)] / [tr(W)/(n-c)], higher is better
  db : Davies-Bouldin = mean maximum ratio of within-cluster scatter to between-cluster
       distance, lower is better (negated downstream)

The row-sampling protocol matches geo_path_pk.sil_of exactly (cap=2500, seed=seed0+i per
subset), so both functionals see the same rows and can be paired directly with
sil_rand_<ds>_k<k>.npy.
"""
from __future__ import annotations

import os
import sys
import argparse

import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fseval.config import Config
from geometry_analysis import geo_metrics as G

CAP = 2500
OUT = os.path.join("results", "geometry_analysis")


def scores_of(X, idx, y, cap=CAP, seed=0):
    sub = X[:, idx]
    if cap and sub.shape[0] > cap:
        rng = np.random.default_rng(seed)
        rows = rng.choice(sub.shape[0], cap, replace=False)
        sub, y = sub[rows], y[rows]
    return float(calinski_harabasz_score(sub, y)), float(davies_bouldin_score(sub, y))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--ks", type=int, nargs="+", required=True)
    ap.add_argument("--jobs", type=int, default=18)
    a = ap.parse_args()
    cfg = Config()
    _, _, _, X_tr, y_tr, _, _ = G.load_dataset(cfg, a.dataset)
    print(f"{a.dataset}: X_tr {X_tr.shape}, classes {np.bincount(y_tr)}")
    for k in a.ks:
        ch_p = os.path.join(OUT, f"ch_rand_{a.dataset}_k{k}.npy")
        db_p = os.path.join(OUT, f"db_rand_{a.dataset}_k{k}.npy")
        if os.path.exists(ch_p) and os.path.exists(db_p):
            ch, db = np.load(ch_p), np.load(db_p)
            print(f"  k={k} cached: ch mean={ch.mean():.4f} db mean={db.mean():.4f}")
            continue
        subsets = np.load(os.path.join("cache", f"{a.dataset}__rawtrain-v1", "subsets",
                                      f"classification_k{k}_q200_s42.npy"))
        out = Parallel(n_jobs=a.jobs)(
            delayed(scores_of)(X_tr, s, y_tr, CAP, 1000 + i) for i, s in enumerate(subsets))
        ch = np.array([o[0] for o in out])
        db = np.array([o[1] for o in out])
        np.save(ch_p, ch)
        np.save(db_p, db)
        print(f"  k={k} computed: n={len(ch)}  "
              f"ch mean={ch.mean():.3f} sd={ch.std():.3f} range=[{ch.min():.3f},{ch.max():.3f}]  "
              f"db mean={db.mean():.3f} sd={db.std():.3f}")


if __name__ == "__main__":
    main()
