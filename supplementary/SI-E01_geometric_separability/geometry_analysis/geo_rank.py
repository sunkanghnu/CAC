"""Criterion value versus geometric separability: rank-alignment test on the same random subsets.

For each (dataset, k):
  1. Load the 200 cached random k-subsets (subsets/) and the 30 criterion scores on them (metrics/);
  2. Compute silhouette for each of the 200 subsets using true labels;
  3. Compute Spearman correlation between each criterion score and silhouette (n=200), i.e.
     the criterion's geometric proxy ability at a fixed size.

Output: results/geometry_analysis/rank_align_<ds>_k<k>.csv
Usage: .venv\\Scripts\\python.exe -X utf8 geometry_analysis\\geo_rank.py spambase 6 [--max-n 2500] [--jobs 18]
"""
from __future__ import annotations

import os
import sys
import glob
import pickle
import argparse

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import silhouette_score, silhouette_samples
from joblib import Parallel, delayed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fseval.config import Config


def load_split(cfg, name):
    from geometry_analysis import geo_metrics as G
    ds, X_all, y_all, X_tr, y_tr, X_org_tr, splits = G.load_dataset(cfg, name)
    return np.asarray(X_tr, dtype=float), np.asarray(y_tr)


def load_subsets(name, k):
    p = os.path.join("cache", f"{name}__rawtrain-v1", "subsets",
                     f"classification_k{k}_q200_s42.npy")
    return np.load(p)


def load_metrics(name, k):
    pat = os.path.join("cache", f"{name}__rawtrain-v1", "metrics",
                       f"metric_*_classification_k{k}_q200_s42.npy")
    out = {}
    for f in sorted(glob.glob(pat)):
        core = os.path.basename(f)[len("metric_"):-len(f"_classification_k{k}_q200_s42.npy")]
        mid = core.rsplit("_", 1)[0]
        v = np.load(f)
        if v.ndim == 1 and v.shape[0] == 200:
            out[mid] = v
    return out


def sil_one(X, y, idx, cap, seed):
    sub = X[:, idx]
    n = sub.shape[0]
    if cap and n > cap:
        rng = np.random.default_rng(seed)
        rows = rng.choice(n, cap, replace=False)
        sub, yy = sub[rows], y[rows]
    else:
        yy = y
    if len(np.unique(yy)) < 2:
        return np.nan
    try:
        return float(silhouette_score(sub, yy))
    except Exception:
        return np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("k", type=int)
    ap.add_argument("--max-n", type=int, default=2500)
    ap.add_argument("--jobs", type=int, default=18)
    ap.add_argument("--out", default="results/geometry_analysis")
    a = ap.parse_args()

    cfg = Config()
    X, y = load_split(cfg, a.dataset)
    subsets = load_subsets(a.dataset, a.k)
    metrics = load_metrics(a.dataset, a.k)
    print(f"[{a.dataset}] k={a.k} q={len(subsets)} metrics={len(metrics)} p={X.shape[1]} n={X.shape[0]}")

    sil = np.array(Parallel(n_jobs=a.jobs)(
        delayed(sil_one)(X, y, s, a.max_n, 1000 + i) for i, s in enumerate(subsets)))
    print(f"silhouette: mean={np.nanmean(sil):.4f} sd={np.nanstd(sil):.4f} "
          f"min={np.nanmin(sil):.4f} max={np.nanmax(sil):.4f}")

    rows = []
    for mid, v in metrics.items():
        r, p = spearmanr(v, sil, nan_policy="omit")
        rows.append({"dataset": a.dataset, "k": a.k, "method": mid,
                     "rho_sil": round(float(r), 4), "p": round(float(p), 5),
                     "metric_min": round(float(np.nanmin(v)), 4),
                     "metric_max": round(float(np.nanmax(v)), 4)})
    # Silhouette percentile of the selected top-k subset among the 200 random subsets
    df = pd.DataFrame(rows).sort_values("rho_sil", ascending=False)
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"rank_align_{a.dataset}_k{a.k}.csv")
    df.to_csv(path, index=False, encoding="utf-8-sig")
    np.save(os.path.join(a.out, f"sil_rand_{a.dataset}_k{a.k}.npy"), sil)
    print(df.to_string(index=False))
    print("saved", path)


if __name__ == "__main__":
    main()

