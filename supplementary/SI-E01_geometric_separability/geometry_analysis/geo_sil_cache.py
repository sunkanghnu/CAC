"""Build the sil_rand_<ds>_k<k>.npy cache for a dataset and k (silhouette of 200 random k-subsets)."""
from __future__ import annotations

import os
import sys
import argparse

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fseval.config import Config
from geometry_analysis import geo_metrics as G
from geometry_analysis.geo_path_pk import sil_batch

CAP = 2500
OUT = os.path.join("results", "geometry_analysis")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--ks", type=int, nargs="+", required=True)
    a = ap.parse_args()
    cfg = Config()
    _, _, _, X_tr, y_tr, _, _ = G.load_dataset(cfg, a.dataset)
    print(f"{a.dataset}: X_tr {X_tr.shape}, classes {np.bincount(y_tr)}")
    for k in a.ks:
        dst = os.path.join(OUT, f"sil_rand_{a.dataset}_k{k}.npy")
        if os.path.exists(dst):
            v = np.load(dst)
            print(f"  k={k} cached: mean={v.mean():.4f} sd={v.std():.4f}")
            continue
        sp = os.path.join("cache", f"{a.dataset}__rawtrain-v1", "subsets",
                          f"classification_k{k}_q200_s42.npy")
        subsets = np.load(sp)
        v = sil_batch(X_tr, y_tr, subsets, CAP, 1000)
        np.save(dst, v)
        print(f"  k={k} computed: n={len(v)} mean={v.mean():.4f} sd={v.std():.4f} "
              f"range=[{v.min():.4f},{v.max():.4f}]")


if __name__ == "__main__":
    main()
