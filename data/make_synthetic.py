# -*- coding: utf-8 -*-
"""
make_synthetic.py - synthetic data generator (realistic distribution model).

Feature composition (p dims):
  1) Info clusters (info, ~75%)   : 5-7 clusters of unequal size, each with 1 core feature (strongly label-correlated,
                                weight w_k varies); satellite features correlate with the core, correlation a_j varies
                                per feature (x_j = a_j*core + sqrt(1-a_j^2)*z_j). All r=1.
  2) Weak features (weak, ~9%)    : weakly correlated with an info-cluster core (small a_j),
                                indirectly weakly label-correlated via shared structure. r=0, small w.
  3) Anomaly features (anomaly, ~7%) : label-independent noise: large-variance / small-variance / spike, ~1/3 each.
  4) Pure noise (noise, ~9%)      : standard normal, independent of label and everything else.
  (weak/anomaly/noise share the remaining 25% in a 25:20:25 ratio)

Label: y_score = sum_k w_k*core_k + noise; classification binarized at median, regression standardized.
Output data.npz keys: X, y, r (0/1 high-correlation mask), w (continuous relevance weight), meta (full generation params).

Usage (from the repository root):
  python data/make_synthetic.py --task classification --p 100 --n 500 --seed 43
                                --out data/syn_cls/data.npz --overwrite
  python data/make_synthetic.py --task regression --p 100 --n 500 --seed 43
                                --out data/syn_reg/data.npz --overwrite
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

P0 = 1000  # base dimensionality (ratio spec is based on this)

# ---- Composition ratios ----
RATIO_INFO = 0.75   # info clusters (high correlation)
# Remaining 25% scaled by the original 25:20:25 ratio (weak / anomaly / noise)
RATIO_WEAK = 0.25 * 25 / 70   # ≈ 0.0893
RATIO_ANOM = 0.25 * 20 / 70   # ≈ 0.0714
# noise = remainder (~0.0893)

# Info-cluster core weights (5-7 clusters; weights reflect core strength differences)
INFO_W_CORES = [1.5, 0.8, 0.8, 0.3, 0.3, 0.3]
S_RANGE = [0.7, 1.6]     # core feature strength
A_SAT = [0.30, 0.95]     # satellite-core correlation (varies per feature)
A_WEAK = [0.05, 0.25]    # weak-feature to core correlation
ANOM_SCALE_HI = [2.0, 6.0]      # std of large-variance features
ANOM_SCALE_LO = [0.05, 0.20]    # std of small-variance features
ANOM_SPIKE = [5.0, 10.0]        # spike magnitude
ANOM_SPIKE_FRAC = 0.05          # fraction of samples with spikes


def _assign_cluster_sizes(rng: np.random.Generator, n_info: int, n_clusters: int) -> list:
    """Assign n_info features to n_clusters clusters (unequal sizes, min 3)."""
    if n_info < n_clusters * 3:
        n_clusters = max(1, n_info // 3)
    w_dir = rng.dirichlet(np.ones(n_clusters) * 2.0)
    sizes = [max(3, int(round(n_info * w))) for w in w_dir]
    diff = n_info - sum(sizes)
    i = 0
    while diff != 0:
        if diff > 0:
            sizes[i % n_clusters] += 1
        else:
            if sizes[i % n_clusters] > 3:
                sizes[i % n_clusters] -= 1
        diff = n_info - sum(sizes)
        i += 1
    return sizes


def gen_synthetic(task: str, p: int, n: int, seed: int, n_outlier: int | None = None,
                  noise_ratio: float = 0.05, flip_ratio: float = 0.05) -> dict:
    """Generate one synthetic dataset; returns dict(X, y, r, w, meta).

    y-side noise:
    - regression: relative noise sigma_noise = noise_ratio * std(y_score) (default 5%).
    - classification: binarize cleanly, then flip flip_ratio fraction of labels (default 5%).
    X construction is task-independent: classification/regression share the same X for a given seed.
    """
    rng = np.random.default_rng(seed)

    n_info = max(1, int(round(p * RATIO_INFO)))
    n_weak = max(0, int(round(p * RATIO_WEAK)))
    n_anom = max(0, int(round(p * RATIO_ANOM)))
    n_noise = max(0, p - n_info - n_weak - n_anom)

    # ---- 1) Info clusters: 5-7 clusters, each 1 core + satellites ----
    n_clusters = int(rng.integers(5, 8))
    core_w = (INFO_W_CORES * ((n_clusters // len(INFO_W_CORES)) + 1))[:n_clusters]
    rng.shuffle(core_w)
    sizes = _assign_cluster_sizes(rng, n_info, n_clusters)

    cols, r_parts, w_parts = [], [], []
    core_signals = []  # per-cluster core sample signals (for label construction)
    core_weights = []  # per-cluster core weights

    for c in range(n_clusters):
        size = sizes[c]
        s = float(rng.uniform(*S_RANGE))
        core = s * rng.normal(size=n)          # core feature signal (standard normal magnitude)
        block = np.empty((n, size))
        for j in range(size):
            if j == 0:
                block[:, j] = core
            else:
                a = float(rng.uniform(*A_SAT))
                block[:, j] = a * core + np.sqrt(1.0 - a ** 2) * rng.normal(size=n)
        cols.append(block)
        r_parts.append(np.ones(size, dtype=int))
        w_j = core_w[c] * np.ones(size)
        for j in range(1, size):
            a = np.corrcoef(block[:, 0], block[:, j])[0, 1]
            w_j[j] = core_w[c] * max(abs(a), 0.05)
        w_parts.append(w_j)
        core_signals.append(core)
        core_weights.append(core_w[c])

    # ---- 2) Weak features: weakly correlated with a random info-cluster core ----
    if n_weak > 0:
        weak_cols = []
        weak_w = []
        for _ in range(n_weak):
            k = int(rng.integers(0, n_clusters))
            a = float(rng.uniform(*A_WEAK))
            x = a * core_signals[k] + np.sqrt(1.0 - a ** 2) * rng.normal(size=n)
            weak_cols.append(x)
            weak_w.append(core_w[k] * a)
        cols.append(np.column_stack(weak_cols))
        r_parts.append(np.zeros(n_weak, dtype=int))
        w_parts.append(np.array(weak_w))

    # ---- 3) Anomaly features: large variance / small variance / spikes ----
    n_anom_hi = n_anom // 3
    n_anom_lo = n_anom // 3
    n_anom_sp = n_anom - n_anom_hi - n_anom_lo
    anom_cols = []
    if n_anom_hi > 0:
        anom_cols.append(rng.normal(size=(n, n_anom_hi)) *
                         rng.uniform(*ANOM_SCALE_HI, size=n_anom_hi))
    if n_anom_lo > 0:
        anom_cols.append(rng.normal(size=(n, n_anom_lo)) *
                         rng.uniform(*ANOM_SCALE_LO, size=n_anom_lo))
    if n_anom_sp > 0:
        x = rng.normal(size=(n, n_anom_sp))
        n_sp = max(1, int(n * ANOM_SPIKE_FRAC))
        for j in range(n_anom_sp):
            idx = rng.choice(n, size=n_sp, replace=False)
            x[idx, j] += rng.choice([-1, 1], size=n_sp) * rng.uniform(*ANOM_SPIKE)
        anom_cols.append(x)
    cols.append(np.hstack(anom_cols))
    r_parts.append(np.zeros(n_anom, dtype=int))
    w_parts.append(np.zeros(n_anom))

    # ---- 4) Pure noise ----
    cols.append(rng.normal(size=(n, n_noise)))
    r_parts.append(np.zeros(n_noise, dtype=int))
    w_parts.append(np.zeros(n_noise))

    X = np.hstack(cols)
    r = np.concatenate(r_parts)
    w = np.concatenate(w_parts)

    # ---- Label: weighted sum of core features + noise ----
    y_score = np.zeros(n)
    for w_k, s_k in zip(core_weights, core_signals):
        y_score = y_score + w_k * s_k

    if task == "classification":
        y = (y_score > np.median(y_score)).astype(int)
        if flip_ratio > 0:
            n_flip = max(1, int(round(n * flip_ratio)))
            flip_idx = rng.choice(n, size=n_flip, replace=False)
            y[flip_idx] = 1 - y[flip_idx]
    elif task == "regression":
        y = y_score + rng.normal(scale=noise_ratio * (y_score.std() + 1e-12), size=n)
        y = (y - y.mean()) / (y.std() + 1e-12)
    else:
        raise ValueError(f"unknown task: {task}")

    # ---- Outlier samples (none by default; anomaly features already include spikes) ----
    if n_outlier is None:
        n_outlier = 0
    n_outlier = max(0, min(int(n_outlier), n))
    if n_outlier > 0:
        outlier_idx = sorted(rng.choice(n, size=n_outlier, replace=False).tolist())
        X = X.copy()
        X[outlier_idx, :] += rng.normal(scale=3.0, size=(len(outlier_idx), X.shape[1]))
    else:
        outlier_idx = []

    meta = {
        "generator": f"realistic_{task}",
        "p": int(p),
        "n": int(n),
        "seed": int(seed),
        "ratios": {"info": RATIO_INFO, "weak": RATIO_WEAK, "anomaly": RATIO_ANOM,
                   "noise": round(n_noise / p, 4)},
        "n_info": int(n_info),
        "n_weak": int(n_weak),
        "n_anom": int(n_anom),
        "n_noise": int(n_noise),
        "n_clusters": int(n_clusters),
        "core_weights": core_w,
        "cluster_sizes": sizes,
        "outlier_idx": outlier_idx,
        "noise_ratio": float(noise_ratio),
        "flip_ratio": float(flip_ratio),
    }
    return {"X": X, "y": y, "r": r, "w": w, "meta": meta}


def main():
    parser = argparse.ArgumentParser(description="Synthetic data generator (realistic distribution: info clusters + weak + anomaly + noise)")
    parser.add_argument("--task", choices=["classification", "regression"], default="classification")
    parser.add_argument("--p", type=int, default=P0, help="feature dimensionality")
    parser.add_argument("--n", type=int, default=500, help="number of samples")
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--n-outlier", type=int, default=0, help="number of outlier samples (default 0)")
    parser.add_argument("--noise-ratio", type=float, default=0.05,
                        help="regression y-noise relative strength: σ = noise_ratio × std(y_score) (default 0.05)")
    parser.add_argument("--flip-ratio", type=float, default=0.05,
                        help="classification label flip ratio (default 0.05)")
    parser.add_argument("--out", type=str, default=None,
                        help="output data.npz path (default data/synthetic_<task>/data.npz)")
    parser.add_argument("--overwrite", action="store_true", help="allow overwriting an existing output file")
    args = parser.parse_args()

    if args.out is None:
        sub = "syn_cls" if args.task == "classification" else "syn_reg"
        out_path = Path(__file__).resolve().parent / sub / "data.npz"
    else:
        out_path = Path(args.out)

    if out_path.exists() and not args.overwrite:
        print(f"[skip] output exists (no --overwrite): {out_path}")
        return

    data = gen_synthetic(args.task, args.p, args.n, args.seed, args.n_outlier,
                         args.noise_ratio, args.flip_ratio)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, X=data["X"], y=data["y"], r=data["r"], w=data["w"], meta=data["meta"])
    m = data["meta"]
    print(f"[ok] {args.task} p={args.p} n={args.n} seed={args.seed}")
    print(f"  X={data['X'].shape}  r_nonzero={int((data['r'] == 1).sum())} ({int((data['r'] == 1).sum())/args.p:.0%})")
    print(f"  n_clusters={m['n_clusters']} sizes={m['cluster_sizes']} core_w={m['core_weights']}")
    print(f"  n_info={m['n_info']} n_weak={m['n_weak']} n_anom={m['n_anom']} n_noise={m['n_noise']}")
    print(f"  -> {out_path}")


if __name__ == "__main__":
    main()
