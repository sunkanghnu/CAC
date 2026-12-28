"""Geometric separability test (R2-11 supporting experiment).

Goal: test whether subspace geometric separability is an intermediate quantity
independent of accuracy. Three correlations guide the interpretation:
  rho(CAC, dSep)   criterion ranking quality -> geometry
  rho(dSep, RBP)   geometry -> accuracy (a value near 1 means redundancy)
  rho(CAC, RBP)    reference: existing manuscript conclusion

Data: cached actual selection results (selection/*.npy) or ranking prefixes recomputed
under the same pipeline. Random subsets are not treated as criteria; they only provide
the normalization baseline.

Usage: python -X utf8 geo_metrics.py --dataset student_success [--n-rand 100]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import traceback

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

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
sys.path.insert(0, EXP_DIR)

from fseval.config import Config                     # noqa: E402
from fseval import datasets as dsmod                 # noqa: E402
from fseval.methods import build_selectors           # noqa: E402

OUT_DIR = os.path.join(os.path.dirname(HERE), "results", "geometry_analysis")

METHODS = [
    "anova_f", "relieff", "mrmr", "cmim", "disr",
    "fcbf", "information_gain", "dcor",
    "variance", "sim_entropy", "ndfs",
]


def load_dataset(cfg, name):
    """Load under the main-pipeline convention: splits from the cache index, constant columns dropped using training rows only, scaler fit on training rows only."""
    spec = cfg.dataset(name)
    loader = getattr(dsmod, spec["loader"])
    path = cfg.dataset_file(name)
    ds = loader(path)

    cache = os.path.join(EXP_DIR, "cache", f"{name}__rawtrain-v1")
    if not os.path.exists(os.path.join(cache, "splits.pkl")):
        for v in ("globalstd-v1",):
            alt = os.path.join(EXP_DIR, "cache", f"{name}__{v}")
            if os.path.exists(os.path.join(alt, "splits.pkl")):
                cache = alt
                break
    split_path = os.path.join(cache, "splits.pkl")
    with open(split_path, "rb") as f:
        import pickle
        tr_idx, te_idx = pickle.load(f)

    # Constant columns: determine using training rows only
    keep = np.std(ds.X[tr_idx], axis=0) > 0
    if not keep.all():
        ds.X = ds.X[:, keep]
        ds.X_org = ds.X

    sc = StandardScaler().fit(ds.X[tr_idx])
    X_all = sc.transform(ds.X)
    y_all = ds.y
    X_tr = X_all[tr_idx]
    y_tr = y_all[tr_idx]
    X_org_tr = ds.X_org[tr_idx]
    return ds, X_all, y_all, X_tr, y_tr, X_org_tr, (tr_idx, te_idx)


def fisher_ratio(X, y):
    """tr(Sb)/tr(Sw). Model-agnostic measure of class separation in the subspace."""
    mu = X.mean(axis=0)
    Sb = 0.0
    Sw = 0.0
    for c in np.unique(y):
        Xc = X[y == c]
        muc = Xc.mean(axis=0)
        d = muc - mu
        Sb += Xc.shape[0] * float(d @ d)
        Z = Xc - muc
        Sw += float((Z * Z).sum())
    return Sb / max(Sw, 1e-12)


def sep_metrics(X, y):
    return {
        "sil": float(silhouette_score(X, y)),
        "fisher": fisher_ratio(X, y),
    }


def selected_indices(sel, X_tr, y_tr, X_org_tr, k, highdim, n_clusters):
    """Return feature indices actually selected by this criterion at k. ranking uses a prefix; search calls select(k)."""
    if getattr(sel, "mode", "ranking") == "ranking":
        if not getattr(sel, "_fitted", False):
            sel.fit(X_tr, y_tr, num_clusters=n_clusters, max_k=k,
                    highdim=highdim, task="classification", X_org=X_org_tr)
        order = sel.ranking
        return np.asarray(order[:k], dtype=int)
    sel.fit(X_tr, y_tr, num_clusters=n_clusters, max_k=k,
            highdim=highdim, task="classification", X_org=X_org_tr)
    return np.asarray(sel.select(k), dtype=int)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="student_success")
    ap.add_argument("--n-rand", type=int, default=100)
    ap.add_argument("--max-n", type=int, default=0,
                    help=">0 applies stratified subsampling to geometric metrics only (does not affect selection)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    cfg = Config()
    highdim = cfg.experiment.get("highdim", {})
    ds, X_all, y_all, X_tr, y_tr, X_org_tr, splits = load_dataset(cfg, args.dataset)
    n, p = X_all.shape
    n_clusters = len(np.unique(y_all))
    print(f"[data] {args.dataset}  n={n} p={p} classes={n_clusters} "
          f"majority={np.bincount(y_all).max()/n:.4f}")

    n_full = n
    if args.max_n and n > args.max_n:
        rng0 = np.random.default_rng(args.seed)
        parts = [rng0.choice(np.where(y_all == c)[0],
                             size=max(1, int(round(args.max_n * (y_all == c).mean()))),
                             replace=False) for c in np.unique(y_all)]
        sub = np.sort(np.concatenate(parts))
        X_all, y_all = X_all[sub], y_all[sub]
        n = X_all.shape[0]
        print(f"[sub] n {n_full} -> {n} (stratified subsampling for geometric metrics only)")

    k_grid = [int(round(f * p)) for f in np.linspace(0.1, 0.9, 9)]
    k_grid = sorted(set(max(2, k) for k in k_grid))

    # Use the k grid of the main-experiment CAC table (its rounding differs: ceil for 0.2p)
    cac_path = os.path.join(EXP_DIR, "results", args.dataset, "methods")
    probe = os.path.join(cac_path, f"{METHODS[0]}_classification.csv")
    if os.path.exists(probe):
        k_grid = sorted(pd.read_csv(probe)["k"].astype(int).unique().tolist())
    print(f"[k] {k_grid}")

    # All features and random baselines (built separately for each k)
    full = sep_metrics(X_all, y_all)
    rng = np.random.default_rng(args.seed)
    rand = {}
    for k in k_grid:
        rows = []
        for _ in range(args.n_rand):
            idx = rng.choice(p, size=k, replace=False)
            rows.append(sep_metrics(X_all[:, idx], y_all))
        rand[k] = {m: float(np.mean([r[m] for r in rows])) for m in rows[0]}
        rand[k]["sil_q05"] = float(np.quantile([r["sil"] for r in rows], 0.05))
        rand[k]["sil_q95"] = float(np.quantile([r["sil"] for r in rows], 0.95))
    print(f"[rand] mean sil by k: " +
          ", ".join(f"{k}:{rand[k]['sil']:.3f}" for k in k_grid))

    # Read CAC / RBP
    cac = {}
    for m in METHODS:
        fp = os.path.join(cac_path, f"{m}_classification.csv")
        if not os.path.exists(fp):
            print(f"[warn] no CAC file: {m}")
            continue
        df = pd.read_csv(fp)
        df = df.groupby("k", as_index=False).mean(numeric_only=True)
        for _, r in df.iterrows():
            cac[(m, int(r["k"]))] = {"cac": float(r["CACsp_mean"]),
                                     "rbp": float(r["RBP_mean"])}

    rows = []
    sels = {s.name: s for s in build_selectors(cfg, "classification", METHODS)}
    for m in METHODS:
        sel = sels.get(m)
        if sel is None:
            print(f"[warn] no selector: {m}")
            continue
        for k in k_grid:
            try:
                idx = selected_indices(sel, X_tr, y_tr, X_org_tr, k, highdim, n_clusters)
            except Exception as e:                     # noqa: BLE001
                print(f"[fail-select] {m} k={k}: {e}")
                continue
            met = sep_metrics(X_all[:, idx], y_all)
            denom = {mm: full[mm] - rand[k][mm] for mm in ("sil", "fisher")}
            row = {"dataset": args.dataset, "method": m, "k": k, "fsr": k / p,
                   "sil": met["sil"], "fisher": met["fisher"],
                   "sil_rand": rand[k]["sil"], "fisher_rand": rand[k]["fisher"],
                   "sil_full": full["sil"], "fisher_full": full["fisher"]}
            for mm in ("sil", "fisher"):
                head = denom[mm]
                row[f"{mm}_excess"] = met[mm] - rand[k][mm]
                row[f"{mm}_dnorm"] = (met[mm] - rand[k][mm]) / head if abs(head) > 1e-6 else np.nan
            info = cac.get((m, k), {})
            row.update(info)
            rows.append(row)

    df = pd.DataFrame(rows)
    os.makedirs(OUT_DIR, exist_ok=True)
    cells = os.path.join(OUT_DIR, f"geo_cells_{args.dataset}.csv")
    df.to_csv(cells, index=False, encoding="utf-8-sig")
    print(f"[write] {cells}  rows={len(df)}")

    # Self-check: normalized gain for random subsets should be ~0 (exactly 0 with the same random baseline; verifies the denominator)
    bad = df["sil_dnorm"].isna().sum()
    print(f"[check] sil_dnorm NaN={bad} (headroom approaches 0 as k approaches p; expected)")

    # Three correlations
    def sp(a, b):
        sub = df[[a, b]].dropna()
        if len(sub) < 4:
            return float("nan"), float("nan"), len(sub)
        r, pval = spearmanr(sub[a], sub[b])
        return float(r), float(pval), len(sub)

    pairs = [("cac", "sil_dnorm"), ("cac", "sil_excess"),
             ("cac", "rbp"), ("sil_dnorm", "rbp"), ("sil_excess", "rbp"),
             ("fisher_dnorm", "rbp"), ("cac", "fisher_dnorm")]
    print("\n[corr] across (criterion x k) cells")
    corr_rows = []
    for a, b in pairs:
        r, pv, n_ = sp(a, b)
        corr_rows.append({"dataset": args.dataset, "x": a, "y": b,
                          "rho": r, "p": pv, "n": n_})
        print(f"  rho({a:>14}, {b:>12}) = {r: .3f}  p={pv:.3g}  n={n_}")

    print("\n[corr] fixed k, across criteria")
    for k in k_grid:
        sub = df[df["k"] == k]
        if len(sub) < 4:
            continue
        r1, p1 = spearmanr(sub["cac"], sub["sil_dnorm"], nan_policy="omit")
        r2, p2 = spearmanr(sub["cac"], sub["rbp"], nan_policy="omit")
        print(f"  k={k:>3}  rho(CAC,dSil)={r1: .3f} (p={p1:.3g})   "
              f"rho(CAC,RBP)={r2: .3f} (p={p2:.3g})")
        corr_rows.append({"dataset": args.dataset, "x": "cac", "y": "sil_dnorm",
                          "k": k, "rho": float(r1), "p": float(p1), "n": len(sub)})

    pd.DataFrame(corr_rows).to_csv(os.path.join(OUT_DIR, f"geo_corr_{args.dataset}.csv"),
                                   index=False, encoding="utf-8-sig")

    # Overview: by criterion
    for a, b in [("cac", "fisher_excess"), ("fisher_excess", "rbp"), ("cac", "sil_excess")]:
        s_ = df[[a, b]].dropna()
        if len(s_) >= 4:
            r, pv = spearmanr(s_[a], s_[b])
            print(f"  rho({a:>14},{b:>14}) = {r: .3f}  p={pv:.3g}  n={len(s_)}")

    print("\n[by method] median CAC / RBP / dSep")
    g = df.groupby("method").agg(cac=("cac", "mean"), rbp=("rbp", "mean"),
                                 dnorm=("sil_dnorm", "median"),
                                 excess=("sil_excess", "median"),
                                 fexc=("fisher_excess", "median")).sort_values("cac")
    print(g.round(3).to_string())


if __name__ == "__main__":
    try:
        main()
    except Exception:                                  # noqa: BLE001
        traceback.print_exc()
        sys.exit(1)
