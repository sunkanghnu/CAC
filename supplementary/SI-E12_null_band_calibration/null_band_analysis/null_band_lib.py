# -*- coding: utf-8 -*-
"""Read-only loading helpers for the null-band tie / multiplicity audit.

Nothing in this module writes back to `cache/` or `results/`.  All outputs go to
`analysis/null_band_analysis/out/`.
"""
from __future__ import annotations

import glob
import os
import pickle
import sys

import numpy as np
import pandas as pd
import yaml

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
PROJ = HERE
while not os.path.isdir(os.path.join(PROJ, "fseval")):
    _p = os.path.dirname(PROJ)
    if _p == PROJ:
        raise RuntimeError("project root not found from %s" % HERE)
    PROJ = _p
EXP = PROJ                   # experiment/
CACHE = os.path.join(EXP, "cache")
RES = os.path.join(EXP, "results")
OUT = os.path.join(HERE, "out")
CLUSTER_RES = os.path.join(RES, "clustering_metrics", "all_unit.csv")

# single source of truth for dataset order / task labels
_STYLE_DIR = None
for _cand in (os.path.join(EXP, "paper", "final_assets"),
              os.path.join(EXP, "analysis", "figures")):
    if os.path.isfile(os.path.join(_cand, "style.py")):
        _STYLE_DIR = _cand
        break
if _STYLE_DIR is None:
    raise RuntimeError("style.py not found under %s" % EXP)
if _STYLE_DIR not in sys.path:
    sys.path.insert(0, _STYLE_DIR)
import style as house                                    # noqa: E402
TASKS = house.TASKS
DATASETS = house.DATASETS


def config():
    with open(os.path.join(HERE, "config.yaml"), encoding="utf-8") as f:
        return yaml.safe_load(f)


def registry():
    """dataset -> dict(task, tag, spec) for the 24 datasets in the manuscript."""
    with open(os.path.join(EXP, "configs", "datasets.yaml"), encoding="utf-8") as f:
        spec = yaml.safe_load(f)
    spec = spec.get("datasets", spec)

    reg = {}
    for task, names in DATASETS.items():
        for name in names:
            if name not in spec:
                raise KeyError("%s missing from configs/datasets.yaml" % name)
            tags = sorted(glob.glob(os.path.join(CACHE, name + "__*")))
            tags = [t for t in tags if os.path.isdir(t)]
            if len(tags) != 1:
                raise RuntimeError("%s: expected one cache tag, got %d"
                                   % (name, len(tags)))
            reg[name] = dict(task=task, tag=os.path.basename(tags[0]),
                             spec=spec[name])
    return reg


# ---------------------------------------------------------------------------
# cache index
# ---------------------------------------------------------------------------
def baseline_files(tag, task, q=200, seed=42):
    """(k, model) -> path of the baseline objective vector (length q)."""
    pat = os.path.join(CACHE, tag, "baseline", "%s_k*_q%d_s%d_*.npy"
                       % (task, q, seed))
    out = {}
    for p in glob.glob(pat):
        body = os.path.basename(p)[:-4]
        if not body.startswith(task + "_"):
            continue
        parts = body[len(task) + 1:].split("_")
        if len(parts) < 5 or len(parts[3]) != 10:
            continue                                     # legacy aggregate file
        k = int(parts[0][1:])
        out[(k, "_".join(parts[4:]))] = p
    return out


def metric_files(tag, task, k, q=200, seed=42):
    """criterion -> path of the criterion score vector for one (k) slice."""
    tail = "_%s_k%d_q%d_s%d.npy" % (task, k, q, seed)
    out = {}
    for p in glob.glob(os.path.join(CACHE, tag, "metrics",
                                    "metric_*" + tail)):
        head = os.path.basename(p)[len("metric_"):-len(tail)]
        method, _, ph = head.rpartition("_")
        if len(ph) != 10:
            continue
        out[method] = p
    return out


def load_vector(path, q=200):
    v = np.load(path).astype(float).reshape(-1)
    if v.size != q:
        raise RuntimeError("%s: expected %d values, got %d"
                           % (os.path.basename(path), q, v.size))
    return v


def n_test_map(name, tag):
    """test-set size of the dataset (constant across methods), or None."""
    p = os.path.join(RES, name, "method_metrics_%s.csv" % name)
    if os.path.exists(p):
        df = pd.read_csv(p, encoding="utf-8-sig")
        if "n_test" in df.columns:
            vals = df["n_test"].dropna().unique()
            if len(vals):
                return int(np.max(vals))
    sp = os.path.join(CACHE, tag, "splits.pkl")
    if os.path.exists(sp):
        with open(sp, "rb") as f:
            d = pickle.load(f)
        if isinstance(d, list) and len(d) >= 2:
            return int(len(d[1]))
        if isinstance(d, dict):
            for key in ("test", "idx_test", "test_idx"):
                if key in d:
                    return int(len(d[key]))
    return None


def cluster_n(name, tag):
    """sample count of a clustering dataset, taken from the dumped partitions."""
    fs = [f for f in glob.glob(os.path.join(CACHE, tag, "rawclust",
                                            "clustering_k*_q200_s42_*.npz"))
          if "_meta" not in os.path.basename(f)]
    if not fs:
        return None
    with np.load(fs[0], allow_pickle=True) as z:
        return int(z["labels"].shape[1])



def label_map():
    """method id -> display label, from configs/methods.yaml."""
    with open(os.path.join(EXP, "configs", "methods.yaml"), encoding="utf-8") as f:
        d = yaml.safe_load(f)["methods"]
    return {k: v.get("display", k) for k, v in d.items()}


def display_to_id():
    return {v: k for k, v in label_map().items()}


# ---------------------------------------------------------------------------
# published CAC values (used only for cross-checking, never recomputed here)
# ---------------------------------------------------------------------------
def published_cac(name, task):
    """(k, model, criterion) -> (|CAC|, p) as published.

    Method labels in the published csv are display strings; they are mapped
    back to the registry ids so that they line up with the cache file names.
    """
    out = {}
    d2i = display_to_id()
    if task == "clustering":
        if not os.path.exists(CLUSTER_RES):
            return out
        df = pd.read_csv(CLUSTER_RES, encoding="utf-8-sig")
        df = df[df["dataset"] == name]
        for r in df.itertuples(index=False):
            mid = d2i.get(r.method, r.method)
            out[(int(r.k), r.model, mid, r.metric)] = (
                abs(float(r.cac)), float(r.p))
        return out
    p = os.path.join(RES, name, "cac_%s.csv" % task)
    if not os.path.exists(p):
        return out
    df = pd.read_csv(p, encoding="utf-8-sig")
    for r in df.itertuples(index=False):
        mid = d2i.get(r.metric, r.metric)
        out[(int(r.k), r.model, mid)] = (
            abs(float(r.cac_spearman)), float(r.spearman_p))
    return out


# ---------------------------------------------------------------------------
# statistics
# ---------------------------------------------------------------------------
def spearman_rho(a, b):
    """Spearman rho on average ranks; identical to scipy.stats.spearmanr."""
    from scipy.stats import rankdata
    ra = rankdata(a)
    rb = rankdata(b)
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    return float(ra @ rb / np.sqrt((ra @ ra) * (rb @ rb)))


def tie_stats(v):
    """Basic tie description of a length-q vector."""
    _, counts = np.unique(v, return_counts=True)
    n = v.size
    return dict(
        n_unique=int(counts.size),
        tie_frac=float(1.0 - counts.size / n),
        largest_tie=int(counts.max()),
        min_meaningful_gap=float(np.min(np.diff(np.unique(v)))) if counts.size > 1 else np.nan,
    )


def null_band(obj, crit, n_perm, seed, alpha=0.05):
    """Empirical two-sided band of |rho| under permutation of `obj`.

    Permuting the objective values and re-ranking is equivalent to permuting
    its average-rank vector, because the rank of a value depends only on the
    tie group it belongs to.  So one matrix product gives all permutations.
    """
    from scipy.stats import rankdata
    n = obj.size
    ra = rankdata(obj)
    rb = rankdata(crit)
    za = (ra - ra.mean()) / np.sqrt(((ra - ra.mean()) ** 2).sum())
    zb = (rb - rb.mean()) / np.sqrt(((rb - rb.mean()) ** 2).sum())
    rho_obs = float(za @ zb)
    rng = np.random.default_rng(seed)
    idx = rng.permuted(np.tile(np.arange(n), (n_perm, 1)), axis=1)
    rho = za[idx] @ zb
    c95 = float(np.quantile(np.abs(rho), 1.0 - alpha))
    return rho_obs, c95, rho
