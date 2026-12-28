"""F6 library: wrapper / embedded criteria on the published random-subset grid.

Design rules (see the F6 wrapper/embedded experiment plan):
  * features, splits, constant-column removal and standardization come from
    fseval.pipeline.DatasetExperiment.prepare(), never re-implemented here;
  * subsets and random-baseline TA are read from the experiment cache written by
    the published run (seed 42), never redrawn;
  * CAC is fseval.evaluation.compute_cac, the same implementation as the paper;
  * criteria are scored on training rows only.  The test side is never touched.
"""
from __future__ import annotations

import glob
import json
import os
import sys
import time

import numpy as np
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


THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = _find_experiment_root(THIS_DIR)
EXP_ROOT = PROJECT_ROOT
if EXP_ROOT not in sys.path:
    sys.path.insert(0, EXP_ROOT)

from fseval.cache import Cache                     # noqa: E402
from fseval.config import Config                   # noqa: E402
from fseval.models import build_models             # noqa: E402
from fseval.pipeline import (DATA_CACHE_TAG, LEGACY_CACHE_TAG,  # noqa: E402
                             DatasetExperiment)

CONFIG_PATH = os.path.join(THIS_DIR, "config.yaml")


# ---------------------------------------------------------------- config / io
def load_config(path: str = CONFIG_PATH) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_config(cfg: dict, path: str = CONFIG_PATH) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
    os.replace(tmp, path)


def out_dir(cfg: dict, key: str, *parts: str) -> str:
    d = os.path.join(THIS_DIR, cfg["paths"][key], *parts)
    os.makedirs(d, exist_ok=True)
    return d


def save_npy(path: str, arr: np.ndarray) -> None:
    tmp = path + ".tmp.npy"
    np.save(tmp, arr)
    os.replace(tmp, path)


def save_json(path: str, obj: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def load_json(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------- dataset side
def experiment_cfg() -> Config:
    return Config()


def cache_tag(pre_split: bool) -> str:
    return LEGACY_CACHE_TAG if pre_split else DATA_CACHE_TAG


def prepare_dataset(exp: Config, name: str):
    """Return (ds, cache) with the published splits, scaling and constants drop."""
    ds_cfg = exp.dataset(name)
    pre_split = bool(ds_cfg.get("pre_split", False))
    tag = cache_tag(pre_split)
    cache = Cache(exp.cache_dir, f"{name}__{tag}")
    ds = DatasetExperiment(exp, name).prepare().ds
    if getattr(ds, "task", None) is None:
        ds.task = ds_cfg["task"]
    return ds, cache, tag


def k_levels(cache: Cache, task: str, seed: int) -> list:
    """Published k grid, read from the cache filenames (not recomputed from FSR)."""
    pat = r"(?:^|[/\\])%s_k(\d+)_q(\d+)_s%d\.npy$" % (task, seed)
    import re
    rx = re.compile(pat)
    out = []
    for f in glob.glob(os.path.join(os.path.dirname(cache.subsets_path(task, 1, 1, seed)),
                                    "*.npy")):
        m = rx.search(f)
        if m:
            out.append((int(m.group(1)), int(m.group(2))))
    return sorted(out)


def load_subsets(cache: Cache, task: str, k: int, q: int, seed: int) -> np.ndarray:
    arr = np.load(cache.subsets_path(task, k, q, seed))
    if arr.shape != (q, k):
        raise RuntimeError("subset cache shape mismatch: %s vs (%d,%d)" % (arr.shape, q, k))
    return np.asarray(arr, dtype=int)


def baseline_ta(cache: Cache, task: str, k: int, q: int, seed: int, model: str) -> np.ndarray:
    d = os.path.dirname(cache.baseline_path(task, k, q, seed))
    hits = glob.glob(os.path.join(d, "%s_k%d_q%d_s%d_*_%s.npy" % (task, k, q, seed, model)))
    if len(hits) != 1:
        raise RuntimeError("baseline cache for %s/%s: %d hits" % (model, task, len(hits)))
    arr = np.load(hits[0])
    if arr.shape != (q,):
        raise RuntimeError("baseline shape %s != (%d,)" % (arr.shape, q))
    return np.asarray(arr, dtype=float)


def task_models(exp: Config, ds_cfg: dict) -> dict:
    return build_models(exp, ds_cfg["task"], ds_cfg)


# ---------------------------------------------------------------- task metric
def task_score(y_true, y_pred, task: str) -> float:
    """Task accuracy exactly as pipeline._eval_one_detail defines it."""
    y = np.asarray(y_true).ravel()
    p = np.asarray(y_pred).ravel()
    if task == "classification":
        return float(np.mean(p == y))
    y = y.astype(float)
    p = p.astype(float)
    denom = float(np.linalg.norm(y))
    if denom < 1e-12:
        return float("nan")
    return float(1.0 - np.linalg.norm(y - p) / denom)


def fold_partition(n_rows: int, n_folds: int, seed: int) -> list:
    from sklearn.model_selection import KFold
    return [(tr, va) for tr, va in
            KFold(n_splits=n_folds, shuffle=True, random_state=seed).split(np.zeros(n_rows))]


# ---------------------------------------------------------------- wrapper
def _wrapper_one(S, X, y, models, names, folds, task):
    from sklearn.base import clone
    Xs = X[:, S]
    out = []
    for name in names:
        vals = []
        for tr, va in folds:
            m = clone(models[name])
            m.fit(Xs[tr], y[tr])
            vals.append(task_score(y[va], m.predict(Xs[va]), task))
        out.append(float(np.mean(vals)))
    return out


def wrapper_matrix(ds, models: dict, subsets: np.ndarray, n_folds: int,
                   seed: int, n_jobs: int, progress: bool = True):
    """(q, n_models) matrix of 5-fold CV task accuracy over training rows only."""
    from joblib import Parallel, delayed
    names = list(models)
    folds = fold_partition(ds.X_train.shape[0], n_folds, seed)
    t0 = time.time()
    rows = Parallel(n_jobs=n_jobs, backend="loky", verbose=0)(
        delayed(_wrapper_one)(np.asarray(S, dtype=int), ds.X_train, ds.y_train,
                              models, names, folds, ds.task)
        for S in subsets)
    wall = time.time() - t0
    if progress:
        print("    wrapper: %d subsets x %d models x %d folds in %.1f s"
              % (len(subsets), len(names), n_folds, wall))
    return names, np.asarray(rows, dtype=float), wall


# ---------------------------------------------------------------- embedded
def lam_max(X: np.ndarray, y: np.ndarray, task: str, alpha: float) -> float:
    """Smallest penalty at which the solution is all-zero (analytic null gradient)."""
    n = X.shape[0]
    if task == "regression":
        yc = y.astype(float) - float(np.mean(y))
        g = np.abs(X.T @ yc) / n
        return float(g.max() / alpha)
    y = np.asarray(y)
    classes = np.unique(y)
    best = 0.0
    for c in classes:
        ind = (y == c).astype(float)
        p = float(ind.mean())
        g = np.abs((X.T @ (p - ind)) / n)
        best = max(best, float(g.max()))
    return float(best / alpha)


def _fit_penalized(X, y, task, lam, alpha, logit_c):
    n, k = X.shape
    if task == "regression":
        from sklearn.linear_model import ElasticNet
        est = ElasticNet(alpha=lam, l1_ratio=alpha, fit_intercept=True,
                         max_iter=5000, tol=1e-4, selection="cyclic")
    else:
        from sklearn.linear_model import LogisticRegression
        # sklearn >= 1.8 expresses the elastic net through l1_ratio in (0, 1);
        # the deprecated penalty argument is not passed.
        est = LogisticRegression(l1_ratio=alpha, solver="saga",
                                 C=1.0 / (2.0 * n * lam * logit_c), fit_intercept=True,
                                 max_iter=1000, tol=1e-4, random_state=42)
    est.fit(X, y)
    return est


def penalized_objective(est, X, y, task, lam, alpha):
    """P = mean loss + lam(alpha|beta|_1 + (1-alpha)|beta|_2^2/2), our own formula."""
    W = np.atleast_2d(np.asarray(est.coef_, dtype=float))
    b = np.atleast_1d(np.asarray(est.intercept_, dtype=float))
    if task == "regression":
        pred = X @ W.ravel() + float(b[0])
        r = y.astype(float) - pred
        loss = 0.5 * float(np.dot(r, r)) / X.shape[0]
        pen = lam * (alpha * np.abs(W).sum() + 0.5 * (1 - alpha) * float(np.sum(W ** 2)))
        return float(loss + pen)
    proba = est.predict_proba(X)
    idx = np.searchsorted(np.asarray(est.classes_), np.asarray(y))
    p_true = np.clip(proba[np.arange(len(y)), idx], 1e-12, 1.0)
    loss = float(np.mean(-np.log(p_true)))
    pen = lam * (alpha * np.abs(W).sum() + 0.5 * (1 - alpha) * float(np.sum(W ** 2)))
    return float(loss + pen)


def loss_gradient(est, X, y, task):
    """Gradient of the mean loss at the fitted solution, same shape as coef_.

    Regression uses r = pred - y, so grad = X^T r / n.  A binary classifier has a
    single coefficient row against two probability columns; the multinomial case
    has one row per class.
    """
    W = np.atleast_2d(np.asarray(est.coef_, dtype=float))
    n = X.shape[0]
    if task == "regression":
        b = float(np.atleast_1d(est.intercept_)[0])
        r = X @ W.ravel() + b - y.astype(float)
        return ((X.T @ r) / n).reshape(1, -1)
    proba = np.asarray(est.predict_proba(X), dtype=float)
    classes = np.asarray(est.classes_)
    if W.shape[0] == 1 and classes.size == 2:
        ind = (y == classes[1]).astype(float)
        return ((X.T @ (proba[:, 1] - ind)) / n).reshape(1, -1)
    G = np.zeros_like(W)
    for r_i, c in enumerate(classes):
        ind = (y == c).astype(float)
        G[r_i] = (X.T @ (proba[:, r_i] - ind)) / n
    return G


def kkt_residual(est, X, y, task, lam, alpha, relative=True):
    """Max violation of g + lam(1-a)W + lam a sign(W) = 0.

    The relative form is scaled by lam*a and therefore inflates as the penalty
    approaches zero; the absolute form is the one used as an acceptance gate.
    """
    W = np.atleast_2d(np.asarray(est.coef_, dtype=float))
    g = loss_gradient(est, X, y, task)
    act = np.abs(W) > 0
    smooth = g[act] + lam * (1 - alpha) * W[act] + lam * alpha * np.sign(W[act])
    zero = np.abs(g[~act]) - lam * alpha
    res = max(float(np.abs(smooth).max()) if smooth.size else 0.0,
              float(np.clip(zero, 0, None).max()) if zero.size else 0.0)
    return res / (lam * alpha) if relative else res


def effective_scale(est, X, y, task, lam, alpha):
    """Ratio of the penalty strength the solver actually applied to the requested lam.

    At the optimum g = -lam_eff * ((1-a) W + a sign(W)); solving for lam_eff on the
    active coordinates and taking the median gives the divergence between the
    solver's internal scaling and our definition.
    """
    W = np.atleast_2d(np.asarray(est.coef_, dtype=float))
    g = loss_gradient(est, X, y, task)
    act = np.abs(W) > 0
    if not act.any():
        return float("nan")
    denom = (1 - alpha) * W[act] + alpha * np.sign(W[act])
    vals = -g[act] / denom
    return float(np.median(vals) / lam)


def _embedded_one(S, X, y, task, lam, alpha, logit_c):
    Xs = X[:, S]
    est = _fit_penalized(Xs, y, task, lam, alpha, logit_c)
    obj = penalized_objective(est, Xs, y, task, lam, alpha)
    W = np.atleast_2d(np.asarray(est.coef_, dtype=float))
    active = float(np.mean((np.abs(W) > 1e-10).sum(axis=0)))
    it = getattr(est, "n_iter_", 1)
    it = int(np.max(np.atleast_1d(it))) if it is not None else 1
    return obj, active, it


def embedded_matrix(ds, subsets, task, lam, alpha, logit_c, n_jobs, progress=True):
    from joblib import Parallel, delayed
    t0 = time.time()
    res = Parallel(n_jobs=n_jobs, backend="loky", verbose=0)(
        delayed(_embedded_one)(np.asarray(S, dtype=int), ds.X_train, ds.y_train,
                               task, lam, alpha, logit_c)
        for S in subsets)
    wall = time.time() - t0
    obj = np.asarray([r[0] for r in res], dtype=float)
    active = np.asarray([r[1] for r in res], dtype=float)
    if progress:
        print("    embedded: %d subsets, lam=%.3g, nonzero_rate=%.3f, in %.1f s"
              % (len(subsets), lam, float(np.mean(active > 0)), wall))
    return obj, active, wall


# ---------------------------------------------------------------- diagnostics
def vector_diag(v: np.ndarray) -> dict:
    v = np.asarray(v, dtype=float)
    finite = v[np.isfinite(v)]
    n = finite.size
    if n == 0:
        return {"n": 0, "n_distinct": 0, "tie_fraction": float("nan")}
    uniq, counts = np.unique(finite, return_counts=True)
    tie = float(np.sum(counts * (counts - 1) / 2.0) / (n * (n - 1) / 2.0)) if n > 1 else 0.0
    return {"n": int(n), "n_distinct": int(uniq.size), "tie_fraction": round(tie, 6),
            "min": float(finite.min()), "max": float(finite.max()), "nan": int(np.sum(~np.isfinite(v)))}


def cac_cells(ta: np.ndarray, crit: np.ndarray, names_ta, names_crit, direction):
    """Spearman/Kendall CAC via the paper implementation, per (eval model, criterion)."""
    from fseval.evaluation import compute_cac
    accs = np.asarray(ta, dtype=float)
    metrics = np.asarray(crit, dtype=float)
    dirs = np.asarray(direction, dtype=float).reshape(-1)
    sp, kd, sp_p, kd_p = compute_cac(accs, metrics, dirs)
    rows = []
    for i, m in enumerate(names_ta):
        for j, c in enumerate(names_crit):
            rows.append({"eval_model": m, "criterion": c,
                         "cac_spearman": float(sp[i, j]), "cac_kendall": float(kd[i, j]),
                         "p_spearman": float(sp_p[i, j]), "p_kendall": float(kd_p[i, j])})
    return rows


# ---------------------------------------------------------------- cached stages
def _cfg_hash(cfg: dict, exp: Config, ds_name: str, kind: str) -> str:
    """Stable fingerprint of everything that changes a criterion vector."""
    import hashlib
    from fseval.models import effective_model_specs
    pr = cfg["protocol"]
    ds_cfg = exp.dataset(ds_name)
    payload = {"kind": kind, "ds": ds_name, "task": ds_cfg["task"],
               "alpha": pr["alpha"], "folds": pr["folds"], "fold_seed": pr["fold_seed"],
               "subset_seed": pr["subset_seed"],
               "models": effective_model_specs(exp, ds_cfg["task"], ds_cfg),
               "logit_c": cfg["embedded"].get("logit_c"),
               "c_levels": cfg["embedded"]["c_levels"].get(ds_cfg["task"])}
    return hashlib.sha1(json.dumps(payload, sort_keys=True,
                                   default=str).encode()).hexdigest()[:12]


def crit_path(cfg: dict, kind: str, ds_name: str, k: int, q: int, seed: int):
    d = out_dir(cfg, "crit")
    stem = "%s__%s__k%d_q%d_s%d" % (ds_name, kind, k, q, seed)
    return os.path.join(d, stem + ".npy"), os.path.join(d, stem + ".json")


def run_wrapper(cfg: dict, exp: Config, ds_name: str, k: int, q: int,
                force: bool = False, progress: bool = True):
    """Wrapper criterion matrix; reused from disk unless the fingerprint changed."""
    pr = cfg["protocol"]
    seed = pr["subset_seed"]
    npy_p, meta_p = crit_path(cfg, "wrapper", ds_name, k, q, seed)
    h = _cfg_hash(cfg, exp, ds_name, "wrapper")
    if os.path.exists(npy_p) and os.path.exists(meta_p) and not force:
        meta = load_json(meta_p)
        if meta.get("hash") == h:
            crit = np.load(npy_p)
            if progress:
                print("    wrapper %s k=%d: cache hit (%d cells)" % (ds_name, k, crit.size))
            return meta["names"], crit, "cache"
    ds, cache, tag = prepare_dataset(exp, ds_name)
    subsets = load_subsets(cache, ds.task, k, q, seed)
    models = task_models(exp, exp.dataset(ds_name))
    names, crit, wall = wrapper_matrix(ds, models, subsets, pr["folds"], pr["fold_seed"],
                                      pr["n_jobs"], progress=progress)
    save_npy(npy_p, crit)
    save_json(meta_p, {"names": names, "wall_s": round(wall, 1), "hash": h,
                       "k": k, "q": q, "n_folds": pr["folds"], "seed": seed,
                       "dataset": ds_name, "task": ds.task, "p": int(ds.n_features),
                       "n_train": int(ds.X_train.shape[0])})
    return names, crit, "computed"


def run_embedded(cfg: dict, exp: Config, ds_name: str, k: int, q: int,
                 force: bool = False, progress: bool = True):
    """Embedded criterion matrix at the two frozen levels (columns: c*, c*/10)."""
    pr = cfg["protocol"]
    seed = pr["subset_seed"]
    npy_p, meta_p = crit_path(cfg, "embedded", ds_name, k, q, seed)
    h = _cfg_hash(cfg, exp, ds_name, "embedded")
    if os.path.exists(npy_p) and os.path.exists(meta_p) and not force:
        meta = load_json(meta_p)
        if meta.get("hash") == h:
            crit = np.load(npy_p)
            if progress:
                print("    embedded %s k=%d: cache hit (%d cells)" % (ds_name, k, crit.size))
            return meta["names"], crit, "cache"
    ds, cache, tag = prepare_dataset(exp, ds_name)
    subsets = load_subsets(cache, ds.task, k, q, seed)
    levels = cfg["embedded"]["c_levels"][ds.task]
    logit_c = float(cfg["embedded"]["logit_c"])
    lam_top = lam_max(ds.X_train, ds.y_train.astype(float), ds.task, pr["alpha"])
    cols, walls, actives, names = [], [], [], []
    for c in levels:
        obj, active, wall = embedded_matrix(ds, subsets, ds.task, c * lam_top,
                                            pr["alpha"], logit_c, pr["n_jobs"],
                                            progress=progress)
        cols.append(obj)
        actives.append(active)
        walls.append(wall)
        names.append("embedded_c%g" % c)
    crit = np.column_stack(cols)
    save_npy(npy_p, crit)
    save_npy(npy_p.replace(".npy", "__active.npy"), np.column_stack(actives))
    save_json(meta_p, {"names": names, "wall_s": round(sum(walls), 1), "hash": h,
                       "k": k, "q": q, "levels": levels, "lam_top": lam_top,
                       "logit_c": logit_c, "dataset": ds_name, "task": ds.task,
                       "p": int(ds.n_features), "n_train": int(ds.X_train.shape[0])})
    return names, crit, "computed"
