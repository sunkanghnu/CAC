"""Cache layer (method-level isolation, no global version number).

One directory per dataset; cache key = method name + param hash + level.
To recompute a method, delete its cache files without affecting others; a
global version number is no longer used.

Layout:
    <cache_dir>/<dataset>/
        splits.pkl
        shared/<task>_<side>.pkl                 -- SharedStats (FSF-independent)
        subsets/<task>_k<k>_q<q>_s<seed>.npy     -- random subsets
        baseline/<task>_k<k>_q<q>_s<seed>_<mh>_<model>.npy  -- per-model random-baseline OA
        rawpred/<task>_k<k>_q<q>_s<seed>_<mh>_<model>.npz  -- per-model random-baseline raw pred
        metrics/metric_<method>_<ph>_<task>_k<k>_q<q>_s<seed>.npy  -- per-method criterion
        ranking/<method>_<ph>.npy                -- full-feature ranking
        selection/<method>_<ph>_k<k>.npy         -- search selection at k
        fsacc/<method>_<ph>_k<k>_<mh>_<model>.npy -- per-model OA
        fsraw/<method>_<ph>_k<k>_<mh>_<model>.npz -- per-model selected-subset raw pred

    Legacy aggregate-packing files (baseline/fsacc/fsraw without a model suffix)
    remain readable for migration but are not written by the new pipeline.
"""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np

from .logging_utils import get_logger

log = get_logger()


def param_hash(params: dict | None, length: int = 10) -> str:
    """Deterministic hash of method params (part of cache key; changes invalidate it)."""
    payload = json.dumps(params or {}, sort_keys=True, default=str)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:length]


def compose_hash(*parts, length: int = 10) -> str:
    """Combine key parts into one cache-key hash.
    
    Each cache depends on different parts, so changing only the selection side
    does not invalidate criterion caches (and vice versa):
        metrics   = params + criterion source + stats source
        selection = params + selection source
        fsacc     = params + selection source + model config
        baseline  = model config
        shared    = stats source + sampling threshold
    """
    payload = "|".join(str(p) for p in parts if p is not None)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:length]


class Cache:
    def __init__(self, cache_dir: str, dataset: str):
        self.root = os.path.join(cache_dir, dataset)
        os.makedirs(self.root, exist_ok=True)

    def _path(self, *parts: str) -> str:
        p = os.path.join(self.root, *parts)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        return p

    def has(self, path: str) -> bool:
        return os.path.exists(path)

    def remove(self, path: str):
        """Delete a cache file directly when recompute is needed (no version number)."""
        if os.path.exists(path):
            os.remove(path)
            log.info("cache remove: %s", os.path.relpath(path, self.root))

    # ------------------------------------------------------------------
    def splits_path(self) -> str:
        return self._path("splits.pkl")

    def shared_path(self, task: str, side: str, sh: str = "") -> str:
        """sh: hash of stats source + sampling threshold (empty falls back to legacy key)."""
        name = f"{task}_{side}" + (f"_{sh}" if sh else "")
        return self._path("shared", name + ".pkl")

    def shared_comp_path(self, namespace: str, comp: str, chash: str) -> str:
        """Cache file for one stat component (invalidated per component).
        
        namespace e.g. "classification_test" (task + evaluation side).
        """
        return self._path("shared", "components", f"{namespace}__{comp}__{chash}.pkl")

    def subsets_path(self, task: str, k: int, q: int, seed: int) -> str:
        return self._path("subsets", f"{task}_k{k}_q{q}_s{seed}.npy")

    def baseline_path(self, task: str, k: int, q: int, seed: int, mh: str = "") -> str:
        """Legacy aggregate baseline file (q, n_models); read-only migration source."""
        name = f"{task}_k{k}_q{q}_s{seed}" + (f"_{mh}" if mh else "")
        return self._path("baseline", name + ".npy")

    def baseline_model_path(self, task: str, k: int, q: int, seed: int,
                            mh: str, model: str) -> str:
        """Per-model random-baseline OA (q,)."""
        return self._path("baseline",
                          f"{task}_k{k}_q{q}_s{seed}_{mh}_{model}.npy")


    def metric_path(self, method: str, ph: str, task: str, k: int, q: int, seed: int) -> str:
        return self._path("metrics",
                          f"metric_{method}_{ph}_{task}_k{k}_q{q}_s{seed}.npy")

    def rawpred_path(self, task: str, k: int, q: int, seed: int,
                     mh: str, model: str) -> str:
        """Raw per-subset classifier outputs (pred labels + positive-class score).

        One file per (dataset, task, k, q, seed, model-config, model):
            rawpred/<task>_k<k>_q<q>_s<seed>_<mh>_<model>.npz
        Contents: y_true, pred, score, classes, model.  Kept separate from
        baseline/ so existing OA caches remain untouched.
        """
        return self._path("rawpred",
                          f"{task}_k{k}_q{q}_s{seed}_{mh}_{model}.npz")

    def baseline_multi_path(self, task: str, k: int, q: int, seed: int,
                            mh: str, mver: str) -> str:
        """Derived multi-metric baseline (OA/bACC/F1/macro-F1/AUROC)."""
        return self._path("baseline_multi",
                          f"{task}_k{k}_q{q}_s{seed}_{mh}_{mver}.npz")

    def fsraw_path(self, method: str, ph: str, k: int) -> str:
        """Legacy aggregate raw predictions for all classifiers (read-only migration source)."""
        return self._path("fsraw", f"{method}_{ph}_k{k}.npz")

    def fsraw_model_path(self, method: str, ph: str, k: int,
                         mh: str, model: str) -> str:
        """Per-model raw predictions for one selected subset.

        Contents: y_true, pred, score, classes, confusion, model, model_hash.
        pred/score are 1-D over the test set; confusion is the C x C matrix
        rebuilt from y_true/pred.  This file is the source of truth for OA,
        bFACC, F1, macro-F1 and any later threshold-free metric.
        """
        return self._path("fsraw",
                          f"{method}_{ph}_k{k}_{mh}_{model}.npz")


    def ranking_path(self, method: str, ph: str) -> str:
        return self._path("ranking", f"{method}_{ph}.npy")

    def selection_path(self, method: str, ph: str, k: int) -> str:
        return self._path("selection", f"{method}_{ph}_k{k}.npy")

    def fsacc_path(self, method: str, ph: str, k: int) -> str:
        """Legacy aggregate per-model accuracy (n_models,); read-only migration source."""
        return self._path("fsacc", f"{method}_{ph}_k{k}.npy")

    def fsacc_model_path(self, method: str, ph: str, k: int,
                         mh: str, model: str) -> str:
        """Per-model OA cache (scalar saved as a 0-D float)."""
        return self._path("fsacc",
                          f"{method}_{ph}_k{k}_{mh}_{model}.npy")


    # ------------------------------------------------------------------
    def purge_methods(self, method_ids) -> int:
        """Purge all caches for given methods (metrics/ranking/selection/fsacc); return count.
        
        Must purge after implementation/param changes to avoid silent stale hits.
        """
        import glob
        n = 0
        for mid in method_ids:
            for sub in ("metrics", "ranking", "selection", "fsacc", "fsraw"):
                d = os.path.join(self.root, sub)
                if not os.path.isdir(d):
                    continue
                prefix = "metric_{}_".format(mid) if sub == "metrics" else "{}_".format(mid)
                for f in glob.glob(os.path.join(d, prefix + "*")):
                    os.remove(f)
                    n += 1
                    log.info("cache remove: %s", os.path.relpath(f, self.root))
        return n

    def save_npy(self, path: str, arr: np.ndarray):
        np.save(path, arr)
        log.info("cache save: %s", os.path.relpath(path, self.root))

    def load_npy(self, path: str):
        if not self.has(path):
            return None
        log.info("cache hit: %s", os.path.relpath(path, self.root))
        return np.load(path, allow_pickle=True)

    def save_pkl(self, path: str, obj):
        import pickle
        with open(path, "wb") as f:
            pickle.dump(obj, f, protocol=4)
        log.info("cache save: %s", os.path.relpath(path, self.root))

    def load_pkl(self, path: str):
        import pickle
        if not self.has(path):
            return None
        log.info("cache hit: %s", os.path.relpath(path, self.root))
        with open(path, "rb") as f:
            return pickle.load(f)
