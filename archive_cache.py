# -*- coding: utf-8 -*-
"""Cache archive: reorganize existing caches by method (no recomputation).

Background: metric criteria columns were stored as per-task full matrices (<task>_k{k}_q{q}_s{seed}_c{C}_v{V}.npy),
and ranking/selection/fsacc/shared filenames carried global version numbers. This script
reorganizes caches into a method-level, version-free layout:

    shared/<task>_<side>.pkl                       (copied from the highest-version *_v*.pkl)
    ranking/<method>_<ph>.npy / selection / fsacc   (renamed to drop _vN)
    metrics/metric_<method>_<ph>_<task>_k{k}_q{q}_s{seed}.npy
        (split full matrices by column: c4_v6 uses new FSF order; c3_v5 uses old FSF order;
         only methods in the new FSF order of the current task; skip if the key already exists)

Old full-matrix files are kept (for traceability) and can be cleaned up after archiving.
"""
from __future__ import annotations

import glob
import io
import os
import pickle
import re
import shutil
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import numpy as np
import pandas as pd

from fseval.cache import Cache, param_hash
from fseval.config import Config
from fseval.stats import (FSF_ORDER_CLASSIFICATION, FSF_ORDER_REGRESSION,
                          FSF_ORDER_CLUSTERING)

CFG = Config()
CACHE_DIR = CFG.cache_dir
RESULTS_DIR = CFG.result_dir

NEW_FSF = {
    "classification": FSF_ORDER_CLASSIFICATION,
    "regression": FSF_ORDER_REGRESSION,
    "clustering": FSF_ORDER_CLUSTERING,
}
METRIC_RE = re.compile(
    r"^(?P<task>\w+)_k(?P<k>\d+)_q(?P<q>\d+)_s(?P<seed>\d+)_c(?P<crit>\d+)_v(?P<ver>\d+)\.npy$")


def task_of(ds: str) -> str:
    try:
        return CFG.dataset(ds)["task"]
    except Exception:
        return None


def _ph_of(mid: str) -> str:
    spec = CFG.methods.get(mid, {})
    return param_hash(spec.get("params", {}))


def _old_fsf_from_shared(ds: str, task: str, side: str, ver: int, n_cols: int):
    """Read fsf_order (old column order) from a given-version shared pkl; return None on column-count mismatch."""
    p = os.path.join(CACHE_DIR, ds, "shared", f"{task}_{side}_v{ver}.pkl")
    if not os.path.exists(p):
        return None
    try:
        with open(p, "rb") as f:
            stats = pickle.load(f)
        fsf = list(stats.fsf_order)
        return fsf if len(fsf) == n_cols else None
    except Exception:
        return None


def _old_fsf_from_ci(ds: str, task: str):
    """Recover historical FSF_ORDER (method-id order) from the cac long table.

    The metric column of the cac long table holds display names; map back to method ids via methods.yaml display.
    Use the first group of metric column order at the smallest k level.
    """
    p = os.path.join(RESULTS_DIR, ds, f"cac_{task}.csv")
    if not os.path.exists(p):
        return None
    df = pd.read_csv(p)
    if "k" not in df.columns or "metric" not in df.columns:
        return None
    k0 = df["k"].min()
    disps = [str(x) for x in df.loc[df["k"] == k0, "metric"].tolist()]
    disp2id = {spec.get("display", mid): mid for mid, spec in CFG.methods.items()}
    ids = []
    for d in disps:
        if d not in disp2id:
            return None
        ids.append(disp2id[d])
    return ids


def _old_fsf(ds: str, task: str, side: str, n_cols: int, ver: int = 5):
    """Old full-matrix (c3_v5) column order: prefer the v5 shared fsf_order, else the cac long-table mapping."""
    fsf = _old_fsf_from_shared(ds, task, side, ver, n_cols)
    if fsf is not None:
        return fsf
    fsf = _old_fsf_from_ci(ds, task)
    if fsf is not None and len(fsf) == n_cols:
        return fsf
    return None


def archive_shared(ds: str, task: str, side: str):
    d = os.path.join(CACHE_DIR, ds, "shared")
    if not os.path.isdir(d):
        return
    files = sorted(glob.glob(os.path.join(d, f"{task}_{side}_v*.pkl")))
    if not files:
        return
    target = os.path.join(d, f"{task}_{side}.pkl")
    if os.path.exists(target):
        return
    shutil.copy2(files[-1], target)
    print(f"[{ds}] shared: {os.path.basename(files[-1])} -> {task}_{side}.pkl")


def archive_method_files(ds: str):
    """Strip version suffixes from ranking/selection/fsacc: group by (stem), use the highest
    version to overwrite the version-free file; move older versions to temp/_obsolete_cache backup."""
    import shutil
    for sub in ("ranking", "selection", "fsacc"):
        d = os.path.join(CACHE_DIR, ds, sub)
        if not os.path.isdir(d):
            continue
        groups = {}
        for p in glob.glob(os.path.join(d, "*.npy")):
            base = os.path.basename(p)
            m = re.match(r"^(?P<stem>.+)_v(?P<ver>\d+)\.npy$", base)
            if m:
                groups.setdefault(m.group("stem"), []).append((int(m.group("ver")), p))
            else:
                groups.setdefault(base[:-4], []).append((-1, p))
        for stem, items in groups.items():
            items.sort()
            best = items[-1]
            target = os.path.join(d, stem + ".npy")
            if best[1] != target:
                shutil.copy2(best[1], target)
                print(f"[{ds}] {sub}: {os.path.basename(best[1])} -> {stem}.npy")
            for ver, p in items:
                if p == best[1] or p == target:
                    continue
                rel = os.path.relpath(p, os.path.join(CACHE_DIR, ds))
                bak = os.path.join(CACHE_DIR, "..", "temp", "_obsolete_cache",
                                   ds, sub)
                os.makedirs(bak, exist_ok=True)
                shutil.move(p, os.path.join(bak, os.path.basename(p)))
                print(f"[{ds}] {sub}: {os.path.basename(p)} -> temp/_obsolete_cache/{ds}/{sub}")


def archive_metrics(ds: str, task: str, side: str):
    d = os.path.join(CACHE_DIR, ds, "metrics")
    if not os.path.isdir(d):
        return 0, []
    new_fsf = NEW_FSF[task]
    new_set = set(new_fsf)
    old_fsf = _old_fsf(ds, task, side, n_cols=29 if task != "clustering" else 16, ver=5)
    # c4_v6 (new FSF order) first, then c3_v5 (old FSF order)
    files = sorted(glob.glob(os.path.join(d, "*_c*.npy")))
    files = sorted(files, key=lambda p: ("_c4_v6" in p, "_c3_v5" in p), reverse=True)
    written, skipped, missing = 0, 0, []
    for p in files:
        m = METRIC_RE.match(os.path.basename(p))
        if not m:
            continue
        task_f, k, q, seed, crit, ver = (m.group("task"), int(m.group("k")),
                                         int(m.group("q")), int(m.group("seed")),
                                         int(m.group("crit")), int(m.group("ver")))
        if task_f != task:
            continue
        col_names = new_fsf if crit >= 4 else (old_fsf if old_fsf else new_fsf)
        if len(col_names) != np.load(p, allow_pickle=True).shape[1]:
            print(f"  !! [{ds}] {os.path.basename(p)}: {np.load(p, allow_pickle=True).shape[1]} cols vs {len(col_names)} names, skipped")
            continue
        mat = np.load(p, allow_pickle=True)
        for ci_, mid in enumerate(col_names):
            if mid not in new_set:
                continue
            ph = _ph_of(mid)
            target = os.path.join(
                d, f"metric_{mid}_{ph}_{task}_k{k}_q{q}_s{seed}.npy")
            if os.path.exists(target):
                skipped += 1
                continue
            np.save(target, mat[:, ci_].astype(float))
            written += 1
    # Count method columns missing (at every level) from the new FSF of the current task
    present = set()
    for p in glob.glob(os.path.join(d, "metric_*_k*.npy")):
        m = re.match(r"^metric_(?P<mid>.+?)_[0-9a-f]{10}_\w+_k\d+_q\d+_s\d+\.npy$",
                     os.path.basename(p))
        if m:
            present.add(m.group("mid"))
    missing = [mid for mid in new_fsf if mid not in present]
    return written, missing


def main():
    only = sys.argv[1:] or None
    ds_dirs = sorted(glob.glob(os.path.join(CACHE_DIR, "*")))
    for ds_dir in ds_dirs:
        ds = os.path.basename(ds_dir)
        if not os.path.isdir(ds_dir):
            continue
        if only and ds not in only:
            continue
        task = task_of(ds)
        if task is None:
            print(f"[{ds}] unknown task, skipped")
            continue
        side = "test" if task != "clustering" else "full"
        archive_shared(ds, task, side)
        archive_method_files(ds)
        written, missing = archive_metrics(ds, task, side)
        print(f"[{ds}] metrics: split={written}, missing={missing}")


if __name__ == "__main__":
    main()
