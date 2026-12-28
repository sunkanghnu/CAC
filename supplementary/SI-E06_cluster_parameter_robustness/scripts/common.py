"""Shared helpers for the clustering parameter robustness supplement.

All writes stay under the experiment package directory. The main experiment
cache and results are located from the project root and opened read-only.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import shutil
import sys
import time

import numpy as np
import pandas as pd


def _find_project_root(start: str) -> str:
    """Locate the directory containing the fseval package."""
    env = os.environ.get("CAC_PROJECT_ROOT")
    starts = []
    if env:
        starts.append(os.path.abspath(env))
    starts.append(os.path.abspath(start))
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
    raise RuntimeError(
        "Cannot locate the fseval package; set CAC_PROJECT_ROOT explicitly."
    )


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXPERIMENT_ROOT = _find_project_root(ROOT)
if EXPERIMENT_ROOT not in sys.path:
    sys.path.insert(0, EXPERIMENT_ROOT)

from fseval.config import Config  # noqa: E402
from fseval.evaluation import compute_cac, cac_long_rows  # noqa: E402
from fseval.methods import build_selectors  # noqa: E402
from fseval.stats import FSF_ORDER_CLUSTERING  # noqa: E402
MAIN_CACHE = os.path.join(EXPERIMENT_ROOT, "cache")
MAIN_RESULTS = os.path.join(EXPERIMENT_ROOT, "results")
SEED = 42
CLUSTERING_DATASETS = ["bankruptcy", "obesity", "parkinsons", "ionosphere", "yeast", "coil20"]
SINGLE_LABEL_DATASETS = ["bankruptcy", "obesity", "parkinsons", "ionosphere", "coil20"]
MODEL_ORDER = ["KMS", "AGC", "SPC", "DBC", "BIR"]
FSR_NOMINAL = [0.1, 0.2, 0.3, 0.4, 0.5]


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def main_cache_dataset_dir(name: str) -> str:
    return os.path.join(MAIN_CACHE, f"{name}__globalstd-v1")


def parse_subset_levels(name: str, limit: int = 5):
    """Return [(k, q), ...] for the first `limit` FSR levels of a clustering dataset."""
    d = os.path.join(main_cache_dataset_dir(name), "subsets")
    rows = []
    for p in glob.glob(os.path.join(d, "clustering_k*_q*_s42.npy")):
        base = os.path.basename(p)
        # clustering_k10_q200_s42.npy
        parts = base[:-4].split("_")
        k = int(parts[1][1:])
        q = int(parts[2][1:])
        rows.append((k, q))
    rows.sort()
    if len(rows) < limit:
        raise RuntimeError(f"{name}: only {len(rows)} subset levels found")
    return rows[:limit]


def load_main_subsets(name: str, k: int, q: int):
    p = os.path.join(main_cache_dataset_dir(name), "subsets",
                     f"clustering_k{k}_q{q}_s{SEED}.npy")
    if not os.path.exists(p):
        raise FileNotFoundError(p)
    return np.load(p, allow_pickle=False)


def find_main_metric_file(name: str, method_id: str, k: int, q: int):
    d = os.path.join(main_cache_dataset_dir(name), "metrics")
    pat = os.path.join(d, f"metric_{method_id}_*_clustering_k{k}_q{q}_s{SEED}.npy")
    hits = sorted(glob.glob(pat))
    if len(hits) != 1:
        raise RuntimeError(f"{name}/{method_id} k={k}: {len(hits)} main metric files for {pat}")
    return hits[0]


def load_main_metric(name: str, method_id: str, k: int, q: int):
    p = find_main_metric_file(name, method_id, k, q)
    arr = np.asarray(np.load(p, allow_pickle=False), dtype=float).reshape(-1)
    if len(arr) != q:
        raise RuntimeError(f"{name}/{method_id} k={k}: metric len {len(arr)} != q {q}")
    return arr, p


def find_main_rawclust_file(name: str, k: int, q: int, model: str):
    d = os.path.join(main_cache_dataset_dir(name), "rawclust")
    pat = os.path.join(d, f"clustering_k{k}_q{q}_s{SEED}_*_{model}.npz")
    hits = sorted(glob.glob(pat))
    if len(hits) != 1:
        raise RuntimeError(f"{name}/{model} k={k}: {len(hits)} rawclust files for {pat}")
    return hits[0]


def load_main_rawclust(name: str, k: int, q: int, model: str):
    p = find_main_rawclust_file(name, k, q, model)
    z = np.load(p, allow_pickle=False)
    labels = np.asarray(z["labels"])
    acc = np.asarray(z["acc"], dtype=float).reshape(-1)
    if labels.shape[0] != q or acc.shape[0] != q:
        raise RuntimeError(f"{name}/{model} k={k}: rawclust shape mismatch {labels.shape}, {acc.shape}, q={q}")
    return labels, acc, p


def sha256_file(path: str, chunk: int = 1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def copy_rawclust_to_dir(dst_cache_root: str, datasets, levels_by_ds):
    """Copy the used baseline rawclust npz files (labels+acc) into a new cache dir.

    Returns a manifest DataFrame. Existing destination files are kept only if
    their size matches the source.
    """
    rows = []
    dst_data = ensure_dir(os.path.join(dst_cache_root, "baseline_rawclust"))
    for name in datasets:
        for k, q in levels_by_ds[name]:
            for model in MODEL_ORDER:
                src = find_main_rawclust_file(name, k, q, model)
                ddir = ensure_dir(os.path.join(dst_data, name))
                dst = os.path.join(ddir, os.path.basename(src))
                if (not os.path.exists(dst)) or os.path.getsize(dst) != os.path.getsize(src):
                    shutil.copy2(src, dst)
                rows.append({
                    "dataset": name, "k": k, "q": q, "model": model,
                    "source_path": src, "cache_path": dst,
                    "source_sha256": sha256_file(src),
                    "cache_sha256": sha256_file(dst),
                })
    df = pd.DataFrame(rows)
    man = os.path.join(dst_data, "manifest.csv")
    df.to_csv(man, index=False, encoding="utf-8")
    return df


def clustering_method_meta(cfg: Config | None = None):
    """Return ordered method ids, display names and directions for clustering FSFs."""
    cfg = cfg or Config()
    ids = list(FSF_ORDER_CLUSTERING)
    displays = {mid: cfg.methods[mid].get("display", mid) for mid in ids}
    selectors = build_selectors(cfg, "clustering", ids)
    sel_by_id = {s.name: s for s in selectors}
    directions = {mid: (1 if sel_by_id[mid].descending else -1) for mid in ids}
    return ids, displays, directions


def mannifest_path(exp_dir: str, tag: str) -> str:
    return os.path.join(exp_dir, f"main_manifest_{tag}.json")


def build_manifest(paths=()):
    """Path -> [size, mtime_ns] snapshot, used to prove main data are untouched."""
    out = {}
    for root in paths:
        if not os.path.exists(root):
            continue
        for base, dirs, files in os.walk(root):
            dirs.sort()
            files.sort()
            for fn in files:
                p = os.path.join(base, fn)
                try:
                    st = os.stat(p)
                except OSError:
                    continue
                rel = os.path.relpath(p, root)
                out[os.path.join(os.path.basename(root), rel)] = [int(st.st_size), int(st.st_mtime_ns)]
    return out


def write_manifest(path: str, paths=()):
    man = build_manifest(paths)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(man, f, ensure_ascii=False, separators=(",", ":"))
    return len(man)


def check_manifest(path: str, paths=()):
    with open(path, "r", encoding="utf-8") as f:
        before = json.load(f)
    now = build_manifest(paths)
    changed = []
    for k in sorted(set(before) | set(now)):
        if before.get(k) != now.get(k):
            changed.append({"path": k, "before": before.get(k), "after": now.get(k)})
    return changed


def band_139_q(q: int) -> float:
    """Approximate two-sided 95% Spearman null band for q independent pairs."""
    return float(1.96 / np.sqrt(max(int(q) - 1, 1)))


def compute_condition_rows(dataset: str, fsr_idx: int, fsr: float, k_subset: int, q: int,
                           metrics: np.ndarray, ta_by_objective: dict,
                           model_names, method_ids, displays, directions,
                           extra: dict | None = None):
    """Compute CAC rows for one condition.

    metrics: (q, n_methods) in method_ids order.
    ta_by_objective: {objective: (q, n_models)} in model_names order.
    """
    rows = []
    extra = dict(extra or {})
    dirs = [directions[m] for m in method_ids]
    fsf_names = [displays[m] for m in method_ids]
    for objective, ta in ta_by_objective.items():
        ta = np.asarray(ta, dtype=float)
        if ta.ndim == 1:
            ta = ta[:, None]
        with np.errstate(invalid="ignore", divide="ignore"):
            sp, kd, sp_p, kd_p = compute_cac(ta, metrics, dirs)
        base_rows = cac_long_rows(k_subset, model_names, fsf_names, sp, kd, sp_p, kd_p, dirs)
        for r in base_rows:
            r2 = {
                "dataset": dataset,
                "fsr_idx": int(fsr_idx),
                "fsr": float(fsr),
                "k_subset": int(k_subset),
                "q": int(q),
                "objective": objective,
            }
            i_m = fsf_names.index(r["metric"])
            r2["method_id"] = method_ids[i_m]
            r2["method"] = r["metric"]
            r2["direction"] = int(r["direction"])
            r2["model"] = r["model"]
            r2["cac_spearman"] = float(r["cac_spearman"])
            r2["cac_kendall"] = float(r["cac_kendall"])
            r2["spearman_p"] = float(r["spearman_p"])
            r2["kendall_p"] = float(r["kendall_p"])
            r2.update(extra)
            rows.append(r2)
    return rows


def append_or_write_csv(rows, path: str, columns=None):
    df = pd.DataFrame(rows, columns=columns)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8")
    return df


def configure_logging(log_path: str):
    from fseval.logging_utils import setup_logging
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    setup_logging()
    import logging
    root = logging.getLogger()
    # setup_logging already attaches handlers; add a file handler if not present
    for h in root.handlers:
        if isinstance(h, logging.FileHandler) and os.path.abspath(h.baseFilename) == os.path.abspath(log_path):
            return root
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    root.addHandler(fh)
    return root


def stagger(T0):
    return f"{time.time() - T0:.1f}s"