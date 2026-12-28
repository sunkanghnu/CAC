"""Re-fit the random-subset clustering baselines and store the partitions.

Why this exists
---------------
The existing cache keeps only each subset's clustering accuracy
(`cache/<ds>/baseline/*.npy`), not the partition.  ARI and NMI cannot be
recovered from accuracy, so every random subset must be clustered once more and
its labels written out.  Only the baseline grid is redone: 6 datasets x 9 k
x 5 models x 200 subsets ~ 54k fits, i.e. 1/80 of the full criterion grid.

Layout
------
    cache/<dataset>/rawclust/<task>_k<k>_q<q>_s<seed>_<mh>_<model>.npz
        labels (q, n) int16, acc (q,) float64, plus q/k/model/model_hash/task
    cache/<dataset>/rawclust/_meta.npz
        y, multi (once per dataset)

Safety
------
Each cell is verified before it is written: the recomputed accuracy must equal
the published baseline array to 1e-12.  A mismatch raises and leaves no file,
so a stale or divergent cache cannot silently propagate into CAC.

Parallelism
-----------
Cells are split into blocks of `--block` subsets and blocks are dispatched to
the worker pool, so a single expensive cell (e.g. SPC with k=84 on n=6819) does
not pin one core while the rest idle.

Usage
-----
    python dump_partitions.py --datasets parkinsons --ks 3 --jobs 5 --block 50
    python dump_partitions.py --jobs 18
    python dump_partitions.py --verify-only
"""
from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# Locate experiment/ after moving this package to experiment/supplementary/.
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
if EXP_DIR not in sys.path:
    sys.path.insert(0, EXP_DIR)


os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from joblib import Parallel, delayed
from sklearn.base import clone

from fseval.cache import Cache
from fseval.config import Config
from fseval.logging_utils import setup_logging, get_logger
from fseval.pipeline import DatasetExperiment, _cluster_labels_to_acc

log = get_logger()

CLUSTERING = ["bankruptcy", "obesity", "parkinsons", "ionosphere", "yeast", "coil20"]
TOL = 1e-12


def rawclust_path(cache: Cache, task: str, k: int, q: int, seed: int,
                  mh: str, model: str) -> str:
    return os.path.join(cache.root, "rawclust",
                        f"{task}_k{k}_q{q}_s{seed}_{mh}_{model}.npz")


def meta_path(cache: Cache) -> str:
    return os.path.join(cache.root, "rawclust", "_meta.npz")


def _run_block(X, y, multi, subsets, lo, hi, model):
    """Fit one model on subsets[lo:hi]; return labels (hi-lo, n) and accuracies."""
    m = hi - lo
    labels = np.empty((m, X.shape[0]), dtype=np.int16)
    accs = np.empty(m, dtype=np.float64)
    for j, i in enumerate(range(lo, hi)):
        Xs = X[:, subsets[i]]
        lab = np.asarray(clone(model).fit_predict(Xs))
        labels[j] = lab.astype(np.int16, copy=False)
        accs[j] = _cluster_labels_to_acc(lab, y, multi, Xs)
    return labels, accs


def dump_dataset(cfg, name, ks=None, jobs=1, force=False, verify_only=False,
                 block=25):
    exp = DatasetExperiment(cfg, name, force=False)
    exp.prepare()
    if exp.task != "clustering":
        raise RuntimeError("%s is task=%s, not clustering" % (name, exp.task))
    exp.build_models()
    ds = exp.ds
    seed = int(cfg.experiment["random"]["seed"])
    X = np.asarray(getattr(ds, "X_scaled", ds.X), dtype=np.float64)
    y = np.asarray(ds.y)
    multi = ds.multi_lbl_true
    model_items = exp._model_items()
    mhs = exp._model_hashes()
    ks = [int(k) for k in (ks or exp._num_sets())]

    out_dir = os.path.join(exp.cache.root, "rawclust")
    os.makedirs(out_dir, exist_ok=True)
    if not verify_only:
        np.savez_compressed(meta_path(exp.cache), y=y,
                            multi=np.asarray(multi) if multi is not None else np.zeros(0))
        log.info("[%s] meta written (n=%d, multi=%s)", name, len(y),
                 "yes" if multi is not None else "no")

    # ---- enumerate cells that still need work -------------------------------
    cells = []
    for k in ks:
        q = exp._q_eff(k)
        subsets = exp.cache.load_npy(exp.cache.subsets_path(exp.task, k, q, seed))
        if subsets is None:
            raise RuntimeError("[%s] missing subsets k=%d" % (name, k))
        if len(subsets) != q:
            raise RuntimeError("[%s] subsets k=%d: %d != q %d" % (name, k, len(subsets), q))
        for mname, model in model_items:
            path = rawclust_path(exp.cache, exp.task, k, q, seed, mhs[mname], mname)
            base = np.asarray(exp.cache.load_npy(
                exp.cache.baseline_model_path(exp.task, k, q, seed, mhs[mname], mname)),
                dtype=float).reshape(-1)
            if os.path.exists(path) and not force:
                z = np.load(path, allow_pickle=False)
                d = float(np.max(np.abs(z["acc"] - base))) if len(base) else np.inf
                if d <= TOL:
                    continue
                log.warning("[%s] %s k=%d: cached acc differs (%.2e), recomputing",
                            name, mname, k, d)
            cells.append({"k": k, "q": q, "model": model, "name": mname,
                          "path": path, "base": base, "subsets": subsets})

    if not cells:
        log.info("[%s] nothing to do: all cells already verified", name)
        return 0

    if verify_only:
        bad = []
        for c in cells:
            if not os.path.exists(c["path"]):
                bad.append((c["k"], c["name"], "missing"))
                continue
            z = np.load(c["path"], allow_pickle=False)
            d = float(np.max(np.abs(z["acc"] - c["base"])))
            if d > TOL:
                bad.append((c["k"], c["name"], "%.2e" % d))
        ok = sum(1 for c in cells if os.path.exists(c["path"])) - len(bad)
        log.info("[%s] verify-only: %d cells ok, %d bad", name, ok, len(bad))
        if bad:
            for row in bad[:20]:
                log.error("[%s] bad cell %s", name, row)
            raise RuntimeError("%s: %d bad cells" % (name, len(bad)))
        return 0

    # ---- block-scheduled parallel refit -------------------------------------
    tasks = []
    for ci, c in enumerate(cells):
        q = c["q"]
        for lo in range(0, q, block):
            tasks.append((ci, lo, min(lo + block, q)))
    # block-major order: every cell's first block is issued before any second
    # block, so cheap cells finish early and the tail stays balanced.
    tasks.sort(key=lambda t: (t[1], t[0]))

    t0 = time.time()
    log.info("[%s] %d cells -> %d blocks of %d, %d workers",
             name, len(cells), len(tasks), block, jobs)

    def _one(ci, lo, hi):
        c = cells[ci]
        return ci, lo, _run_block(X, y, multi, c["subsets"], lo, hi, c["model"])

    labels = {ci: np.empty((cells[ci]["q"], X.shape[0]), dtype=np.int16) for ci in range(len(cells))}
    accs = {ci: np.empty(cells[ci]["q"], dtype=np.float64) for ci in range(len(cells))}
    done = 0
    for ci, lo, (lb, ac) in Parallel(n_jobs=jobs, backend="loky", verbose=5,
                                    return_as="generator")(delayed(_one)(*t) for t in tasks):
        labels[ci][lo:lo + len(lb)] = lb
        accs[ci][lo:lo + len(ac)] = ac
        done += 1
        if done % 25 == 0 or done == len(tasks):
            log.info("[%s] blocks %d/%d elapsed %.1f min", name, done, len(tasks),
                     (time.time() - t0) / 60.0)

    written = 0
    for ci, c in enumerate(cells):
        d = float(np.max(np.abs(accs[ci] - c["base"])))
        if d > TOL:
            raise RuntimeError("[%s] %s k=%d acc mismatch %.2e: cache stale, stop"
                               % (name, c["name"], c["k"], d))
        lab = labels[ci]
        if lab.shape != (c["q"], len(y)):
            raise RuntimeError("[%s] %s k=%d shape %s" % (name, c["name"], c["k"], lab.shape))
        np.savez_compressed(c["path"], labels=lab, acc=accs[ci],
                            q=c["q"], k=c["k"], model=np.asarray(c["name"]),
                            model_hash=np.asarray(mhs[c["name"]]),
                            task=np.asarray(exp.task))
        written += 1
        log.info("[%s] %s k=%d: %d partitions -> %s", name, c["name"], c["k"], c["q"],
                 os.path.relpath(c["path"], exp.cache.root))
    log.info("[%s] done: %d written, %.1fs", name, written, time.time() - t0)
    return written


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--ks", nargs="*", type=int, default=None)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--block", type=int, default=25)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args(argv)

    setup_logging()
    cfg = Config()
    names = args.datasets or CLUSTERING
    total = 0
    for name in names:
        total += dump_dataset(cfg, name, ks=args.ks, jobs=args.jobs,
                              force=args.force, verify_only=args.verify_only,
                              block=args.block)
    print("[all done] cells written: %d" % total)
    return 0


if __name__ == "__main__":
    sys.exit(main())
