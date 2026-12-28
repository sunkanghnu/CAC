"""Re-key cached method artifacts after a cache-key scheme or version bump.

The cache key of a method artifact used to embed a digest of the method source;
edit one comment and every cached number is invalid.  Keys now embed a manual
version token (``fseval.method_versions``) instead, so a change in key scheme -
or a version bump for a method whose numbers did not change - only needs a
*rename* of the existing files, never a recompute.

The tool reads the hash currently embedded in each file name and rewrites it
with the key the code produces now.  File contents are never touched.

Safety rules
------------
* A ``(dataset, method, family)`` group is only renamed when all its files
  carry the same hash; several hashes mean several code generations and the
  group is reported instead of guessed.
* ``--hold dataset:method:side`` leaves a group alone because that method's
  numbers really changed there and the artifacts must be recomputed.

Usage
-----
    python -m fseval.rekey_versions --dry-run
    python -m fseval.rekey_versions --apply
    python -m fseval.rekey_versions --dry-run --datasets heart_disease sonar
    python -m fseval.rekey_versions --apply --hold newsgroups20_tfidf:mdcm:crit
"""
from __future__ import annotations

import argparse
import glob
import os
import pickle
import re
import sys
from types import SimpleNamespace

from .config import Config

# cache subdirectory -> side of the key it uses
FAMILIES = (("metrics", "crit"), ("ranking", "select"), ("selection", "select"),
            ("fsacc", "select"), ("fsraw", "select"))

_HEX10 = re.compile(r"^[0-9a-f]{10}$")


def _feature_count(pipe) -> int:
    """Recover p from a cached shared component (avoids loading the dataset)."""
    root = pipe.cache.root
    for f in sorted(glob.glob(os.path.join(root, "shared", "components", "*.pkl"))):
        try:
            obj = pickle.load(open(f, "rb"))
        except Exception:
            continue
        if isinstance(obj, dict):
            lens = {int(v.shape[0]) for v in obj.values()
                    if hasattr(v, "shape") and getattr(v, "ndim", None) == 1}
            if len(lens) == 1:
                return lens.pop()
    return None


def _hash_of(fname: str, mid: str, family: str) -> str:
    prefix = ("metric_" if family == "metrics" else "") + mid + "_"
    if not fname.startswith(prefix):
        return None
    rest = fname[len(prefix):]
    cand = rest[:10]
    if len(rest) > 10 and rest[10] not in "_.":
        return None
    return cand if _HEX10.match(cand) else None


def run(datasets=None, holds=(), apply=False, verbose=True):
    from .pipeline import DatasetExperiment
    cfg = Config()
    names = datasets or list(cfg.datasets.keys())
    totals = {"rename": 0, "already": 0, "held": 0, "anomaly": 0}
    for name in names:
        pipe = DatasetExperiment(cfg, name)
        root = pipe.cache.root
        if not os.path.isdir(root):
            if verbose:
                print("%-24s no cache dir" % name)
            continue
        p = _feature_count(pipe)
        if p is None:
            pipe.prepare()
            p = int(pipe.ds.n_features)
            if verbose:
                print("%-24s p=%d (from dataset load)" % (name, p))
        pipe.ds = SimpleNamespace(n_features=int(p))
        new = {}
        for mid in cfg.methods.keys():
            new[mid] = {part: pipe._param_hash_for(mid, part) for part in ("crit", "select")}
        n_ren = n_alr = n_hold = n_ano = 0
        for mid in cfg.methods.keys():
            for family, side in FAMILIES:
                if "%s:%s:%s" % (name, mid, side) in holds:
                    n_hold += 1
                    continue
                d = os.path.join(root, family)
                if not os.path.isdir(d):
                    continue
                groups = {}
                for f in os.listdir(d):
                    h = _hash_of(f, mid, family)
                    if h is None:
                        continue
                    groups.setdefault(h, []).append(f)
                if not groups:
                    continue
                target = new[mid][side]
                if len(groups) > 1:
                    n_ano += len(groups)
                    if verbose:
                        print("  ANOMALY %-24s %-8s %-14s hashes %s"
                              % (name, family, mid, ",".join(sorted(groups))))
                    continue
                h, files = next(iter(groups.items()))
                if h == target:
                    n_alr += len(files)
                    continue
                n_ren += len(files)
                if apply:
                    for f in files:
                        src = os.path.join(d, f)
                        dst = os.path.join(d, f.replace("_%s" % h, "_%s" % target, 1))
                        if os.path.exists(dst):
                            raise RuntimeError("target exists: %s" % dst)
                        os.rename(src, dst)
        totals["rename"] += n_ren
        totals["already"] += n_alr
        totals["held"] += n_hold
        totals["anomaly"] += n_ano
        if verbose:
            print("%-24s p=%-7d rename %-5d already %-5d held %-3d anomaly %d"
                  % (name, p, n_ren, n_alr, n_hold, n_ano))
    if verbose:
        print("TOTAL: rename %d, already-current %d, held groups %d, anomalous groups %d"
              % (totals["rename"], totals["already"], totals["held"], totals["anomaly"]))
    return totals


def main(argv=None):
    ap = argparse.ArgumentParser(description="rekey method caches onto the current version tokens")
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--hold", nargs="*", default=[], help="dataset:method:side to leave alone")
    mx = ap.add_mutually_exclusive_group()
    mx.add_argument("--apply", action="store_true")
    mx.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    run(args.datasets, set(args.hold), apply=bool(args.apply))


if __name__ == "__main__":
    main()
