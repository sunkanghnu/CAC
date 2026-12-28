# -*- coding: utf-8 -*-
"""rebuild the ARI / NMI objective vectors from dumped partitions.

The manuscript's clustering CAC is computed against three objectives: ACC, ARI
and NMI.  ACC is already stored as a baseline vector; ARI and NMI are derived
here from `rawclust/*.npz`, using exactly the definitions of the published
pipeline (`adjusted_rand_score`, `normalized_mutual_info_score` with
`average_method="arithmetic"`), so that the rebuilt vectors reproduce the
published CAC values bit-for-bit.

Output: out/objvec/<dataset>__<metric>_k<k>_<model>.npy  (one length-200 vector
per cell) and out/cluster_objvec_check.csv.
"""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

import null_band_lib as C

OBJECTIVES = ("ari", "nmi")


def _cells(name, tag):
    """(k, model, path) for each dumped partition set of a dataset."""
    pat = os.path.join(C.CACHE, tag, "rawclust", "clustering_k*_q200_s42_*.npz")
    out = []
    for p in sorted(glob.glob(pat)):
        base = os.path.basename(p)[:-4]
        if "_meta" in base:
            continue
        parts = base.split("_")
        if len(parts) < 6:            # clustering_k<k>_q200_s42_<mh>_<model>
            continue
        out.append((int(parts[1][1:]), "_".join(parts[5:]), p))
    return out


def _one(name, tag, k, model, path, y):
    with np.load(path, allow_pickle=True) as z:
        labels = z["labels"]
        acc = z["acc"].astype(float)
    ari = np.array([adjusted_rand_score(y, lab) for lab in labels], dtype=float)
    nmi = np.array([normalized_mutual_info_score(y, lab, average_method="arithmetic")
                    for lab in labels], dtype=float)
    d = os.path.join(C.OUT, "objvec")
    os.makedirs(d, exist_ok=True)
    stem = "%s__%%s_k%d_%s.npy" % (name, k, model)
    np.save(os.path.join(d, stem % "ari"), ari)
    np.save(os.path.join(d, stem % "nmi"), nmi)
    return dict(dataset=name, k=k, model=model, q=int(labels.shape[0]),
                n=int(labels.shape[1]),
                acc_from_npz=acc, ari=ari, nmi=nmi)


def run():
    cfg = C.config()
    os.makedirs(C.OUT, exist_ok=True)
    reg = C.registry()
    jobs = int(cfg["jobs"])

    tasks = []
    for name, info in reg.items():
        if info["task"] != "clustering":
            continue
        tag = info["tag"]
        meta = os.path.join(C.CACHE, tag, "rawclust", "_meta.npz")
        with np.load(meta, allow_pickle=True) as m:
            y = m["y"].astype(int)
            multi = np.asarray(m["multi"]).reshape(-1)
        if multi.size:                       # multilabel benchmark: ACC only
            print("[skip ARI/NMI] %s (multilabel)" % name)
            continue
        for k, model, path in _cells(name, tag):
            tasks.append((name, tag, k, model, path, y))

    res = Parallel(n_jobs=jobs, verbose=5)(
        delayed(_one)(*t) for t in tasks)

    rows = []
    for r in res:
        base = C.baseline_files(reg[r["dataset"]]["tag"], "clustering",
                                cfg["q"]).get((r["k"], r["model"]))
        acc_ref = C.load_vector(base, cfg["q"]) if base else None
        rows.append(dict(
            dataset=r["dataset"], k=r["k"], model=r["model"],
            q=r["q"], n=r["n"],
            acc_match=int(np.allclose(r["acc_from_npz"], acc_ref, atol=0, rtol=0))
            if acc_ref is not None else -1,
            acc_unique=len(np.unique(r["acc_from_npz"])),
            ari_unique=len(np.unique(r["ari"])),
            nmi_unique=len(np.unique(r["nmi"])),
        ))
    df = pd.DataFrame(rows).sort_values(["dataset", "k", "model"])
    df.to_csv(os.path.join(C.OUT, "cluster_objvec_check.csv"), index=False,
              encoding="utf-8-sig")
    print(df.groupby("dataset").agg(
        cells=("k", "size"), acc_match=("acc_match", "min"),
        acc_unique_min=("acc_unique", "min"),
        ari_unique_median=("ari_unique", "median"),
        nmi_unique_median=("nmi_unique", "median")).to_string())
    return df


if __name__ == "__main__":
    run()
