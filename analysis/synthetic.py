# -*- coding: utf-8 -*-
"""analysis/synthetic.py: synthetic-data statistics (fig6 / supplementary T8).

Feature Recall (FR): label information carried by the feature subset S_k selected at FSR level k, as a
fraction of total feature information, from the generator's continuous association weights w:
    FR_k = sum_{f in S_k} w_f / sum_f w_f
(w: info-cluster core/satellite weighted by strength; weak features small weight; anomaly and pure-noise
features w=0. FR grows with FSR; PRIMARY averages the first five levels <=50%.)
Also reports Mean CAC (mean CACsp_mean over the first five levels) and the supervised flag.

Subset source: ranking-type criteria use ranking[:k]; search-type criteria use the per-level selection
cache directly (no proxy ranking).

Output: results/synthetic_fr.csv (method, task, FR, mean_cac, supervised).
Scope: PRIMARY FSR<=50% (first 5 levels).
One CSV per function: build_synthetic_fr().
"""
import os
import re
import glob
import numpy as np
import pandas as pd
from common import (cache_dir, RES, CACHE, DATA, PRIMARY_CAP, ID2DISP, SUPER_CLS,                     SUPER_REG, write_table)
from fseval.stats import FSF_ORDER_CLASSIFICATION, FSF_ORDER_REGRESSION

# Current synthetic data (p=100, n=500, seed=43; 5% relative signal noise on regression y, label flipping on classification y)
SYN_DS = {"classification": "syn_cls",
          "regression": "syn_reg"}


def _match_id(base):
    """Filename (strip .npy) -> method id (ID2DISP key), tolerant of underscore-containing ids."""
    return next((key for key in ID2DISP
                 if base == key or base.startswith(key + "_")), None)


def build_synthetic_fr():
    """Write results/synthetic_fr.csv; return the same DataFrame."""
    out = []
    for task, ds in SYN_DS.items():
        d = np.load(os.path.join(DATA, ds, "data.npz"), allow_pickle=True)
        w = np.asarray(d["w"]).astype(float)
        total_w = float(w.sum())
        fsf = FSF_ORDER_CLASSIFICATION if task == "classification" else FSF_ORDER_REGRESSION
        sup_set = SUPER_CLS if task == "classification" else SUPER_REG
        sm = pd.read_csv(os.path.join(RES, ds, "summary_{}_cac.csv".format(ds)))
        ks = sorted(sm["k"].unique())[:PRIMARY_CAP]
        sm = sm[sm["k"].isin(ks)]
        k_use = sorted(sm["k"].unique())
        cac = sm.groupby("metric")["CACsp_mean"].mean()

        # method set = ranking (ranking-type) U selection (search-type)
        methods = {}
        for f in glob.glob(os.path.join(cache_dir(ds), "ranking", "*.npy")):
            mid = _match_id(os.path.basename(f)[:-4])
            if mid and mid in fsf and mid not in methods:
                methods[mid] = {"rank": np.load(f).astype(int), "sel": None}
        for f in glob.glob(os.path.join(cache_dir(ds), "selection", "*.npy")):
            base = os.path.basename(f)[:-4]
            mid = _match_id(base)
            if mid and mid in fsf:
                m = re.search(r"_k(\d+)$", base)
                if not m:
                    continue
                if mid not in methods:
                    methods[mid] = {"rank": None, "sel": {}}
                methods[mid]["sel"][int(m.group(1))] = np.load(f).astype(int)

        for mid, info in methods.items():
            disp = ID2DISP.get(mid, mid)
            # Unify 30 methods: ReliefF uses ReliefF for classification and RReliefF for regression,
            # method name unified to ReliefF (RReliefF data folded into this row).
            disp_out = "ReliefF" if (task == "regression" and mid == "rrelieff") else disp
            fr_vals = []
            for k in k_use:
                if info["rank"] is not None:
                    S = info["rank"][:k]
                else:
                    S = info["sel"].get(k)
                if S is None or len(S) == 0:
                    continue
                fr_vals.append(float(w[np.asarray(S).astype(int)].sum()) / total_w)
            if not fr_vals:
                continue
            out.append({"task": task, "method": disp_out, "FR": float(np.mean(fr_vals)),
                        "mean_cac": float(cac.get(disp, np.nan)),
                        "supervised": int(disp in sup_set)})
    df = pd.DataFrame(out)
    write_table(df, "synthetic_fr.csv")
    return df


if __name__ == "__main__":
    df = build_synthetic_fr()
    print("synthetic_fr.csv: {} rows".format(len(df)))
    print(df.groupby("task").size().to_string())
