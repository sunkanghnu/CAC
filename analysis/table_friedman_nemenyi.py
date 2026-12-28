# -*- coding: utf-8 -*-
"""analysis/table_friedman_nemenyi.py: supplementary T7 Friedman + Nemenyi table (fsr50 PRIMARY).

Observation: per dataset, per method = mean CAC over the first five FSR levels and downstream models
(mean of summary_ci.CACsp_mean). Blocks = real datasets; treatments = methods; same scope as paper Experiment 1.
Output: paper/supplementary/supplementary_table_T7_friedman_nemenyi.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, chi2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fseval.config import Config  # noqa: E402
from plot_style import SUPER_CLS, SUPER_REG  # noqa: E402
from common import k_levels  # noqa: E402

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
PAPER_SUPP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "paper", "supplementary")

# Demsar (2006) studentized range q_alpha(0.05), common range k=2..50
_Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949,
        8: 3.031, 9: 3.102, 10: 3.164, 11: 3.219, 12: 3.268, 13: 3.313,
        14: 3.354, 15: 3.391, 16: 3.426, 17: 3.458, 18: 3.489, 19: 3.517,
        20: 3.544, 21: 3.569, 22: 3.593, 23: 3.615, 24: 3.637, 25: 3.657,
        26: 3.678, 27: 3.696, 28: 3.714, 29: 3.732, 30: 3.749, 31: 3.765,
        32: 3.780, 33: 3.795, 34: 3.810, 35: 3.824, 36: 3.837, 37: 3.850,
        38: 3.863, 39: 3.876, 40: 3.888, 45: 3.933, 50: 3.976}

SUP = {"classification": SUPER_CLS, "regression": SUPER_REG,
       "clustering": set()}


def q_student(k):
    ks = sorted(_Q05)
    if k in _Q05:
        return _Q05[k]
    # linear interpolation
    lo = max(x for x in ks if x < k)
    hi = min(x for x in ks if x > k)
    return _Q05[lo] + (_Q05[hi] - _Q05[lo]) * (k - lo) / (hi - lo)


def main():
    cfg = Config()
    out = []
    for task in ("classification", "regression", "clustering"):
        dss = [d for d in cfg.dataset_names
               if not d.startswith(("synthetic", "syn_")) and cfg.dataset(d)["task"] == task]
        # dataset x method matrix
        mats = {}
        for ds in dss:
            sm = pd.read_csv(os.path.join(RES, ds, "summary_{}_cac.csv".format(ds)))
            ks = k_levels(ds, task)                # PRIMARY FSR<=50% (high-dim = low-k grid v2)
            sm = sm[sm["k"].isin(ks)]
            vals = sm.groupby("metric")["CACsp_mean"].mean()
            mats[ds] = vals
        dfm = pd.DataFrame(mats).T                       # rows = datasets, cols = methods
        dfm = dfm.dropna(axis=1, how="all")
        # keep only methods present in all datasets (balanced Friedman blocks)
        dfm = dfm.dropna(axis=1, how="any")
        k = dfm.shape[1]
        n = dfm.shape[0]
        # Friedman (scipy treats columns as treatments; returns chi-square statistic)
        chi2v, p = friedmanchisquare(*[dfm[c].values for c in dfm.columns])
        # Iman-Davenport F = (N-1)*chi2 / (N*(k-1) - chi2)，df1=k-1, df2=(N-1)(k-1)
        f_id = (n - 1) * chi2v / (n * (k - 1) - chi2v)
        # Nemenyi CD
        cd = q_student(k) * np.sqrt(k * (k + 1) / (12.0 * n))
        # mean ranks
        ranks = dfm.rank(axis=1, method="average").mean(axis=0)
        # stratify significant pairs
        sig_total = 0
        cnt = {"sup_uns": [0, 0], "sup_sup": [0, 0], "uns_uns": [0, 0]}
        sup_set = SUP[task]
        cols = list(dfm.columns)
        for i in range(k):
            for j in range(i + 1, k):
                if abs(ranks[cols[i]] - ranks[cols[j]]) > cd:
                    sig_total += 1
                    si = cols[i] in sup_set
                    sj = cols[j] in sup_set
                    key = ("sup_uns" if si != sj else ("sup_sup" if si else "uns_uns"))
                    cnt[key][0] += 1
                si = cols[i] in sup_set
                sj = cols[j] in sup_set
                key = ("sup_uns" if si != sj else ("sup_sup" if si else "uns_uns"))
                cnt[key][1] += 1
        out.append({"task": task, "n_datasets": n, "n_methods": k,
                    "friedman_chi2": float(chi2v),
                    "friedman_F": float(f_id), "friedman_p": float(p),
                    "df1": k - 1, "df2": (n - 1) * (k - 1),
                    "CD": float(cd),
                    "sig_pairs_total": sig_total, "total_pairs": k * (k - 1) // 2,
                    "sig_sup_uns": cnt["sup_uns"][0], "pairs_sup_uns": cnt["sup_uns"][1],
                    "sig_sup_sup": cnt["sup_sup"][0], "pairs_sup_sup": cnt["sup_sup"][1],
                    "sig_uns_uns": cnt["uns_uns"][0], "pairs_uns_uns": cnt["uns_uns"][1]})
        print("{}: n_ds={} k={} chi2={:.2f} F_im={:.2f} p={:.2e} CD={:.2f} sig {}/{}".format(
            task, n, k, chi2v, f_id, p, cd, sig_total, k * (k - 1) // 2))
    pd.DataFrame(out).to_csv(
        os.path.join(PAPER_SUPP, "supplementary_table_T7_friedman_nemenyi.csv"),
        index=False, encoding="utf-8")
    print("T7 saved")


if __name__ == "__main__":
    main()
