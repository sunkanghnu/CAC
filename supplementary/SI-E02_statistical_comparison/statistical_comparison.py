# -*- coding: utf-8 -*-
"""S1: Friedman + Nemenyi statistics of method-level CAC, with saved intermediates.

Reads the production CAC summaries through the final_assets prep layer (so the
numbers match Fig. 2 and Extended Data Table 1-3), then writes everything to
experiment/results/supplementary_analysis/:

    s1_cac_cells.csv      method x dataset CAC cells that entered the test
    s1_ranks.csv          mean rank per method per task (+ group, n_datasets)
    s1_friedman.csv       chi2, F, p, df, CD, resolvable-pair counts
    s1_pairs.csv          every method pair: |drank|, CD, verdict

Usage: python analysis/statistical_comparison.py
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, studentized_range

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
EXP = PROJECT_ROOT
FA = os.path.join(EXP, "paper", "final_assets")
sys.path.insert(0, FA)
import style as S            # noqa: E402
import prep as P             # noqa: E402

OUT = os.path.join(HERE, "results")
os.makedirs(OUT, exist_ok=True)


def write(df, name):
    p = os.path.join(OUT, name)
    df.to_csv(p, index=False, encoding="utf-8-sig")
    print("  -> %s (%d rows)" % (name, len(df)))
    return p


def main():
    cells, rank_rows, fried, pairs = [], [], [], []
    for task in S.TASKS:
        dss = [d for d in S.DATASETS[task] if not d.startswith("syn")]
        mat = P.cac_matrix(task, datasets=dss).set_index("method")
        mat = mat.dropna(axis=1, how="all")
        mat = mat.dropna(axis=0, how="all")
        n_ds = mat.shape[1]
        for m in mat.index:
            for ds in mat.columns:
                cells.append(dict(task=task, method=m, dataset=ds,
                                  cac=float(mat.loc[m, ds])))
        # average ranks within each dataset (1 = highest CAC)
        rk = mat.rank(axis=0, ascending=False, method="average")
        mean_rank = rk.mean(axis=1)
        chi2, p = friedmanchisquare(*[mat.loc[m].to_numpy() for m in mat.index])
        k = mat.shape[0]
        # Nemenyi critical difference, infinite df studentized range
        q = studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2.0)
        cd = float(q * np.sqrt(k * (k + 1) / (6.0 * n_ds)))
        order = mean_rank.sort_values()
        for m, r in mean_rank.items():
            rank_rows.append(dict(task=task, method=m, mean_rank=float(r),
                                  rank_position=int(list(order.index).index(m) + 1),
                                  n_datasets=n_ds, n_methods=k, cd=cd))
        for i, a in enumerate(order.index):
            for b in list(order.index)[i + 1:]:
                d = float(abs(mean_rank[a] - mean_rank[b]))
                pairs.append(dict(task=task, method_a=a, method_b=b,
                                  drank=d, cd=cd, resolvable=bool(d > cd)))
        fried.append(dict(task=task, n_datasets=n_ds, n_methods=k,
                          friedman_chi2=float(chi2), friedman_p=float(p),
                          cd=cd,
                          resolvable_pairs=int(sum(1 for x in pairs
                                                   if x["task"] == task
                                                   and x["resolvable"])),
                          total_pairs=int(k * (k - 1) / 2)))
    cells = pd.DataFrame(cells)
    ranks = pd.DataFrame(rank_rows)
    fr = pd.DataFrame(fried)
    pr = pd.DataFrame(pairs)
    write(cells, "s1_cac_cells.csv")
    write(ranks, "s1_ranks.csv")
    write(fr, "s1_friedman.csv")
    write(pr, "s1_pairs.csv")
    print(fr.to_string(index=False))
    # cross-check against the legacy table when it is present
    old_path = os.path.join(FA, "tables", "si-table10.csv")
    if os.path.isfile(old_path):
        old = pd.read_csv(old_path, encoding="utf-8-sig")
        chk = fr.merge(old[["task", "friedman_chi2", "CD"]], on="task",
                       suffixes=("_new", "_old"))
        chk["d_chi2"] = (chk.friedman_chi2_new - chk.friedman_chi2_old).abs()
        chk["d_cd"] = (chk.cd - chk.CD).abs()
        print("\ncross-check vs si-table10:")
        print(chk[["task", "friedman_chi2_new", "friedman_chi2_old", "d_chi2",
                   "cd", "CD", "d_cd"]].round(4).to_string(index=False))
    else:
        print("\nlegacy si-table10.csv not present; skipped cross-check")


if __name__ == "__main__":
    main()
