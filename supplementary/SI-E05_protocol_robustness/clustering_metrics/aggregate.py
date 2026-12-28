"""Aggregate the clustering multi-metric unit tables (2026-12-06).

Reads results/clustering_metrics/_unit/*.csv and writes

    all_unit.csv                     every (dataset, k, method, model, metric)
    metric_means_by_dataset.csv      dataset x metric: mean / median / n
    metric_means_by_method.csv       method x metric: mean across datasets/k/models
    metric_means_by_k.csv            k x metric: mean across datasets/methods/models
    friedman_clustering_metrics.csv  per dataset: Friedman chi2/p over methods for
                                     ACC, ARI and NMI (cell-averaged per method)

The Friedman block mirrors the paper's cross-method comparison; it is a
screening statistic, not the final table.
"""
from __future__ import annotations

import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare

EXP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(EXP, "results", "clustering_metrics")


def main():
    files = sorted(glob.glob(os.path.join(OUT, "_unit", "*__unit.csv")))
    if not files:
        print("no unit files under", os.path.join(OUT, "_unit"))
        return 1
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df.to_csv(os.path.join(OUT, "all_unit.csv"), index=False)

    g = df.groupby(["dataset", "metric"])["cac"].agg(["mean", "median", "count"])
    g.reset_index().to_csv(os.path.join(OUT, "metric_means_by_dataset.csv"), index=False)

    m = df.groupby(["method", "metric"])["cac"].agg(["mean", "median", "count"]).reset_index()
    m.sort_values(["metric", "mean"], ascending=[True, False]).to_csv(
        os.path.join(OUT, "metric_means_by_method.csv"), index=False)

    k = df.groupby(["k", "metric"])["cac"].mean().reset_index()
    k.to_csv(os.path.join(OUT, "metric_means_by_k.csv"), index=False)

    rows = []
    # Blocks are datasets, treatments are criteria -- the same layout as the
    # paper's s1_friedman.csv (clustering: 6 datasets x 16 criteria, chi2=15.63,
    # p=0.407).  A per-dataset Friedman over (k, model) blocks would answer a
    # different question (do criteria differ within one dataset) and is not
    # comparable with the published statistic.
    for metric in ("ACC", "ARI", "NMI"):
        wide = df[df.metric == metric].pivot_table(
            index="dataset", columns="method", values="cac")
        wide = wide.dropna(axis=1, how="any")
        if wide.shape[0] < 3 or wide.shape[1] < 3:
            continue
        stat, p = friedmanchisquare(*[wide[c].to_numpy() for c in wide.columns])
        rows.append({"metric": metric, "n_datasets": wide.shape[0],
                     "n_methods": wide.shape[1],
                     "friedman_chi2": stat, "p": p})
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "friedman_clustering_metrics.csv"), index=False)

    print("[agg] unit rows=%d, datasets=%d, metrics=%s" % (
        len(df), df.dataset.nunique(), ",".join(sorted(df.metric.unique()))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
