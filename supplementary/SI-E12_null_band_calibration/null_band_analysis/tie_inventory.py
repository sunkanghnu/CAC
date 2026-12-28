# -*- coding: utf-8 -*-
"""tie inventory of the objective vectors used by CAC.

For every (dataset, k, model) cell we describe the discrete structure of the
objective vector that enters `compute_cac`: how many distinct values it takes
out of q = 200, the largest tie group, and the smallest gap that is reachable.
This is the evidence behind "0.139 as a no-information band is derived for a
continuous rank statistic".
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

import null_band_lib as C


def run():
    cfg = C.config()
    q = cfg["q"]
    os.makedirs(C.OUT, exist_ok=True)
    reg = C.registry()

    rows = []
    for name, info in reg.items():
        task, tag = info["task"], info["tag"]
        nt = C.cluster_n(name, tag) if task == "clustering" else C.n_test_map(name, tag)
        for (k, model), path in sorted(C.baseline_files(tag, task, q).items()):
            v = C.load_vector(path, q)
            t = C.tie_stats(v)
            t.update(dataset=name, task=task, k=k, model=model, q=q,
                     n_test=nt if nt is not None else np.nan)
            rows.append(t)

    df = pd.DataFrame(rows)
    df["n_unique_ratio"] = df["n_unique"] / df["q"]
    df["objective_scale"] = np.where(
        df["task"] == "regression", "continuous", "discrete 1/n_test")
    df = df[["dataset", "task", "k", "model", "q", "n_test", "objective_scale",
             "n_unique", "n_unique_ratio", "tie_frac", "largest_tie",
             "min_meaningful_gap"]]
    df.to_csv(os.path.join(C.OUT, "tie_inventory_cells.csv"), index=False,
              encoding="utf-8-sig")

    summ = (df.groupby(["task", "dataset"])
              .agg(n_cells=("k", "size"),
                   n_test=("n_test", "max"),
                   n_unique_median=("n_unique", "median"),
                   n_unique_min=("n_unique", "min"),
                   tie_frac_median=("tie_frac", "median"),
                   tie_frac_max=("tie_frac", "max"))
              .reset_index()
              .sort_values(["task", "tie_frac_median"]))
    summ.to_csv(os.path.join(C.OUT, "tie_inventory_summary.csv"), index=False,
                encoding="utf-8-sig")

    print(summ.to_string(index=False))
    print("\nrows: %d -> %s" % (len(df), os.path.join(C.OUT, "tie_inventory_cells.csv")))
    return df


if __name__ == "__main__":
    run()
