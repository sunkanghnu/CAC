# -*- coding: utf-8 -*-
"""analysis/table_synthetic_methods.py: supplementary T8 synthetic-data method-level table.

Two tasks x method x {FR, CAC}, PRIMARY FSR<=50% (FR = subset information fraction averaged over the
first five levels), reads results/synthetic_fr.csv.
Output: paper/supplementary/supplementary_table_T8_synthetic_fr_cac.csv
One CSV per function: build_table_synthetic_methods().
"""
import os
import sys
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from plot_style import METHOD_ORDER  # noqa: E402

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
PAPER_SUPP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "paper", "supplementary")


def build_table_synthetic_methods():
    """Write supplementary_table_T8_synthetic_fr_cac.csv; return the same DataFrame."""
    raw = pd.read_csv(os.path.join(RES, "synthetic_fr.csv"))
    rows = []
    for m in METHOD_ORDER:
        for task in ("classification", "regression"):
            sub = raw[(raw["task"] == task) & (raw["method"] == m)]
            if not len(sub):
                continue
            r = sub.iloc[0]
            rows.append({"task": task, "method": m,
                         "supervised": int(r["supervised"]),
                         "FR": r["FR"],
                         "CAC": r["mean_cac"]})
    t8 = pd.DataFrame(rows)
    os.makedirs(PAPER_SUPP, exist_ok=True)
    t8.to_csv(os.path.join(PAPER_SUPP, "supplementary_table_T8_synthetic_fr_cac.csv"),
              index=False, encoding="utf-8")
    print("T8 saved: {} rows".format(len(t8)))
    return t8


if __name__ == "__main__":
    build_table_synthetic_methods()
