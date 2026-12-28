# -*- coding: utf-8 -*-
"""variance_units.py: data for Fig6 (variance decomposition of ranked TA / RBP).

For the paper Fig6 (ranked TA, RBP; stacked bars; all factors). Four evaluation units
(Raw TA / Ranked TA / RBP / CAC) each decomposed into four factors (method, dataset, FSR band, model)
+ three pairwise interactions (M x D, M x F, M x M) + higher-order residual, all as percentages of
total sum of squares (rows sum to 100%).

Fig6 plots only Ranked TA and RBP (Raw TA and CAC are shown in Fig5 and FigExp3_1); all four columns
are kept here for reference and cross-checking.

Usage: python -m analysis.rebuild variance_units
Output: results/variance_units.csv
        cols = task, unit, method, dataset, fsr, model, md, mf, mm, high_order
Scope: PRIMARY FSR<=50% (first 5 levels).
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RES, TASKS, write_table                        # noqa: E402
from vardecomp_mech import (load_units, four_way_with_pairs,     # noqa: E402
                            rank_within_condition)

UNITS = ["Ranked TA", "RBP", "CAC", "Raw TA"]


def build_variance_units():
    """Write results/variance_units.csv; return the same DataFrame."""
    units = load_units()
    rows = []
    for task in TASKS:
        c4, a4, r4 = units[task]
        payload = {
            "Ranked TA": rank_within_condition(a4),
            "RBP": r4,
            "CAC": c4,
            "Raw TA": a4,
        }
        for name in UNITS:
            rows.append(dict(task=task, unit=name,
                             **four_way_with_pairs(payload[name])))
    df = pd.DataFrame(rows)
    num = [c for c in df.columns if c not in ("task", "unit")]
    df[num] = df[num].round(2)
    write_table(df, "variance_units.csv")
    return df


if __name__ == "__main__":
    df = build_variance_units()
    print(df.to_string(index=False))
    print("\nRow sums:", df[[c for c in df.columns if c not in ("task", "unit")]]
          .sum(axis=1).round(2).tolist())
