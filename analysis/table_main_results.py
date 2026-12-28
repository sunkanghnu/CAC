# -*- coding: utf-8 -*-
"""analysis/table_main_results.py: main-text Table 3: 30 methods x {classification/regression/clustering x RBP}.

Scope: PRIMARY FSR<=50% (first 5 levels), reads results/rbp_values.csv.
Row order = plot_style.METHOD_ORDER. RReliefF is the regression variant of ReliefF (same method);
ORDER_ALIAS maps it to the ReliefF slot, so the regression RBP of the ReliefF row takes the RReliefF
value (classification row takes the ReliefF value).
Output: paper/main/table_main_results.csv; also prints supervised/unsupervised group RBP means.
One CSV per function: build_table_main_results().
"""
import os
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from plot_style import METHOD_ORDER, ORDER_ALIAS, SUPER_CLS, SUPER_REG  # noqa: E402

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
PAPER_MAIN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "paper", "main")


def build_table_main_results():
    """Write paper/main/table_main_results.csv; return the same DataFrame."""
    rbp = pd.read_csv(os.path.join(RES, "rbp_values.csv"))
    # normalize method names (RReliefF -> ReliefF) so classification/regression variants share one slot
    rbp["m_norm"] = rbp["method"].map(ORDER_ALIAS).fillna(rbp["method"])
    rbp_m = rbp.groupby(["task", "m_norm"])["rbp"].mean().reset_index()

    rows = []
    for m in METHOD_ORDER:
        r = {"method": m}
        for task in ("classification", "regression", "clustering"):
            b = rbp_m[(rbp_m["task"] == task) & (rbp_m["m_norm"] == m)]["rbp"]
            r["rbp_" + task] = b.iloc[0] if len(b) else np.nan
        rows.append(r)
    t1 = pd.DataFrame(rows)
    os.makedirs(PAPER_MAIN, exist_ok=True)
    t1.to_csv(os.path.join(PAPER_MAIN, "table_main_results.csv"),
              index=False, encoding="utf-8")

    # group-mean check (PRIMARY): supervised/unsupervised RBP
    for task, sup_set in (("classification", SUPER_CLS), ("regression", SUPER_REG),
                          ("clustering", set())):
        sup_n = {ORDER_ALIAS.get(s, s) for s in sup_set}
        g = rbp_m[rbp_m["task"] == task]
        sup = g[g["m_norm"].isin(sup_n)]
        uns = g[~g["m_norm"].isin(sup_n)]
        print("{}: RBP sup {:.1f} / uns {:.1f}".format(
            task, sup["rbp"].mean(), uns["rbp"].mean()))
    print("table_main_results.csv saved: {} methods".format(len(t1)))
    return t1


if __name__ == "__main__":
    build_table_main_results()
