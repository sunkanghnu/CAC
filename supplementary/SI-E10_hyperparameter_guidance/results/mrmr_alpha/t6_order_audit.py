"""Audit the original T6 greedy/exhaustive comparison for a column-order artefact.

Production a(S) is defined on SORTED feature indices (verified: the q=200
baseline cache reproduces exactly with sorted S).  The original T6 script
passed greedy_select()'s selection-order array to subset_accuracy(), while
exhaustive_select() returns sorted combinations.  RFC/DST are seeded but their
RNG acts on column POSITION, so the identical feature SET can give a different
5-model OA.  Here every greedy row is recomputed on sorted indices and the
pooled (exhaustive - greedy) delta is recomputed before/after correction.
"""
from __future__ import annotations
import os
import sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
NM = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, NM)
import mrmr_alpha_accuracy as M  # noqa: E402
from decision_uncertainty import correctness  # noqa: E402


def main():
    cfg = M.Config()
    exp = M.make_exp(cfg, M.DS)
    d = exp.ds
    Xtr, ytr = np.asarray(d.X_train), np.asarray(d.y_train)
    Xte, yte = np.asarray(d.X_test), np.asarray(d.y_test)

    src = os.path.join(HERE, "mrmr_alpha_accuracy.csv")
    t = pd.read_csv(src)
    rows = []
    for i, r in t[t.selector == "greedy"].iterrows():
        S = np.array([int(x) for x in str(r.subset).split(",")], dtype=int)
        a_sorted = float(correctness(exp, Xtr, ytr, Xte, yte,
                                     np.sort(S)).mean())
        rows.append(dict(mi_source=r.mi_source, k=r.k, variant=r.variant,
                         TA_original=float(r.TA), TA_sorted=a_sorted,
                         order_effect=a_sorted - float(r.TA),
                         original_order=",".join(map(str, S))))
        if (len(rows) % 24) == 0:
            print("  recomputed %d/%d" % (len(rows),
                  (t.selector == "greedy").sum()), flush=True)
    g = pd.DataFrame(rows)
    g.to_csv(os.path.join(HERE, "t6_order_audit.csv"), index=False)

    exh = t[t.selector == "exhaustive"][
        ["mi_source", "k", "variant", "TA"]].rename(
        columns={"TA": "TA_exhaustive"})
    m = g.merge(exh, on=["mi_source", "k", "variant"], how="inner")
    before = m.TA_exhaustive - m.TA_original
    after = m.TA_exhaustive - m.TA_sorted
    print("\npairs=%d" % len(m), flush=True)
    print("order effect on greedy TA: mean %+.5f  |mean| %.5f  max %.5f  "
          "nonzero %d/%d"
          % (g.order_effect.mean(), g.order_effect.abs().mean(),
             g.order_effect.abs().max(), (g.order_effect.abs() > 1e-9).sum(),
             len(g)), flush=True)
    print("exhaustive - greedy  BEFORE (T6 as published): mean %+.5f "
          "(neg %d / pos %d / tie %d)"
          % (before.mean(), (before < -1e-9).sum(), (before > 1e-9).sum(),
             (before.abs() <= 1e-9).sum()), flush=True)
    print("exhaustive - greedy  AFTER order correction:  mean %+.5f "
          "(neg %d / pos %d / tie %d)"
          % (after.mean(), (after < -1e-9).sum(), (after > 1e-9).sum(),
             (after.abs() <= 1e-9).sum()), flush=True)
    print("\nby MI source (after):", flush=True)
    print(m.assign(d=after).groupby("mi_source").d.agg(
        ["mean", "count"]).to_string(), flush=True)
    m.to_csv(os.path.join(HERE, "t6_order_audit_pairs.csv"), index=False)


if __name__ == "__main__":
    main()
