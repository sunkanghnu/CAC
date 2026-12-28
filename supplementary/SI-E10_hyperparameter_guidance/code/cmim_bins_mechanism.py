"""Why does CAC flip sign as CMIM's bin count grows?  Sparsity probe.

CMIM's pairwise/triple entropies are estimated on joint bins of size
nb^2 and nb^2*nby, using only n_test=179 rows.  As nb grows the contingency
tables become empty-dominated, so the conditional-MI estimate degrades.  This
script quantifies that sparsity and links it to the CAC / TA collapse.  No
model fitting; reads the existing grid plus the discretisation helpers.
"""
from __future__ import annotations
import os
import sys
import numpy as np
import pandas as pd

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
NM = os.path.dirname(HERE)
ROOT = _find_experiment_root(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, NM)

import mrmr_alpha_accuracy as M  # noqa: E402
from fseval.methods._itb_utils import discretize_X, discretize_y  # noqa: E402
from fseval.methods._itb_greedy import _n_bins_of  # noqa: E402
from cmim_bins_grid import criterion_column  # noqa: E402

SHOW = [2, 3, 4, 6, 8, 10, 13, 16, 20]


def main():
    cfg = M.Config()
    exp = M.make_exp(cfg, M.DS)
    ds = exp.ds
    Xte, yte = np.asarray(ds.X_test), np.asarray(ds.y_test)
    blocks = M.load_blocks()
    subs, _am, acc_mat = blocks[8]
    grid = pd.read_csv(os.path.join(HERE, "cmim_bins_grid.csv"))
    g8 = grid[grid.k == 8].set_index("n_bins")

    rows = []
    for nb in SHOW:
        Xd = discretize_X(Xte, nb)
        yd = discretize_y(yte, regression=False, n_bins=nb)
        nb_act = _n_bins_of(Xd)
        nby = int(yd.max()) + 1
        per_col = np.array([len(np.unique(Xd[:, j]))
                            for j in range(Xd.shape[1])])
        _, l = criterion_column(nb, Xte, yte, subs)
        rows.append(dict(
            n_bins=nb, actual_nb=nb_act, y_bins=nby,
            median_col_bins=float(np.median(per_col)),
            max_col_bins=int(per_col.max()),
            n_rows=len(yte),
            joint_pair_bins=nb_act ** 2,
            joint_triple_bins=nb_act ** 2 * nby,
            rows_per_triple_bin=round(len(yte) / (nb_act ** 2 * nby), 3),
            l_std=float(l.std()), l_mean=float(l.mean()),
            CAC_k8=float(g8.loc[nb, "CAC"]),
            TA_k8=float(g8.loc[nb, "TA"])))
    out = pd.DataFrame(rows)
    path = os.path.join(HERE, "cmim_bins_mechanism.csv")
    out.to_csv(path, index=False)
    pd.set_option("display.width", 220)
    print(out.to_string(index=False, float_format=lambda v: "%.4f" % v),
          flush=True)
    print("\n-> %s" % path, flush=True)
    print("\nCAC(3)=%.3f TA(3)=%.4f | CAC(20)=%.3f TA(20)=%.4f"
          % (g8.loc[3, "CAC"], g8.loc[3, "TA"],
             g8.loc[20, "CAC"], g8.loc[20, "TA"]), flush=True)


if __name__ == "__main__":
    main()
