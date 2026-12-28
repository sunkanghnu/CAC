"""Mechanistic premise check (zero recomputation of any model).

Why is a high CAC not reflected in a high TA?  Two candidate explanations:
  (H1) scale/aggregation mismatch - a pooled correlation dilutes an otherwise
       strong within-condition association;
  (H2) tail-dependence failure - CAC is a global rank statistic over random
       subsets, whereas TA is the response at one off-distribution extremum
       S* = argmax l.  If a(S) is discrete/plateaued and upper-tail rank
       agreement is weak, improving the search for the *maximum of l* cannot
       improve a(S*).

This script reads only the cached q=200 (subset, accuracy) blocks and the
existing MI estimator; it never fits a model and writes no production result.
"""
from __future__ import annotations

import os
import sys
import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
NM = os.path.dirname(HERE)
sys.path.insert(0, NM)
import mrmr_alpha_accuracy as M  # noqa: E402  (sets cwd, CACHE, load_blocks)
from fseval.config import Config  # noqa: E402

cfg = Config()
exp = M.make_exp(cfg, M.DS)
d = exp.ds
Xall = np.vstack([np.asarray(d.X_train), np.asarray(d.X_test)])
yall = np.concatenate([np.asarray(d.y_train), np.asarray(d.y_test)])
Ixy, Ixx = M.mi_stats(Xall, yall)          # full-MI = T6 protocol
blocks = M.load_blocks()

print("k  q  n_unique_a  size_of_max_platform  a_min  a_max  a_mean")
for k in sorted(blocks):
    subs, acc, _ = blocks[k]
    u = np.unique(np.round(acc, 12))
    print("%2d %3d %5d %8d  %.4f %.4f %.4f" %
          (k, len(acc), len(u), int((acc == acc.max()).sum()),
           acc.min(), acc.max(), acc.mean()))

print("\nalpha  k   rho_all  rho_top20  rho_top10  a_top20  a_top10  a_h_top1  a_oracle  pct_rank_of_a_max_in_h")
for k in [8]:
    subs, acc, _ = blocks[k]
    for alpha in [0.25, 0.50, 1.00]:
        h = M.h_score(subs, Ixy, Ixx, alpha, "MID")
        order = np.argsort(-h)
        q = len(h)
        m20, m10 = max(int(q * .2), 8), max(int(q * .1), 8)
        r_all = spearmanr(h, acc).statistic
        r20 = spearmanr(h[order[:m20]], acc[order[:m20]]).statistic
        r10 = spearmanr(h[order[:m10]], acc[order[:m10]]).statistic
        # where do the highest-accuracy subsets sit in the h ranking?
        best = np.flatnonzero(np.isclose(acc, acc.max()))
        pct = np.mean([(np.sum(h > h[i]) + 0.5 * np.sum(np.isclose(h, h[i]))) / q
                       for i in best]) * 100
        print("%5.2f %2d  %+.4f   %+.4f    %+.4f   %.4f  %.4f   %.4f    %.4f   %.1f" %
              (alpha, k, r_all, r20, r10, acc[order[:m20]].mean(),
               acc[order[:m10]].mean(), acc[order[0]], acc.max(), pct))
