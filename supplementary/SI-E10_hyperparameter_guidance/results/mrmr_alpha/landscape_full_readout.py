"""Zero-fit structural readout on the exact k=8 landscape (1287 subsets).

Checks, for each MI source x alpha, whether the earlier claim based on the
q=200 sample still holds when a(S) is known for the ENTIRE subset space:
  - global rank agreement between h and a
  - rank agreement inside the upper tail of h (tail dependence)
  - where the exact oracle subset sits in the h ranking
  - enrichment of the h-top-m candidate band
No model is fitted; only the cached accuracy matrix is read.
"""
from __future__ import annotations
import itertools
import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
NM = os.path.dirname(HERE)
sys.path.insert(0, NM)
import mrmr_alpha_accuracy as M  # noqa: E402
from full_landscape import h_all, greedy_h  # noqa: E402

K, P = 8, 13
ALPHAS = [0.25, 0.50, 1.00]


def main():
    cfg = M.Config()
    exp = M.make_exp(cfg, M.DS)
    d = exp.ds
    Xtr, ytr = np.asarray(d.X_train), np.asarray(d.y_train)
    Xte, yte = np.asarray(d.X_test), np.asarray(d.y_test)
    Xall, yall = np.vstack([Xtr, Xte]), np.concatenate([ytr, yte])

    S_all = np.array(list(itertools.combinations(range(P), K)), dtype=int)
    lookup = {tuple(r): i for i, r in enumerate(S_all)}
    acc = np.load(os.path.join(HERE, "full_landscape_acc_k8.npy"))
    assert acc.shape == (len(S_all), len(exp.models))
    a = acc.mean(axis=1)
    n = len(a)
    i_oracle = int(np.argmax(a))
    rank_h_desc = lambda h, i: 1 + int(np.sum(h > h[i]))

    mi = {
        "full": M.mi_stats(Xall, yall),
        "train": M.mi_stats(Xtr, ytr, ranges=(Xtr.min(0), Xtr.max(0))),
    }
    rows = []
    for src, (Ixy, Ixx) in mi.items():
        for alpha in ALPHAS:
            h = h_all(S_all, Ixy, Ixx, alpha)
            order = np.argsort(-h)
            rho_all = spearmanr(h, a).statistic
            for frac in (0.20, 0.10, 0.05):
                m = max(2, int(round(n * frac)))
                idx = order[:m]
                rho_tail = spearmanr(h[idx], a[idx]).statistic
                band = dict(
                    band_frac=frac,
                    band_a_mean=float(a[idx].mean()),
                    band_a_max=float(a[idx].max()),
                    band_enrich=float(a[idx].mean() - a.mean()),
                )
                rows.append(dict(
                    mi_source=src, alpha=alpha, rho_all=rho_all,
                    rho_tail=rho_tail, oracle_h_rank=rank_h_desc(h, i_oracle),
                    oracle_h_pct=100.0 * rank_h_desc(h, i_oracle) / n,
                    argmax_h_a=float(a[order[0]]),
                    greedy_h_a=float(a[lookup[tuple(greedy_h(
                        Ixy, Ixx, alpha, K, P))]]),
                    a_random_mean=float(a.mean()),
                    a_oracle=float(a[i_oracle]),
                    **band))
    out = pd.DataFrame(rows)
    path = os.path.join(HERE, "landscape_full_readout.csv")
    out.to_csv(path, index=False)

    print("EXACT LANDSCAPE  n=%d  a: min %.4f mean %.4f max %.4f  oracle=%s"
          % (n, a.min(), a.mean(), a.max(),
             ",".join(map(str, S_all[i_oracle]))), flush=True)
    for src in mi:
        print("\n[%s]" % src, flush=True)
        g = out[(out.mi_source == src) & (out.band_frac == 0.20)]
        for _, r in g.iterrows():
            print("  a=%.2f rho_all=%+.3f rho_top20=%+.3f | "
                  "oracle h-rank %4d (top %.1f%%) | argmax_h a=%.4f "
                  "greedy a=%.4f | top20 band mean %.4f (enrich %+.4f) max %.4f"
                  % (r.alpha, r.rho_all, r.rho_tail, r.oracle_h_rank,
                     r.oracle_h_pct, r.argmax_h_a, r.greedy_h_a,
                     r.band_a_mean, r.band_enrich, r.band_a_max), flush=True)
    print("\n-> %s" % path, flush=True)


if __name__ == "__main__":
    main()
