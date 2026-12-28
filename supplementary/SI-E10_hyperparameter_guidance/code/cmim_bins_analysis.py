"""Zero-refit readout for the CMIM bin grid, plus paired-bootstrap Delta TA.

Three questions, all answered from the 114-cell grid (plus 12 small refits):

  1. Is CAC informative about TA when ONLY the criterion's bin count varies
     (same method, same dataset, same k)?  -> within-k Spearman/Kendall.
  2. Is "pick the bin count with max CAC" better than picking one at random?
     -> rank percentile of TA at the CAC argmax, and a random-bin baseline.
  3. Is the TA gain from bin 10 (former fixed default) to bin 3 (CAC max)
     larger than the measurement resolution?  -> paired bootstrap on the
     179 test samples.  One model/sample flip = 1/(179*5) = 0.001117.
"""
from __future__ import annotations
import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, kendalltau
from sklearn.metrics import accuracy_score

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
from cmim_bins_grid import ranking  # noqa: E402

B = 20000
SEED = 20261114


def correctness(exp, Xtr, ytr, Xte, yte, S):
    out = np.zeros(len(yte))
    for _n, m in exp.models.items():
        m.fit(Xtr[:, S], ytr)
        out += (m.predict(Xte[:, S]) == yte).astype(float)
    return out / len(exp.models)


def main():
    d = pd.read_csv(os.path.join(HERE, "cmim_bins_grid.csv"))
    cfg = M.Config()
    exp = M.make_exp(cfg, M.DS)
    ds = exp.ds
    Xtr, ytr = np.asarray(ds.X_train), np.asarray(ds.y_train)
    Xte, yte = np.asarray(ds.X_test), np.asarray(ds.y_test)
    p = Xtr.shape[1]

    rows, boot_rows = [], []
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(yte), size=(B, len(yte)))
    print("n_test=%d  one model/sample flip = %.6f  CAC significance "
          "bound ~ 1.96/sqrt(199) = %.4f"
          % (len(yte), 1.0 / (len(yte) * len(exp.models)),
             1.96 / np.sqrt(199)), flush=True)
    print("\n%-4s %8s %8s %9s %9s %9s %9s"
          % ("k", "rho", "tau", "argCAC", "argTA", "pct(3)", "rand>10"),
          flush=True)
    for k, g in d.groupby("k"):
        g = g.sort_values("n_bins")
        rho = spearmanr(g.CAC, g.TA).statistic
        tau = kendalltau(g.CAC, g.TA).statistic
        nb_cac = int(g.loc[g.CAC.idxmax(), "n_bins"])
        nb_ta = int(g.loc[g.TA.idxmax(), "n_bins"])
        ta3 = float(g[g.n_bins == 3].TA.iloc[0])
        ta10 = float(g[g.n_bins == 10].TA.iloc[0])
        # percentile of TA at the CAC argmax, mid-rank
        v = float(g[g.n_bins == nb_cac].TA.iloc[0])
        pct = 100.0 * (np.sum(g.TA < v) + 0.5 * np.sum(np.isclose(g.TA, v))) / len(g)
        rand_better = float(np.mean(g.TA > ta10))
        rows.append(dict(k=k, n_bins_grid=len(g), spearman=rho, kendall=tau,
                         n_bins_max_CAC=nb_cac, n_bins_max_TA=nb_ta,
                         CAC_at_3=float(g[g.n_bins == 3].CAC.iloc[0]),
                         CAC_at_10=float(g[g.n_bins == 10].CAC.iloc[0]),
                         CAC_at_20=float(g[g.n_bins == 20].CAC.iloc[0]),
                         TA_at_3=ta3, TA_at_10=ta10,
                         delta_TA_3_minus_10=ta3 - ta10,
                         TA_pct_at_max_CAC=pct,
                         random_bin_mean_TA=float(g.TA.mean()),
                         random_bin_P_beat_10=rand_better,
                         delta_TA_prod_order=float(
                             g[g.n_bins == 3].TA_production_order.iloc[0]
                             - g[g.n_bins == 10].TA_production_order.iloc[0])))
        print("%-4d %+8.3f %+8.3f %9d %9d %8.1f%% %8.1f%%"
              % (k, rho, tau, nb_cac, nb_ta, pct, 100 * rand_better),
              flush=True)

        # paired bootstrap, SORTED column order = same definition as CAC a(S)
        S3 = np.array([int(x) for x in
                       g[g.n_bins == 3].subset_sorted.iloc[0].split(",")])
        S10 = np.array([int(x) for x in
                        g[g.n_bins == 10].subset_sorted.iloc[0].split(",")])
        c3 = correctness(exp, Xtr, ytr, Xte, yte, S3)
        c10 = correctness(exp, Xtr, ytr, Xte, yte, S10)
        diff = c3 - c10
        boot = diff[idx].mean(axis=1)
        lo, hi = np.quantile(boot, [0.025, 0.975])
        boot_rows.append(dict(k=k, delta_point=float(diff.mean()),
                              ci_low=float(lo), ci_high=float(hi),
                              p_two_sided=float(min(1.0, 2 * min(
                                  (boot <= 0).mean(), (boot >= 0).mean()))),
                              subset_3=",".join(map(str, S3)),
                              subset_10=",".join(map(str, S10)),
                              checked_against_grid=abs(diff.mean()
                                                       - (ta3 - ta10))))
    s = pd.DataFrame(rows)
    b = pd.DataFrame(boot_rows)
    s.to_csv(os.path.join(HERE, "cmim_bins_analysis.csv"), index=False)
    b.to_csv(os.path.join(HERE, "cmim_bins_bootstrap.csv"), index=False)

    print("\n=== Delta TA (bins 3 vs 10), paired bootstrap ===", flush=True)
    print(b.to_string(index=False, float_format=lambda v: "%.5f" % v),
          flush=True)
    print("\nCAC sign flip: CAC(3) range %.3f-%.3f ; CAC(20) range %.3f-%.3f"
          % (s.CAC_at_3.min(), s.CAC_at_3.max(),
             s.CAC_at_20.min(), s.CAC_at_20.max()), flush=True)
    print("TA(3) range %.4f-%.4f ; TA(10) range %.4f-%.4f"
          % (s.TA_at_3.min(), s.TA_at_3.max(),
             s.TA_at_10.min(), s.TA_at_10.max()), flush=True)


if __name__ == "__main__":
    main()
