"""Fill the missing CMIM bin-grid cell: heart_disease, k=2 (q=78 subsets).

Uses the exact same building blocks as cmim_bins_multi.py:
  criterion side : CmimSelector.criterion() on the cached random subsets
  selection side : the same n_bins drives discretisation + CMIM greedy ranking,
                   top-k subset -> 5-model mean test accuracy (TA)
CAC is the production per-model Spearman averaged over five models.
Nothing in experiment/cache or experiment/results is modified.
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "..", ".."))
NM = os.path.join(R, "experiment", "supplementary", "SI-E10_hyperparameter_guidance", "code")
sys.path.insert(0, os.path.join(NM, "cmim_bins"))
sys.path.insert(0, R)
sys.path.insert(0, os.path.join(R, "experiment"))
sys.path.insert(0, NM)

import cmim_bins_multi as C  # noqa: E402
import mrmr_alpha_accuracy as M  # noqa: E402
from fseval import evaluation as ev  # noqa: E402

DS, K, Q = "heart_disease", 2, 78
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cmim_k2")

os.makedirs(OUT, exist_ok=True)
exp = M.make_exp(M.Config(), DS)
d = exp.ds
Xtr, ytr = np.asarray(d.X_train), np.asarray(d.y_train)
Xte, yte = np.asarray(d.X_test), np.asarray(d.y_test)
p = Xtr.shape[1]

cache = sorted(glob.glob(os.path.join(R, "experiment", "cache", DS + "__*")))[-1]
subs = np.load(os.path.join(cache, "subsets",
                            "classification_k%d_q%d_s42.npy" % (K, Q)))
cand = sorted(glob.glob(os.path.join(
    cache, "baseline", "classification_k%d_q%d_s42_*.npy" % (K, Q))))
acc_mat = np.column_stack([np.load(f).reshape(-1) for f in cand])
print("[%s] k=%d q=%d subsets=%s models=%d" % (DS, K, Q, subs.shape, acc_mat.shape[1]),
      flush=True)
nb_auto = C.auto_bins(len(yte))
print("auto_bins=%d grid=%s" % (nb_auto, C.GRID), flush=True)

# criterion-side sanity check on the production column
_sel, col_of = C.make_criterion("auto", Xte, yte, "classification")
col_auto = col_of(subs)
prod = sorted(glob.glob(os.path.join(
    cache, "metrics", "metric_cmim_*classification_k%d_q%d_s42.npy" % (K, Q))))
if prod:
    print("[probe] max|criterion(auto)-production| = %.3g"
          % float(np.abs(col_auto - np.load(prod[0]).reshape(-1)).max()), flush=True)

rows = []
for nb in C.GRID:
    r = C.ranking(nb, Xtr, ytr, p, len(yte), "classification")
    _s, col_of_nb = C.make_criterion(nb, Xte, yte, "classification")
    col = col_of_nb(subs)
    sp, kd, _a, _b = ev.compute_cac(acc_mat, col[:, None], [1.0])
    S = np.sort(np.asarray(r[:K], dtype=int))
    ta = C.fit_ta(exp, Xtr, ytr, Xte, yte, S)
    rows.append(dict(dataset=DS, n_bins=nb, k=K, q=Q,
                     CAC=float(sp.mean()), kendall=float(kd.mean()), TA=ta,
                     subset=",".join(map(str, S))))
    print("  nb=%2d CAC=%+.4f TA=%.4f" % (nb, sp.mean(), ta), flush=True)

out = pd.DataFrame(rows)
out.to_csv(os.path.join(OUT, "cmim_k2_heart.csv"), index=False, encoding="utf-8")
from scipy.stats import spearmanr
rho = spearmanr(out.CAC, out.TA).statistic
best = out.loc[out.CAC.idxmax()]
pct = 100.0 * (out.TA <= best.TA).mean()
print("\nrho(CAC,TA) across %d bins = %+.4f" % (len(out), rho))
print("argmax CAC: nb=%d CAC=%.4f TA=%.4f  TA percentile=%.1f  (auto=%d: CAC=%.4f TA=%.4f)"
      % (best.n_bins, best.CAC, best.TA, pct, nb_auto,
         out[out.n_bins == nb_auto].CAC.iloc[0], out[out.n_bins == nb_auto].TA.iloc[0]))
print("DONE ->", OUT, flush=True)
