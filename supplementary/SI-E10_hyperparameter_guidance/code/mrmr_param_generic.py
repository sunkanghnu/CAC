"""mRMR parameter sweep (Heart Disease) recomputed under the CURRENT CAC protocol.

Difference from the 2026-11-20 run (mrmr_alpha_accuracy.py):
  old: CAC = one Spearman between criterion scores and the 5-model MEAN accuracy
  new: CAC = per-model Spearman, averaged over the five models (production form),
       on the registered q=200 / seed=42 subset files, over the current k ladder.

Two parameter families are swept:
  MI   : h(S) = mean I(x;y) - alpha * mean I(x;x')          (alpha axis, old T6)
  PROD : h(S) = sum_i F_i / sum_{j!=i} f_a(|corr_ij|)       (production mrmr_value)
         f_a(u) = u if a == 0 else a + (1-a)*u   (correlation rescaling [0,1]->[a,1])
The PROD family at a=0 must reproduce the MRMR column of
results/heart_disease/cac_classification.csv (validity check).

Reads only cache/results; writes to a NEW folder. Nothing is overwritten.
"""
from __future__ import annotations

import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.feature_selection import f_classif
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
ROOT = _find_experiment_root(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from fseval.config import Config            # noqa: E402
from multimetric_acc import make_exp       # noqa: E402

DS = sys.argv[1] if len(sys.argv) > 1 else "heart_disease"
BINS = 8
ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
RESCALES = [0.0, 0.1, 0.2, 0.3, 0.5, 0.8]
OUT = os.path.join(HERE, "mrmr_param_" + DS)

os.chdir(ROOT)
CACHE = sorted(glob.glob(os.path.join(ROOT, "cache",
                                      DS + "__*")))[-1]


# ---------------------------------------------------------------- MI family
def discretize(v, bins=BINS, lo=None, hi=None):
    v = np.asarray(v, dtype=float)
    lo = v.min() if lo is None else lo
    hi = v.max() if hi is None else hi
    if hi <= lo:
        return np.zeros_like(v, dtype=int)
    idx = np.floor((v - lo) / (hi - lo) * bins).astype(int)
    return np.clip(idx, 0, bins - 1)


def mutual_info(a, b):
    n = len(a)
    ha = np.histogram(a, bins=np.arange(a.max() + 2))[0]
    hb = np.histogram(b, bins=np.arange(b.max() + 2))[0]
    h2, _, _ = np.histogram2d(a, b, bins=(np.arange(a.max() + 2),
                                          np.arange(b.max() + 2)))
    pxy = h2 / n
    px, py = ha / n, hb / n
    with np.errstate(divide="ignore", invalid="ignore"):
        mi = np.nansum(pxy * np.log(pxy / (px[:, None] * py[None, :] + 1e-12)))
    return max(float(mi), 0.0)


def mi_stats(X, y, ranges=None):
    p = X.shape[1]
    yd = discretize(y.astype(float), bins=2)
    if ranges is None:
        Xd = np.column_stack([discretize(X[:, i]) for i in range(p)])
    else:
        Xd = np.column_stack([discretize(X[:, i], lo=ranges[0][i], hi=ranges[1][i])
                              for i in range(p)])
    Ixy = np.array([mutual_info(Xd[:, i], yd) for i in range(p)])
    Ixx = np.zeros((p, p))
    for i in range(p):
        for j in range(i + 1, p):
            v = mutual_info(Xd[:, i], Xd[:, j])
            Ixx[i, j] = Ixx[j, i] = v
    return Ixy, Ixx


def h_mi(subset, Ixy, Ixx, alpha, mode):
    s = np.atleast_2d(np.asarray(subset, dtype=int))
    q, k = s.shape
    rel = Ixy[s].mean(axis=1)
    red = np.zeros(q)
    for r in range(q):
        ss = s[r]
        if k > 1:
            ii, jj = np.triu_indices(k, 1)
            red[r] = Ixx[ss[ii], ss[jj]].mean()
    if mode == "MIQ":
        return rel / (red + 1e-12)
    return rel - alpha * red


# -------------------------------------------------------------- PROD family
def h_prod(subset, F, C, a):
    s = np.atleast_2d(np.asarray(subset, dtype=int))
    q, k = s.shape
    out = np.zeros(q)
    for r in range(q):
        ss = s[r]
        block = C[np.ix_(ss, ss)]
        if a > 0:
            block = a + (1 - a) * block
        np.fill_diagonal(block, 0.0)
        red = block.sum(axis=1)
        out[r] = float(np.sum(F[ss] / np.maximum(red, 1e-12)))
    return out


def greedy(hfun, p, k):
    S = []
    for _ in range(k):
        cand = [j for j in range(p) if j not in S]
        vals = [hfun(np.array([S + [j]]))[0] for j in cand]
        S.append(cand[int(np.argmax(vals))])
    return np.asarray(S, dtype=int)


def rbp_production(fs_vals, acc_mat):
    q = acc_mat.shape[0]
    pct = []
    for c in range(acc_mat.shape[1]):
        dist = np.sort(acc_mat[:, c])
        x = fs_vals[c]
        less = np.searchsorted(dist, x, side="left")
        lesseq = np.searchsorted(dist, x, side="right")
        pct.append(100.0 * (less + 0.5 * (lesseq - less)) / q)
    return float(np.mean(pct))


def subset_accuracy(exp, S):
    d = exp.ds
    vals = []
    for _name, m in exp.models.items():
        m.fit(d.X_train[:, S], d.y_train)
        vals.append(accuracy_score(d.y_test, m.predict(d.X_test[:, S])))
    return np.asarray(vals)


def load_blocks():
    blocks = {}
    for fn in sorted(os.listdir(os.path.join(CACHE, "subsets"))):
        if not (fn.startswith("classification_k") and fn.endswith("_s42.npy")):
            continue
        k = int(fn.split("_k")[1].split("_q")[0])
        q = int(fn.split("_q")[1].split("_s")[0])
        subs = np.load(os.path.join(CACHE, "subsets", fn))
        cand = sorted(glob.glob(os.path.join(
            CACHE, "baseline", "classification_k%d_q%d_s42_*.npy" % (k, q))))
        if len(cand) != 5:
            print("[warn] k=%d q=%d has %d baselines, skipped" % (k, q, len(cand)))
            continue
        acc_mat = np.column_stack([np.load(f).reshape(-1) for f in cand])
        blocks[k] = (subs, acc_mat, q)
    return blocks


def main():
    os.makedirs(OUT, exist_ok=True)
    cfg = Config()
    exp = make_exp(cfg, DS)
    d = exp.ds
    print("X_train=%s X_test=%s | models=%s" %
          (d.X_train.shape, d.X_test.shape, list(exp.models)), flush=True)

    Xtr, ytr = np.asarray(d.X_train), np.asarray(d.y_train)
    p = Xtr.shape[1]
    blocks = load_blocks()
    print("k levels: %s" % [(k, b[2]) for k, b in sorted(blocks.items())], flush=True)

    # train-only statistics (no leakage)
    lo, hi = Xtr.min(axis=0), Xtr.max(axis=0)
    Ixy, Ixx = mi_stats(Xtr, ytr, ranges=(lo, hi))
    F, _ = f_classif(Xtr, np.ravel(ytr))
    F = np.nan_to_num(F, nan=0.0, posinf=0.0, neginf=0.0)
    C = np.abs(np.corrcoef(Xtr.T))
    C = np.nan_to_num(C, nan=0.0)

    # ---------------- validity check: PROD(a=0) vs production MRMR column ----
    prod = pd.read_csv(os.path.join(ROOT, "results", DS,
                                    "cac_classification.csv"))
    prod = prod[prod.metric == "MRMR"]
    chk = []
    for k, (subs, acc_mat, q) in sorted(blocks.items()):
        h = h_prod(subs, F, C, 0.0)
        sp = [spearmanr(acc_mat[:, c], h).statistic for c in range(acc_mat.shape[1])]
        ref = prod[prod.k == k].cac_spearman.values
        if len(ref) == 5:
            chk.append((k, float(np.mean(sp)), float(ref.mean()),
                        float(np.max(np.abs(np.array(sp) - ref)))))
    print("\n[check] PROD(a=0) CAC vs production MRMR", flush=True)
    for k, mine, ref, dmax in chk:
        print("  k=%-3d mine=%+.4f prod=%+.4f max|diff|=%.2e" % (k, mine, ref, dmax),
              flush=True)

    # ---------------- sweep -------------------------------------------------
    rows = []
    for k, (subs, acc_mat, q) in sorted(blocks.items()):
        accs = acc_mat
        for a in ALPHAS:
            h = h_mi(subs, Ixy, Ixx, a, "MID")
            sp = [spearmanr(accs[:, c], h).statistic for c in range(accs.shape[1])]
            S = greedy(lambda s: h_mi(s, Ixy, Ixx, a, "MID"), p, k)
            vals = subset_accuracy(exp, S)
            rows.append(dict(family="MI", param=a, k=k, q=q,
                             CAC=float(np.mean(sp)), CAC_min=float(np.min(sp)),
                             CAC_max=float(np.max(sp)), TA=float(vals.mean()),
                             RBP=rbp_production(vals, accs),
                             subset=",".join(map(str, S.tolist()))))
        h = h_mi(subs, Ixy, Ixx, 0.0, "MIQ")
        sp = [spearmanr(accs[:, c], h).statistic for c in range(accs.shape[1])]
        S = greedy(lambda s: h_mi(s, Ixy, Ixx, 0.0, "MIQ"), p, k)
        vals = subset_accuracy(exp, S)
        rows.append(dict(family="MI", param=np.nan, k=k, q=q,
                         CAC=float(np.mean(sp)), CAC_min=float(np.min(sp)),
                         CAC_max=float(np.max(sp)), TA=float(vals.mean()),
                         RBP=rbp_production(vals, accs),
                         subset=",".join(map(str, S.tolist()))))
        for a in RESCALES:
            h = h_prod(subs, F, C, a)
            sp = [spearmanr(accs[:, c], h).statistic for c in range(accs.shape[1])]
            S = greedy(lambda s: h_prod(s, F, C, a), p, k)
            vals = subset_accuracy(exp, S)
            rows.append(dict(family="PROD", param=a, k=k, q=q,
                             CAC=float(np.mean(sp)), CAC_min=float(np.min(sp)),
                             CAC_max=float(np.max(sp)), TA=float(vals.mean()),
                             RBP=rbp_production(vals, accs),
                             subset=",".join(map(str, S.tolist()))))
        print("  k=%-3d done" % k, flush=True)

    df = pd.DataFrame(rows)
    df["variant"] = np.where(df.family == "MI",
                             df.param.map(lambda x: "MIQ" if pd.isna(x)
                                          else "alpha=%.2f" % x),
                             df.param.map(lambda x: "a=%.2f" % x))
    df.to_csv(os.path.join(OUT, "mrmr_alpha_cells.csv"), index=False,
              encoding="utf-8")

    for fam in ("MI", "PROD"):
        g = df[df.family == fam]
        s = (g.groupby("variant", as_index=False)[["CAC", "TA", "RBP"]].mean()
             .sort_values("CAC", ascending=False))
        s.to_csv(os.path.join(OUT, "summary_%s.csv" % fam), index=False,
                 encoding="utf-8")
        print("\n=== %s family (cross-k mean, new CAC protocol) ===" % fam, flush=True)
        print(s.round(4).to_string(index=False), flush=True)
        rho = spearmanr(s.CAC, s.TA).statistic
        print("rho(CAC,TA)=%+.3f | argmax CAC=%s (%.4f) | argmax TA=%s (%.4f)" % (
            rho, s.loc[s.CAC.idxmax(), "variant"], s.CAC.max(),
            s.loc[s.TA.idxmax(), "variant"], s.TA.max()), flush=True)
    print("\nDONE -> %s" % OUT, flush=True)


if __name__ == "__main__":
    main()
