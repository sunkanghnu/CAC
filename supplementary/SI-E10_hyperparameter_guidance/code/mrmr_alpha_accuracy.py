"""mRMR alpha grid: does a higher CAC translate into higher accuracy of the
actually selected subset?

Companion to supplementary Table T6 / Fig S7 (Heart Disease). The original
example only evaluated a subset-level criterion h(S) on q random subsets. Here
we run the real selection for every variant and measure the downstream accuracy
of the resulting subset, under the same fixed train/test split.

Two controls are reported:
  mi_source = full  : MI estimated on all samples (exactly the T6 protocol)
  mi_source = train : MI estimated on training samples only (no label leakage)
  selector  = greedy     : standard forward mRMR maximising h(S u {j})
  selector  = exhaustive : argmax h(S) over all C(p,k) subsets (optimality bound)

Nothing in experiment/cache or experiment/results is modified.
"""
from __future__ import annotations

import argparse
import itertools
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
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

from fseval.config import Config  # noqa: E402
from multimetric_acc import make_exp  # noqa: E402

OUT = os.path.join(HERE, "mrmr_alpha")
def _cache_root():
    """cache/<ds>__<tag> when the pipeline is tagged, else the legacy layout."""
    base = os.path.join(ROOT, "cache")
    hits = sorted(glob.glob(os.path.join(base, "heart_disease__*")))
    return hits[-1] if hits else os.path.join(base, "heart_disease")


CACHE = _cache_root()
os.chdir(ROOT)  # dataset paths in yaml are relative
DS = "heart_disease"
BINS = 8
ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
VARIANTS = [("MID_alpha=%.2f" % a, "MID", a) for a in ALPHAS] + [("MIQ", "MIQ", None)]


# --------------------------------------------------------------------------
# mutual information (identical discretisation / estimator to _mrmr_example.py)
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
    h2, _, _ = np.histogram2d(
        a, b, bins=(np.arange(a.max() + 2), np.arange(b.max() + 2)))
    pxy = h2 / n
    px, py = ha / n, hb / n
    with np.errstate(divide="ignore", invalid="ignore"):
        mi = np.nansum(pxy * np.log(pxy / (px[:, None] * py[None, :] + 1e-12)))
    return max(float(mi), 0.0)


def mi_stats(X, y, ranges=None):
    """I(x_i;y) and symmetric I(x_i;x_j), equal-width 8-bin discretisation."""
    p = X.shape[1]
    yd = discretize(y.astype(float), bins=2)
    if ranges is None:
        Xd = np.column_stack([discretize(X[:, i]) for i in range(p)])
    else:
        Xd = np.column_stack([
            discretize(X[:, i], lo=ranges[0][i], hi=ranges[1][i])
            for i in range(p)])
    Ixy = np.array([mutual_info(Xd[:, i], yd) for i in range(p)])
    Ixx = np.zeros((p, p))
    for i in range(p):
        for j in range(i + 1, p):
            v = mutual_info(Xd[:, i], Xd[:, j])
            Ixx[i, j] = Ixx[j, i] = v
    return Ixy, Ixx


def h_score(subset, Ixy, Ixx, alpha, mode):
    """Subset-level criterion, vectorised over rows of `subset` (q,k) or (1,k)."""
    s = np.atleast_2d(np.asarray(subset, dtype=int))
    q, k = s.shape
    rel = Ixy[s].mean(axis=1)
    red = np.zeros(q)
    for r in range(q):
        ss = s[r]
        pairs = np.array([(ss[i], ss[j])
                          for i in range(k) for j in range(i + 1, k)])
        if len(pairs):
            red[r] = Ixx[pairs[:, 0], pairs[:, 1]].mean()
    if mode == "MIQ":
        return rel / (red + 1e-12)
    return rel - alpha * red


# --------------------------------------------------------------------------
def load_blocks():
    """q=200 random subsets and their 5-model mean accuracy, per k."""
    blocks = {}
    for fn in sorted(os.listdir(os.path.join(CACHE, "subsets"))):
        if not (fn.startswith("classification_k") and fn.endswith("_q200_s42.npy")):
            continue
        k = int(fn.split("_k")[1].split("_q")[0])
        subs = np.load(os.path.join(CACHE, "subsets", fn))
        # one (q,) array per model: stack all five into (q, n_models)
        cand = sorted(glob.glob(os.path.join(
            CACHE, "baseline", "classification_k%d_q200_s42_*.npy" % k)))
        if not cand:
            print("[warn] baseline missing for k=%d, skipped" % k)
            continue
        acc_mat = np.column_stack([np.load(f).reshape(-1) for f in cand])
        blocks[k] = (subs, acc_mat.mean(axis=1), acc_mat)
    return blocks


def greedy_select(Ixy, Ixx, k, alpha, mode):
    """Forward mRMR: at each step take j maximising h(S u {j})."""
    p = len(Ixy)
    S = []
    for _ in range(k):
        cand = [j for j in range(p) if j not in S]
        vals = [h_score(np.array([S + [j]]), Ixy, Ixx, alpha, mode)[0]
                for j in cand]
        S.append(cand[int(np.argmax(vals))])
    return np.asarray(S, dtype=int)


def exhaustive_select(Ixy, Ixx, k, alpha, mode):
    p = len(Ixy)
    best, best_v = None, -np.inf
    for c in itertools.combinations(range(p), k):
        v = h_score(np.array([c]), Ixy, Ixx, alpha, mode)[0]
        if v > best_v:
            best_v, best = v, c
    return np.asarray(best, dtype=int)


def subset_accuracy(exp, S):
    """Per-model OA on the selected subset, in production model order."""
    d = exp.ds
    vals = []
    for name, m in exp.models.items():
        m.fit(d.X_train[:, S], d.y_train)
        vals.append(accuracy_score(d.y_test, m.predict(d.X_test[:, S])))
    return np.asarray(vals)


def rbp_production(fs_vals, acc_mat):
    """Production RBP: per-model mid-rank percentile, then average over models."""
    q = acc_mat.shape[0]
    pct = []
    for c in range(acc_mat.shape[1]):
        dist = np.sort(acc_mat[:, c])
        x = fs_vals[c]
        less = np.searchsorted(dist, x, side="left")
        lesseq = np.searchsorted(dist, x, side="right")
        pct.append(100.0 * (less + 0.5 * (lesseq - less)) / q)
    return float(np.mean(pct))


def rbp_pooled(ta_mean, acc_mean):
    """Simplified variant: percentile of the 5-model mean in the pooled means."""
    lo = np.sum(acc_mean < ta_mean)
    eq = np.sum(np.isclose(acc_mean, ta_mean))
    return 100.0 * (lo + 0.5 * eq) / len(acc_mean)


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true",
                    help="only verify that full-MI CAC reproduces Table T6")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    cfg = Config()
    exp = make_exp(cfg, DS)
    d = exp.ds
    print("X_train=%s X_test=%s | models=%s" %
          (d.X_train.shape, d.X_test.shape, list(exp.models)), flush=True)

    Xtr = np.asarray(d.X_train)
    ytr = np.asarray(d.y_train)
    Xte = np.asarray(d.X_test)
    yte = np.asarray(d.y_test)
    Xall = np.vstack([Xtr, Xte])
    yall = np.concatenate([ytr, yte])
    p = Xtr.shape[1]
    print("p=%d  n_train=%d n_test=%d" % (p, len(ytr), len(yte)), flush=True)

    blocks = load_blocks()
    print("k levels (q=200): %s" % sorted(blocks), flush=True)

    # MI estimates: full (T6 protocol) and train-only (leakage-free)
    Ixy_f, Ixx_f = mi_stats(Xall, yall)
    lo, hi = Xtr.min(axis=0), Xtr.max(axis=0)
    Ixy_t, Ixx_t = mi_stats(Xtr, ytr, ranges=(lo, hi))
    print("Ixy full [%.4f,%.4f] | train [%.4f,%.4f]" %
          (Ixy_f.min(), Ixy_f.max(), Ixy_t.min(), Ixy_t.max()), flush=True)
    print("Ixy full-vs-train Spearman = %.4f" %
          spearmanr(Ixy_f, Ixy_t).statistic, flush=True)

    mi_sources = {"full": (Ixy_f, Ixx_f), "train": (Ixy_t, Ixx_t)}

    # ---- probe: reproduce T6 exactly -------------------------------------
    t6 = pd.read_csv(os.path.join(ROOT, "paper", "supplementary",
                                 "supplementary_table_T6_mRMR_hyperparameter_CAC.csv"))
    rec = []
    for k, (subs, acc, _mat) in sorted(blocks.items()):
        for name, mode, alpha in VARIANTS:
            h = h_score(subs, Ixy_f, Ixx_f, alpha if alpha is not None else 0.0, mode)
            rec.append({"FSR_k": k, "variant": name,
                        "CAC_recomputed": spearmanr(h, acc).statistic})
    chk = pd.DataFrame(rec).merge(t6, on=["FSR_k", "variant"], how="inner")
    dmax = (chk.CAC_recomputed - chk.CAC).abs().max()
    print("\n[probe] T6 reproduction: n=%d max|diff|=%.3g" % (len(chk), dmax),
          flush=True)
    if a.probe:
        print(chk[["FSR_k", "variant", "CAC", "CAC_recomputed"]]
              .head(10).round(6).to_string(index=False))
        return
    if dmax > 1e-9:
        raise RuntimeError("T6 reproduction failed (max|diff|=%.3g)" % dmax)

    # ---- main: CAC + actually selected subset accuracy -------------------
    rows = []
    for src, (Ixy, Ixx) in mi_sources.items():
        for sel_name, fn in (("greedy", greedy_select),
                             ("exhaustive", exhaustive_select)):
            for k, (subs, baseline_acc, acc_mat) in sorted(blocks.items()):
                for name, mode, alpha in VARIANTS:
                    al = alpha if alpha is not None else 0.0
                    h = h_score(subs, Ixy, Ixx, al, mode)
                    cac = spearmanr(h, baseline_acc).statistic
                    S = fn(Ixy, Ixx, k, al, mode)
                    vals = subset_accuracy(exp, S)
                    ta = float(vals.mean())
                    rows.append({
                        "mi_source": src, "selector": sel_name, "k": k,
                        "variant": name, "mode": mode,
                        "alpha": alpha if alpha is not None else np.nan,
                        "CAC": cac, "TA": ta,
                        "RBP": rbp_production(vals, acc_mat),
                        "RBP_pooled": rbp_pooled(ta, baseline_acc),
                        "subset": ",".join(map(str, S.tolist())),
                    })
            print("  %-9s %-10s done (last k=%d)" % (src, sel_name, k), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "mrmr_alpha_accuracy.csv"), index=False,
              encoding="utf-8")

    # ---- summary: cross-k means and CAC<->TA agreement -------------------
    summ = []
    for (src, sel), g in df.groupby(["mi_source", "selector"]):
        m = g.groupby("variant", as_index=False)[["CAC", "TA", "RBP"]].mean()
        m["mi_source"], m["selector"] = src, sel
        summ.append(m)
    summ = pd.concat(summ, ignore_index=True)
    summ.to_csv(os.path.join(OUT, "summary_by_variant.csv"), index=False,
                encoding="utf-8")

    print("\n=== CAC vs TA across 8 variants (cross-k mean) ===", flush=True)
    for (src, sel), g in summ.groupby(["mi_source", "selector"]):
        rho = spearmanr(g.CAC, g.TA).statistic
        print("%-6s %-10s rho=%+.3f | best CAC=%s (%.3f), best TA=%s (%.4f)" %
              (src, sel, rho,
               g.loc[g.CAC.idxmax(), "variant"], g.CAC.max(),
               g.loc[g.TA.idxmax(), "variant"], g.TA.max()), flush=True)
    print("\n=== detail (train MI / greedy) ===", flush=True)
    print(summ[(summ.mi_source == "train") & (summ.selector == "greedy")]
          [["variant", "CAC", "TA", "RBP"]].round(4).to_string(index=False))
    print("\nDONE -> %s" % OUT, flush=True)


if __name__ == "__main__":
    main()
