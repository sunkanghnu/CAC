"""Full-landscape enumeration: can a smarter search turn a high CAC into a
higher TA at the alpha that maximises CAC?

k=8, Heart Disease (p=13) => the entire subset space is enumerable
(C(13,8)=1287), so a(S) (5-model mean test OA) is known exactly and a strict
oracle upper bound is available.  Nothing in experiment/cache or
experiment/results is modified.

Stages:
  1. enumerate a(S) for every subset, cached to .npy (resumable)
  2. vectorised h(S) for alpha in {0.25, 0.50, 1.00} x MI source
     {full = T6 protocol, train = leakage-free}
  3. pre-registered search strategies, all scored on the exact landscape:
     random baseline / greedy_h / argmax_h / h_top{5,10,20,50}_cv /
     beam10_cv / swap_h ; oracle (a_test) is an upper bound, NOT a method
  4. readout: at the CAC-maximising alpha, can any strategy beat the classical
     alpha=1.00 greedy baseline?

The in-pool discriminator (cv) uses 5-fold StratifiedKFold on the TRAIN split
only. It is legitimate but makes the procedure a hybrid; it is reported
separately and never as "CAC alone works".
"""
from __future__ import annotations

import argparse
import itertools
import os
import sys
import time
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold

HERE = os.path.dirname(os.path.abspath(__file__))
NM = os.path.dirname(HERE)
sys.path.insert(0, NM)
import mrmr_alpha_accuracy as M  # noqa: E402 (chdir into experiment/, Config)

K = 8
ALPHAS = [0.25, 0.50, 1.00]
ACC_PATH = os.path.join(HERE, "full_landscape_acc_k8.npy")
SUB_PATH = os.path.join(HERE, "full_landscape_subsets_k8.npy")
OUT_CSV = os.path.join(HERE, "full_landscape_k8.csv")


def h_all(S, Ixy, Ixx, alpha, mode="MID"):
    """Vectorised subset-level mRMR criterion; identical to M.h_score."""
    S = np.atleast_2d(np.asarray(S, dtype=int))
    rel = Ixy[S].mean(axis=1)
    if S.shape[1] < 2:
        # No feature pair => zero redundancy, exactly as production h_score.
        # A naive mean over an empty selection yields NaN and silently breaks
        # the first step of greedy/beam search (argmax over all-NaN -> index 0).
        red = np.zeros(S.shape[0])
    else:
        i, j = np.triu_indices(S.shape[1], 1)
        red = Ixx[S[:, i], S[:, j]].mean(axis=1)
    if mode == "MIQ":
        return rel / (red + 1e-12)
    return rel - alpha * red


def test_acc(exp, Xtr, ytr, Xte, yte, S):
    vals = []
    for _name, m in exp.models.items():
        m.fit(Xtr[:, S], ytr)
        vals.append(accuracy_score(yte, m.predict(Xte[:, S])))
    return np.asarray(vals)


def cv_score(exp, Xtr, ytr, S, folds=5):
    """In-pool discriminator: TRAIN split only (no test labels)."""
    Xs = Xtr[:, S]
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
    vals = []
    for tri, vai in skf.split(Xs, ytr):
        for _name, m in exp.models.items():
            m.fit(Xs[tri], ytr[tri])
            vals.append(accuracy_score(ytr[vai], m.predict(Xs[vai])))
    return float(np.mean(vals))


def greedy_h(Ixy, Ixx, alpha, k, p):
    S = []
    for _ in range(k):
        cand = [j for j in range(p) if j not in S]
        vals = [h_all(np.array([S + [j]]), Ixy, Ixx, alpha)[0] for j in cand]
        S.append(cand[int(np.argmax(vals))])
    return np.array(sorted(S))


def beam_h(Ixy, Ixx, alpha, k, p, B=10):
    beams = [np.array([], dtype=int)]
    for _ in range(k):
        cand = []
        for b in beams:
            for j in range(p):
                if j in b:
                    continue
                s = np.sort(np.append(b, j))
                cand.append((float(h_all(np.array([s]), Ixy, Ixx, alpha)[0]), s))
        cand.sort(key=lambda z: -z[0])
        seen, out = set(), []
        for _v, s in cand:
            t = tuple(s)
            if t not in seen:
                seen.add(t)
                out.append(s)
            if len(out) >= B:
                break
        beams = out
    return beams


def swap_h(Ixy, Ixx, alpha, S0, p, max_iter=10):
    S = np.array(sorted(S0))
    cur = float(h_all(np.array([S]), Ixy, Ixx, alpha)[0])
    for _ in range(max_iter):
        best, bv = None, cur
        for a in range(len(S)):
            for j in range(p):
                if j in S:
                    continue
                T = np.array(sorted(np.append(np.delete(S, a), j)))
                v = float(h_all(np.array([T]), Ixy, Ixx, alpha)[0])
                if v > bv + 1e-12:
                    best, bv = T, v
        if best is None:
            break
        S, cur = best, bv
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true",
                    help="verify criterion/accuracy equivalence on q=200 overlap")
    ap.add_argument("--force", action="store_true", help="re-enumerate even if cached")
    a = ap.parse_args()

    cfg = M.Config()
    exp = M.make_exp(cfg, M.DS)
    d = exp.ds
    Xtr, ytr = np.asarray(d.X_train), np.asarray(d.y_train)
    Xte, yte = np.asarray(d.X_test), np.asarray(d.y_test)
    Xall, yall = np.vstack([Xtr, Xte]), np.concatenate([ytr, yte])
    p = Xtr.shape[1]
    assert p == 13 and K == 8
    print("p=%d n_train=%d n_test=%d models=%s" %
          (p, len(ytr), len(yte), list(exp.models)), flush=True)

    Ixy_f, Ixx_f = M.mi_stats(Xall, yall)
    Ixy_t, Ixx_t = M.mi_stats(Xtr, ytr, ranges=(Xtr.min(0), Xtr.max(0)))
    mi_sources = {"full": (Ixy_f, Ixx_f), "train": (Ixy_t, Ixx_t)}
    blocks = M.load_blocks()
    subs_q, acc_q_mean, acc_mat_q = blocks[K]

    S_all = np.array(list(itertools.combinations(range(p), K)), dtype=int)
    lookup = {tuple(row): i for i, row in enumerate(S_all)}
    n = len(S_all)
    print("full landscape: %d subsets" % n, flush=True)

    # ---- probe: verify h_all == M.h_score and test_acc == cached baseline ----
    if a.probe:
        for i in range(5):
            d1 = abs(h_all(S_all[i:i + 1], Ixy_f, Ixx_f, 0.25)[0]
                     - M.h_score(S_all[i], Ixy_f, Ixx_f, 0.25, "MID")[0])
            assert d1 < 1e-12, (i, d1)
        qmap = {tuple(sorted(r)): acc_mat_q[i] for i, r in enumerate(subs_q)}
        probe_S = np.array(sorted({tuple(sorted(r)) for r in subs_q}), dtype=int)
        t0 = time.time()
        diffs = []
        for i, S in enumerate(probe_S):
            v = test_acc(exp, Xtr, ytr, Xte, yte, S)
            diffs.append(np.abs(v - qmap[tuple(S)]).max())
            if (i + 1) % 50 == 0:
                print("  probe %d/%d  %.1fs" % (i + 1, len(probe_S),
                                               time.time() - t0), flush=True)
        el = time.time() - t0
        print("[probe] h_all vs M.h_score OK; q=200 overlap=%d subsets, "
              "max|acc diff|=%.3g, %.1fs elapsed" %
              (len(probe_S), max(diffs), el), flush=True)
        print("[probe] estimated full enumeration: %.1f min" %
              (el / len(probe_S) * n / 60), flush=True)
        return

    # ---- stage 1: exact accuracy landscape (cached, resumable) -------------
    if os.path.exists(ACC_PATH) and not a.force:
        acc_all = np.load(ACC_PATH)
        assert acc_all.shape == (n, len(exp.models))
        print("[stage1] loaded %s" % ACC_PATH, flush=True)
    else:
        t0 = time.time()
        acc_all = np.empty((n, len(exp.models)))
        for i, S in enumerate(S_all):
            acc_all[i] = test_acc(exp, Xtr, ytr, Xte, yte, S)
            if (i + 1) % 200 == 0:
                print("  stage1 %d/%d  %.1fs" % (i + 1, n, time.time() - t0),
                      flush=True)
        # np.save appends ".npy" unless the path already ends with it;
        # keep the suffix explicit so the atomic replace targets a real file.
        np.save(ACC_PATH + ".tmp.npy", acc_all)
        os.replace(ACC_PATH + ".tmp.npy", ACC_PATH)
        np.save(SUB_PATH + ".tmp.npy", S_all)
        os.replace(SUB_PATH + ".tmp.npy", SUB_PATH)
        print("[stage1] done %.1fs -> %s" % (time.time() - t0, ACC_PATH),
              flush=True)
    a_mean = acc_all.mean(axis=1)
    a_oracle = int(np.argmax(a_mean))
    pct = lambda v: 100.0 * (np.sum(a_mean < v)
                             + 0.5 * np.sum(np.isclose(a_mean, v))) / n
    print("[landscape] a: min %.4f mean %.4f max %.4f (oracle subset %s)" %
          (a_mean.min(), a_mean.mean(), a_mean.max(),
           ",".join(map(str, S_all[a_oracle]))), flush=True)

    # ---- stage 2/3: criteria + pre-registered strategies -------------------
    rows = []
    for src, (Ixy, Ixx) in mi_sources.items():
        for alpha in ALPHAS:
            h = h_all(S_all, Ixy, Ixx, alpha)
            order = np.argsort(-h)
            rho_land = spearmanr(h, a_mean).statistic
            pear_land = pearsonr(h, a_mean).statistic
            cac_q = spearmanr(h_all(subs_q, Ixy, Ixx, alpha),
                              acc_q_mean).statistic
            top50 = [int(i) for i in order[:50]]
            finals = beam_h(Ixy, Ixx, alpha, K, p, B=10)
            beam_idx = [lookup[tuple(s)] for s in finals]
            need_cv = sorted(set(top50) | set(beam_idx))
            cv_cache = {}
            t0 = time.time()
            for c, i in enumerate(need_cv):
                cv_cache[i] = cv_score(exp, Xtr, ytr, S_all[i])
                if (c + 1) % 20 == 0:
                    print("  cv %s a=%.2f %d/%d" % (src, alpha, c + 1,
                                                    len(need_cv)), flush=True)
            print("  [%s a=%.2f] cv done %.1fs | CAC(q200)=%.4f "
                  "rho_land=%.4f" % (src, alpha, time.time() - t0, cac_q,
                                     rho_land), flush=True)

            idx_greedy = lookup[tuple(greedy_h(Ixy, Ixx, alpha, K, p))]
            idx_swap = lookup[tuple(swap_h(Ixy, Ixx, alpha,
                                           S_all[idx_greedy], p))]
            strat = {
                "greedy_h": idx_greedy,
                "argmax_h": int(order[0]),
                "swap_h": idx_swap,
            }
            for m in (5, 10, 20, 50):
                strat["h_top%d_cv" % m] = max(top50[:m], key=lambda i: cv_cache[i])
            strat["beam10_cv"] = max(beam_idx, key=lambda i: cv_cache[i])

            common = dict(mi_source=src, alpha=alpha, CAC_q200=cac_q,
                          rho_landscape=rho_land, pearson_landscape=pear_land,
                          a_random_mean=a_mean.mean(), a_oracle=a_mean.max(),
                          oracle_subset=",".join(map(str, S_all[a_oracle])))
            for name, i in strat.items():
                rows.append(dict(**common, strategy=name, a=a_mean[i],
                                 a_percentile=pct(a_mean[i]), h=h[i],
                                 subset=",".join(map(str, S_all[i]))))
            rows.append(dict(**common, strategy="ORACLE_a_test (upper bound)",
                             a=a_mean[a_oracle],
                             a_percentile=pct(a_mean[a_oracle]),
                             h=h[a_oracle],
                             subset=",".join(map(str, S_all[a_oracle]))))
            rows.append(dict(**common, strategy="h_top20_best_in_landscape",
                             a=a_mean[top50[:20]].max(),
                             a_percentile=pct(a_mean[top50[:20]].max()),
                             h=np.nan, subset=""))
            pd.DataFrame(rows).to_csv(OUT_CSV + ".tmp", index=False)
            os.replace(OUT_CSV + ".tmp", OUT_CSV)

    out = pd.DataFrame(rows)
    out.to_csv(OUT_CSV, index=False)
    print("\n=== main readout ===", flush=True)
    for src in mi_sources:
        base = out[(out.mi_source == src) & (out.alpha == 1.00)
                   & (out.strategy == "greedy_h")].a.iloc[0]
        print("\n[%s] classical alpha=1.00 greedy_h a=%.4f" % (src, base),
              flush=True)
        sub = out[(out.mi_source == src) &
                  (~out.strategy.str.startswith("ORACLE")) &
                  (out.strategy != "h_top20_best_in_landscape")]
        for alpha in ALPHAS:
            g = sub[sub.alpha == alpha]
            best = g.loc[g.a.idxmax()]
            print("  alpha=%.2f  CAC=%.3f  greedy=%.4f  BEST=%s a=%.4f "
                  "(delta vs baseline %+.4f)" %
                  (alpha, g.CAC_q200.iloc[0],
                   g[g.strategy == "greedy_h"].a.iloc[0],
                   best.strategy, best.a, best.a - base), flush=True)
    print("\nDONE -> %s" % OUT_CSV, flush=True)


if __name__ == "__main__":
    main()
