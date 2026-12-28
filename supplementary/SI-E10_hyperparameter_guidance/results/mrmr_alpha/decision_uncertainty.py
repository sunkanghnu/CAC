"""Measurement-noise audit for the k=8 full-landscape decision readout.

Two issues are checked with no new model class and no new search:

1. Column-order sensitivity. Production a(S) (the q=200 baseline cache) is
   defined on SORTED feature indices. The original T6 table passed the
   selection-order array from greedy_select() to subset_accuracy(), so the
   same feature SET can yield a different 5-model OA (RFC/DST use an RNG that
   depends on column position).  We reproduce both numbers explicitly.

2. Paired bootstrap over the 179 test samples for each key Delta in a.  With
   n_test=179 and 5 models, a single model/sample flip changes the reported
   mean by 1/(179*5)=0.001117; the whole "improvement" is only a few such
   flips, so a CI is mandatory before calling any Delta a gain.
"""
from __future__ import annotations
import itertools
import os
import sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
NM = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, NM)
import mrmr_alpha_accuracy as M  # noqa: E402

K, P = 8, 13
B = 20000
SEED = 20261114


def correctness(exp, Xtr, ytr, Xte, yte, S):
    """(n_test,) per-sample correctness averaged over the 5 models."""
    out = np.zeros(len(yte))
    for _name, m in exp.models.items():
        m.fit(Xtr[:, S], ytr)
        out += (m.predict(Xte[:, S]) == yte).astype(float)
    return out / len(exp.models)


def main():
    cfg = M.Config()
    exp = M.make_exp(cfg, M.DS)
    d = exp.ds
    Xtr, ytr = np.asarray(d.X_train), np.asarray(d.y_train)
    Xte, yte = np.asarray(d.X_test), np.asarray(d.y_test)
    S_all = np.array(list(itertools.combinations(range(P), K)), dtype=int)

    res = pd.read_csv(os.path.join(HERE, "full_landscape_k8.csv"))
    print("n_test=%d  one model/sample flip = %.6f in mean OA"
          % (len(yte), 1.0 / (len(yte) * len(exp.models))), flush=True)

    # ---- 1. column-order audit on the alpha=1.00 full/greedy subset -------
    base_set = np.array([1, 2, 5, 6, 8, 10, 11, 12])
    t6_order = np.array([12, 11, 8, 6, 2, 10, 1, 5])
    a_sorted = correctness(exp, Xtr, ytr, Xte, yte, base_set).mean()
    a_t6 = correctness(exp, Xtr, ytr, Xte, yte, t6_order).mean()
    print("\n[column order] same feature set {1,2,5,6,8,10,11,12}")
    print("  sorted (production a(S) definition) = %.6f" % a_sorted)
    print("  T6 greedy selection order           = %.6f" % a_t6)
    print("  |difference| = %.6f  (T6 table full/greedy a=1.00 = 0.811173, "
          "full/exhaustive = 0.806704)" % abs(a_sorted - a_t6), flush=True)

    # ---- key subsets from the pre-registered decision table ---------------
    def get(src, alpha, strategy):
        r = res[(res.mi_source == src) & (np.isclose(res.alpha, alpha)) &
                (res.strategy == strategy)].iloc[0]
        return np.array([int(x) for x in str(r.subset).split(",")]), float(r.a)

    pairs = []
    for src, alpha, strategy in [
        ("full", 0.25, "h_top50_cv"),
        ("full", 0.50, "h_top20_cv"),
        ("train", 0.25, "h_top10_cv"),
    ]:
        pairs.append(("%s/a=%.2f/%s" % (src, alpha, strategy),
                      *get(src, alpha, strategy)))
    s_oracle, a_oracle = get("full", 0.25, "ORACLE_a_test (upper bound)")
    pairs.append(("ORACLE_a_test", s_oracle, a_oracle))
    s_base, a_base = get("full", 1.00, "greedy_h")
    pairs.append(("baseline full/a=1.00/greedy_h", s_base, a_base))
    # also the T6 greedy order as an alternative baseline
    pairs.append(("baseline T6 full/a=1.00/greedy (selection order)",
                  t6_order, a_t6))

    # ---- 2. paired bootstrap over test samples ----------------------------
    rng = np.random.default_rng(SEED)
    c = {name: correctness(exp, Xtr, ytr, Xte, yte, S)
         for name, S, _ in pairs}
    n = len(yte)
    idx = rng.integers(0, n, size=(B, n))
    c_base = c["baseline full/a=1.00/greedy_h"]
    rows = []
    print("\n[paired bootstrap] reference = baseline full/a=1.00/greedy_h "
          "(sorted, a=%.6f)" % c_base.mean(), flush=True)
    for name, S, a_rep in pairs:
        if name.startswith("baseline"):
            continue
        diff = c[name] - c_base
        boot = diff[idx].mean(axis=1)
        lo, hi = np.quantile(boot, [0.025, 0.975])
        rows.append(dict(comparison=name, a=a_rep,
                         delta_point=float(diff.mean()),
                         ci_low=float(lo), ci_high=float(hi),
                         p_two_sided=float(min(1.0, 2 * min(
                             (boot <= 0).mean(), (boot >= 0).mean()))),
                         subset=",".join(map(str, S))))
        print("  %-46s a=%.4f  delta=%+.4f  CI[%+.4f,%+.4f]  p=%.3f"
              % (name, a_rep, diff.mean(), lo, hi, rows[-1]["p_two_sided"]),
              flush=True)
    # ---- 3. the user's actual question: WITHIN a fixed (source, alpha),
    #        can a smarter search lift TA above plain greedy_h? -------------
    within = [
        ("full", 0.25, "h_top50_cv"),
        ("full", 0.50, "h_top20_cv"),
        ("train", 0.25, "h_top10_cv"),
        ("train", 0.50, "greedy_h"),
    ]
    print("\n[within-alpha] fixed criterion, search only changes", flush=True)
    wrows = []
    for src, alpha, strategy in within:
        s_g, a_g = get(src, alpha, "greedy_h")
        s_b, a_b = get(src, alpha, strategy)
        key_g = "%s/a=%.2f/greedy_h" % (src, alpha)
        key_b = "%s/a=%.2f/%s" % (src, alpha, strategy)
        if key_g not in c:
            c[key_g] = correctness(exp, Xtr, ytr, Xte, yte, s_g)
        if key_b not in c:
            c[key_b] = correctness(exp, Xtr, ytr, Xte, yte, s_b)
        diff = c[key_b] - c[key_g]
        boot = diff[idx].mean(axis=1)
        lo, hi = np.quantile(boot, [0.025, 0.975])
        rec = dict(mi_source=src, alpha=alpha, strategy=strategy,
                   a_greedy=a_g, a_best=a_b, delta=float(diff.mean()),
                   ci_low=float(lo), ci_high=float(hi),
                   p_two_sided=float(min(1.0, 2 * min(
                       (boot <= 0).mean(), (boot >= 0).mean()))))
        wrows.append(rec)
        print("  %-5s a=%.2f  greedy %.4f -> %-12s %.4f  delta=%+.4f "
              "CI[%+.4f,%+.4f] p=%.3f"
              % (src, alpha, a_g, strategy, a_b, rec["delta"], lo, hi,
                 rec["p_two_sided"]), flush=True)
    pd.DataFrame(wrows).to_csv(
        os.path.join(HERE, "decision_uncertainty_within_alpha.csv"),
        index=False)
    out = pd.DataFrame(rows)
    path = os.path.join(HERE, "decision_uncertainty.csv")
    out.to_csv(path, index=False)
    print("\n-> %s" % path, flush=True)


if __name__ == "__main__":
    main()
