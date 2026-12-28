"""Decision-level readout for the mRMR alpha case study.

Question (Reviewer #3, "Nice touches", and Major E): if alpha is tuned so that
CAC is maximised, does the accuracy of the subset mRMR actually selects improve?

Zero recomputation: aggregates only the existing 192-unit table produced by
mrmr_alpha_accuracy.py. No production cache or result is touched.
"""
from __future__ import annotations

import os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "mrmr_alpha_accuracy.csv")
BASE = "MID_alpha=1.00"          # classical mRMR (MID, alpha = 1)
EPS = 1e-12

df = pd.read_csv(SRC)
assert len(df) == 192, "expected 192 units, got %d" % len(df)


def boot_ci(x, B=20000, seed=20261113):
    """Percentile CI for the mean of a small paired sample (the 6 k levels)."""
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    draws = x[rng.integers(0, x.size, size=(B, x.size))].mean(axis=1)
    return np.percentile(draws, [2.5, 97.5])


def summarise(d, label):
    dt, dr = d["dTA"].to_numpy(), d["dRBP"].to_numpy()
    lo, hi = boot_ci(dt)
    return dict(
        scope=label, n_units=len(d),
        mean_dTA=round(dt.mean(), 6), ci_lo=round(lo, 6), ci_hi=round(hi, 6),
        n_pos=int((dt > EPS).sum()), n_neg=int((dt < -EPS).sum()),
        n_tie=int((np.abs(dt) <= EPS).sum()),
        min_dTA=round(dt.min(), 6), max_dTA=round(dt.max(), 6),
        mean_dRBP=round(dr.mean(), 4),
        hit_TA_argmax=int(d["hit_ta_argmax"].sum()),
    )


# --- A. decision per (mi_source, selector, k): choose alpha with max CAC -----
recs = []
for (mi, sel, k), g in df.groupby(["mi_source", "selector", "k"]):
    best = g.loc[g["CAC"].idxmax()]
    base = g.loc[g["variant"] == BASE].iloc[0]
    orac = g.loc[g["TA"].idxmax()]
    rho, p = spearmanr(g["CAC"], g["TA"])
    recs.append(dict(
        mi_source=mi, selector=sel, k=k,
        cac_best_variant=best["variant"], CAC_best=best["CAC"],
        TA_at_CAC_best=best["TA"], RBP_at_CAC_best=best["RBP"],
        TA_at_alpha1=base["TA"], RBP_at_alpha1=base["RBP"],
        dTA=best["TA"] - base["TA"], dRBP=best["RBP"] - base["RBP"],
        TA_oracle_variant=orac["variant"], TA_oracle=orac["TA"],
        CAC_at_TA_oracle=orac["CAC"],
        hit_ta_argmax=bool(best["variant"] == orac["variant"]),
        rho_CAC_TA_within_k=rho, p_rho=p,
    ))
dec = pd.DataFrame(recs).sort_values(["mi_source", "selector", "k"])

# --- B. pooled summaries (6 k levels are the paired units) ------------------
rows = []
for (mi, sel), g in dec.groupby(["mi_source", "selector"]):
    rows.append(summarise(g, "per-k argmax CAC | %s/%s" % (mi, sel)))
rows.append(summarise(dec[dec.mi_source == "full"],
                      "per-k argmax CAC | full (T6 original)"))
rows.append(summarise(dec[dec.mi_source == "train"],
                      "per-k argmax CAC | train (leakage-free MI)"))
rows.append(summarise(dec, "per-k argmax CAC | ALL"))

# --- C. global (k-averaged) argmax: the reading used in V3 para 472 ---------
avg = df.groupby(["mi_source", "selector", "variant"], as_index=False)[
    ["CAC", "TA", "RBP"]].mean()
for (mi, sel), g in avg.groupby(["mi_source", "selector"]):
    b = g.loc[g["CAC"].idxmax()]
    base = g.loc[g["variant"] == BASE].iloc[0]
    orac = g.loc[g["TA"].idxmax()]
    rho, p = spearmanr(g["CAC"], g["TA"])
    lo, hi = boot_ci([df[(df.mi_source == mi) & (df.selector == sel) &
                         (df.k == k) & (df.variant == b["variant"])]["TA"].iloc[0]
                      - df[(df.mi_source == mi) & (df.selector == sel) &
                           (df.k == k) & (df.variant == BASE)]["TA"].iloc[0]
                      for k in sorted(df.k.unique())])
    rows.append(dict(
        scope="k-averaged argmax CAC | %s/%s -> %s" % (mi, sel, b["variant"]),
        n_units=6, mean_dTA=round(b["TA"] - base["TA"], 6),
        ci_lo=round(lo, 6), ci_hi=round(hi, 6),
        n_pos=np.nan, n_neg=np.nan, n_tie=np.nan,
        min_dTA=np.nan, max_dTA=np.nan,
        mean_dRBP=round(b["RBP"] - base["RBP"], 4),
        hit_TA_argmax=int(b["variant"] == orac["variant"]),
    ))

# --- D. low-CAC tail: does a low CAC at least flag bad configurations? ------
for (mi, sel), g in df.groupby(["mi_source", "selector"]):
    for v in ["MIQ", "MID_alpha=1.50", "MID_alpha=2.00"]:
        d = []
        for k, gk in g.groupby("k"):
            d.append(gk.loc[gk.variant == v, "TA"].iloc[0]
                     - gk.loc[gk.variant == BASE, "TA"].iloc[0])
        lo, hi = boot_ci(d)
        rows.append(dict(
            scope="low-CAC tail | %s/%s %s" % (mi, sel, v), n_units=len(d),
            mean_dTA=round(np.mean(d), 6), ci_lo=round(lo, 6),
            ci_hi=round(hi, 6), n_pos=int(np.sum(np.array(d) > EPS)),
            n_neg=int(np.sum(np.array(d) < -EPS)),
            n_tie=int(np.sum(np.abs(np.array(d)) <= EPS)),
            min_dTA=round(min(d), 6), max_dTA=round(max(d), 6),
            mean_dRBP=np.nan, hit_TA_argmax=np.nan,
        ))

summ = pd.DataFrame(rows)

# --- E. exhaustive vs greedy: tests the "optimisation potential" claim ------
piv = df.pivot_table(index=["mi_source", "k", "variant"],
                     columns="selector", values="TA").reset_index()
piv["dTA_exh_minus_greedy"] = piv["exhaustive"] - piv["greedy"]
exh = dict(
    n_pairs=len(piv),
    mean_dTA=round(piv.dTA_exh_minus_greedy.mean(), 6),
    n_exhaustive_better=int((piv.dTA_exh_minus_greedy > EPS).sum()),
    n_worse=int((piv.dTA_exh_minus_greedy < -EPS).sum()),
    n_tie=int((piv.dTA_exh_minus_greedy.abs() <= EPS).sum()),
    ci=boot_ci(piv.dTA_exh_minus_greedy.to_numpy()).round(6).tolist(),
)

dec.to_csv(os.path.join(HERE, "cac_argmax_decision.csv"), index=False,
           encoding="utf-8")
summ.to_csv(os.path.join(HERE, "cac_argmax_summary.csv"), index=False,
            encoding="utf-8")

pd.set_option("display.width", 220)
print("=== A. per-unit decision (alpha chosen to maximise CAC) ===")
print(dec[["mi_source", "selector", "k", "cac_best_variant", "CAC_best",
           "TA_at_CAC_best", "TA_at_alpha1", "dTA", "dRBP",
           "TA_oracle_variant", "hit_ta_argmax", "rho_CAC_TA_within_k"]]
      .round(4).to_string(index=False))
print("\n=== B/C/D. summaries ===")
print(summ.to_string(index=False))
print("\n=== E. exhaustive minus greedy (tests V3 para 467 claim 3) ===")
print(exh)
print("\n=== within-unit CAC~TA rho sign count over 24 units ===")
r = dec.rho_CAC_TA_within_k
print("positive %d / negative %d / mean %.4f" %
      ((r > 0).sum(), (r < 0).sum(), r.mean()))
