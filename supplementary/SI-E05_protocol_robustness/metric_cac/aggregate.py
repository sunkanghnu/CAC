"""Aggregate the 2026-12-06 per-dataset CAC tables into one archive.

Produces, under results/metric_cac/:
    cac_metrics_unit.csv          one row per (dataset, method, k, model, metric)
    cac_metrics_gap.csv           method-level CAC per metric + OA gaps
    cac_metrics_dataset.csv       dataset-level means and rank agreement
    metric_agreement_summary.csv  OA vs each alternative, cell and method level
README.md is not written here; see the run notes.
"""
from __future__ import annotations

import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# Locate experiment/ after moving this package to experiment/supplementary/.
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
PROJECT_ROOT = _find_experiment_root(HERE)
EXP_DIR = PROJECT_ROOT
if EXP_DIR not in sys.path:
    sys.path.insert(0, EXP_DIR)

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

BASE = os.path.dirname(HERE)
NEW = os.path.join(BASE, "results", "metric_cac")
METRICS = ["OA", "bACC", "F1", "macroF1", "AUROC"]


def main():
    parts = [pd.read_csv(p) for p in sorted(glob.glob(os.path.join(NEW, "_unit", "*__unit.csv")))]
    u = pd.concat(parts, ignore_index=True)
    u.to_csv(os.path.join(NEW, "cac_metrics_unit.csv"), index=False)

    wide = u.pivot_table(index=["dataset", "method", "k", "model"], columns="metric",
                         values="cac", aggfunc="mean").reset_index()
    # method level: mean over k and models
    pts = (wide.groupby(["dataset", "method"], as_index=False)[METRICS].mean())
    pts["gap_oa_minus_bacc"] = pts["OA"] - pts["bACC"]
    pts["gap_oa_minus_macrof1"] = pts["OA"] - pts["macroF1"]
    pts = pts.rename(columns={m: "cac_" + m.lower() for m in METRICS})
    pts.to_csv(os.path.join(NEW, "cac_metrics_gap.csv"), index=False)

    # dataset level
    rows = []
    for ds, g in pts.groupby("dataset"):
        row = {"dataset": ds, "n_method": len(g),
               "cac_oa": g.cac_oa.mean(), "cac_bacc": g.cac_bacc.mean(),
               "cac_f1": g.cac_f1.mean(), "cac_macrof1": g.cac_macrof1.mean(),
               "gap_bacc": (g.cac_oa - g.cac_bacc).mean(),
               "gap_macrof1": (g.cac_oa - g.cac_macrof1).mean()}
        for label, col in (("bacc", "cac_bacc"), ("macrof1", "cac_macrof1")):
            ok = np.isfinite(g.cac_oa) & np.isfinite(g[col])
            row["rho_oa_" + label] = spearmanr(g.cac_oa[ok], g[col][ok])[0]
        rows.append(row)
    ds = pd.DataFrame(rows).sort_values("gap_macrof1")
    ds.to_csv(os.path.join(NEW, "cac_metrics_dataset.csv"), index=False)

    # agreement, computed on cells and on method means
    agree = []
    cells = wide.copy()
    meth = (wide.groupby(["dataset", "method"], as_index=False)[METRICS].mean())
    for level, frame in (("cell", cells), ("method", meth)):
        for label in ("bACC", "F1", "macroF1", "AUROC"):
            ok = np.isfinite(frame["OA"]) & np.isfinite(frame[label])
            rho, p = (spearmanr(frame["OA"][ok], frame[label][ok])
                      if ok.sum() >= 3 else (np.nan, np.nan))
            agree.append({"level": level, "metric_a": "OA", "metric_b": label,
                          "rho": rho, "p": p, "n": int(ok.sum())})
    pd.DataFrame(agree).to_csv(os.path.join(NEW, "metric_agreement_summary.csv"), index=False)

    print("unit rows      :", len(u))
    print("datasets       :", u.dataset.nunique(), "methods:", u.method.nunique())
    print("cells per metric:", (u.groupby("metric").size() / len(METRICS)).astype(int).to_dict())
    print("\n" + ds.to_string(index=False, float_format=lambda v: "%.3f" % v))
    print("\n" + pd.DataFrame(agree).to_string(index=False, float_format=lambda v: "%.3f" % v))


if __name__ == "__main__":
    main()
