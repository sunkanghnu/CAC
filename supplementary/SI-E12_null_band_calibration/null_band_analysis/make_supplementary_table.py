# -*- coding: utf-8 -*-
"""assemble the single table that carries the audit into the supplement.

English headers, one row per task x objective plus the pooled row, so the
table can be dropped into SI without reformatting.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

import null_band_lib as C

GROUPS = [("classification", "ACC", "Classification", "Accuracy"),
          ("clustering", "ACC", "Clustering", "Accuracy"),
          ("clustering", "ARI", "Clustering", "Adjusted Rand index"),
          ("clustering", "NMI", "Clustering", "Normalised mutual information"),
          ("regression", "ACC", "Regression", "1 - relative error")]


def _row(cells, cfg, label, objective, cells_label):
    band = cfg["analytic_band"]
    m = cells["band"].fillna(False) & cells["bh05"].fillna(False)
    return dict(
        Task=label, Objective=objective, Cells=cells_label,
        q=int(cfg["q"]),
        TieFractionMedian=round(float(cells["tie_frac_obj"].median()), 4),
        TieFractionMax=round(float(cells["tie_frac_obj"].max()), 4),
        AnalyticBand=round(band, 3),
        EmpiricalBandMedian=round(float(cells["c_emp"].median()), 4),
        EmpiricalBandP05=round(float(np.quantile(cells["c_emp"], 0.05)), 4),
        EmpiricalBandP95=round(float(np.quantile(cells["c_emp"], 0.95)), 4),
        BandSizeMedian=round(float(cells["level"].median()), 4),
        BandSizeP90=round(float(np.quantile(cells["level"], 0.90)), 4),
        BandSizeMax=round(float(cells["level"].max()), 4),
        DeclarationsAnalytic=int(cells["band_analytic"].sum()),
        DeclarationsEmpirical=int(cells["band_emp"].sum()),
        DeclarationsChanged=int((cells["band_analytic"] !=
                                 cells["band_emp"]).sum()),
        PermP05=int((cells["p_perm"] < cfg["fdr_alpha"][0]).sum()),
        BH05=int(cells["bh05"].fillna(False).sum()),
        DeclarationsRetainedBH=int(m.sum()),
        DeclarationsDroppedBH=int((cells["band"].fillna(False) &
                                   ~cells["bh05"].fillna(False)).sum()),
    )


def run():
    cfg = C.config()
    cells = pd.read_csv(os.path.join(C.OUT, "fdr_cells.csv"),
                        encoding="utf-8-sig")
    # the audit table mirrors the published grid: yeast has no clustering
    # counterpart in the manuscript and is reported separately
    cells = cells[cells["published_p"].notna()].copy()
    rows = []
    for task, obj, label, objname in GROUPS:
        sub = cells[(cells["task"] == task) & (cells["objective"] == obj)]
        rows.append(_row(sub, cfg, label, objname, len(sub)))
    rows.append(_row(cells, cfg, "All tasks", "all objectives", len(cells)))
    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(C.OUT, "si_table_null_band.csv"), index=False,
               encoding="utf-8")
    print(tab.to_string(index=False))
    return tab


if __name__ == "__main__":
    run()
