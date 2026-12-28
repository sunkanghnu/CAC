# -*- coding: utf-8 -*-
"""the numbers that answer the two questions in plain terms."""
import os

import numpy as np
import pandas as pd

import null_band_lib as C

df = pd.read_csv(os.path.join(C.OUT, "null_band_full_cells.csv"),
                 encoding="utf-8-sig")
df["abs_rho"] = df["rho_obs"].abs()

by_q = (df.groupby("q")
          .agg(cells=("q", "size"),
               c_emp=("c_emp", "median"),
               c_ana=("c_analytic", "median"),
               r=("r_ratio", "median"),
               decl139=("decl_fixed", "sum"),
               decl_own=("decl_own", "sum"))
          .reset_index())
by_q["rate139"] = by_q["decl139"] / by_q["cells"]
by_q["flip"] = by_q["decl139"] - by_q["decl_own"]
print(by_q.round(4).to_string(index=False))

print("\n-- pooled --")
print("cells            %6d" % len(df))
print("declared at 0.139 %6d  (%.1f%%)" % (df["decl_fixed"].sum(),
                                          100 * df["decl_fixed"].mean()))
print("declared at own    %6d  (%.1f%%)" % (df["decl_own"].sum(),
                                           100 * df["decl_own"].mean()))
print("inside 0.139      %6d  (%.1f%%)" % ((~df["decl_fixed"]).sum(),
                                          100 * (~df["decl_fixed"]).mean()))

big = df[df["q"] == 200]
print("\n-- q = 200 only --")
print("inside 0.139 %.1f%%" % (100 * (~big["decl_fixed"]).mean()))
print("inside own   %.1f%%" % (100 * (~big["decl_own"]).mean()))

print("\n-- 6 levels that enter the main five-level statistics --")
prim = [("heart_disease", 2), ("water_quality", 2), ("water_quality", 3),
        ("wine_quality", 2), ("wine_quality", 3), ("obesity", 2)]
for ds, k in prim:
    g = df[(df["dataset"] == ds) & (df["k"] == k)]
    print("%-14s k=%-3d q=%-4d cells=%3d  median|CAC|=%.3f  "
          "decl139=%3d/%3d  decl_own=%3d  rate139=%.3f"
          % (ds, k, int(g["q"].iloc[0]), len(g), g["abs_rho"].median(),
             int(g["decl_fixed"].sum()), len(g), int(g["decl_own"].sum()),
             float(g["decl_fixed"].mean())))
