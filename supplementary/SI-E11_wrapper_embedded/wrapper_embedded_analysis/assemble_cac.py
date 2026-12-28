"""Stage 4: assemble CAC for the wrapper and embedded criteria, aggregate and export."""
from __future__ import annotations

import itertools
import os
import sys

import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, THIS_DIR)

import wrapper_embedded_lib as L


def main():
    cfg = L.load_config()
    exp = L.experiment_cfg()
    pr = cfg["protocol"]
    seed, band = pr["subset_seed"], pr["band"]
    cac_dir = L.out_dir(cfg, "cac")
    rows, cells = [], []

    for ds_cfg in cfg["datasets"]:
        name, task = ds_cfg["name"], ds_cfg["task"]
        ds, cache, tag = L.prepare_dataset(exp, name)
        levels = L.k_levels(cache, task, seed)[:pr["k_window"]]
        for k, q in levels:
            names_w, crit_w, _ = L.run_wrapper(cfg, exp, name, k, q)
            names_e, crit_e, _ = L.run_embedded(cfg, exp, name, k, q)
            ta = np.column_stack([L.baseline_ta(cache, task, k, q, seed, m) for m in names_w])
            sub = L.cac_cells(ta, crit_w, names_w, names_w, np.ones(len(names_w)))
            sub += L.cac_cells(ta, crit_e, names_w, names_e, -np.ones(len(names_e)))
            for r in sub:
                r.update({"dataset": name, "task": task, "k": k, "q": q,
                          "kind": "wrapper" if r["criterion"] in names_w else "embedded"})
            rows.extend(sub)
            cells.append({"dataset": name, "task": task, "k": k, "q": q,
                          "ta_std_min": round(float(ta.std(0).min()), 6),
                          "wrapper_tie_max": round(max(L.vector_diag(c)["tie_fraction"]
                                                       for c in crit_w.T), 6),
                          "embedded_tie_max": round(max(L.vector_diag(c)["tie_fraction"]
                                                        for c in crit_e.T), 6)})

    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(cac_dir, "cac_cells.csv"), index=False, encoding="utf-8")

    summary, si = {}, []
    for task in ("classification", "regression"):
        d = df[df.task == task]
        w = d[d.kind == "wrapper"]
        e = d[d.kind == "embedded"]
        models = sorted(w.eval_model.unique())
        crits = sorted(w.criterion.unique())
        mat_w = (w.pivot_table(index="eval_model", columns="criterion", values="cac_spearman",
                               aggfunc="mean").reindex(index=models, columns=crits))
        levels_e = [c for c in e.criterion.unique()]
        mat_e = (e.pivot_table(index="eval_model", columns="criterion", values="cac_spearman",
                              aggfunc="mean").reindex(index=models, columns=levels_e))
        mat_w.to_csv(os.path.join(cac_dir, "wrapper_matrix_%s.csv" % task), encoding="utf-8")
        mat_e.to_csv(os.path.join(cac_dir, "embedded_matrix_%s.csv" % task), encoding="utf-8")
        diag_w = [mat_w.loc[m, m] for m in models if m in mat_w.columns]
        diag_e = mat_e.mean(axis=0)
        summary[task] = {
            "n_datasets": int(d.dataset.nunique()), "n_k": int(d.k.nunique()),
            "n_cells": int(len(d)),
            "wrapper_mean": float(np.nanmean(mat_w.values)),
            "wrapper_diag_mean": float(np.nanmean(diag_w)),
            "wrapper_share_above_band": float(np.nanmean((mat_w.values > band).astype(float))),
            "embedded_mean": float(np.nanmean(mat_e.values)),
            "embedded_share_above_band": float(np.nanmean((mat_e.values > band).astype(float))),
            "embedded_by_level": {str(c): float(v) for c, v in diag_e.items()},
            "models": models,
        }
        for ds_name in ["spambase", "student_success", "ovarian", "traffic", "communities_crime"]:
            dd = d[d.dataset == ds_name]
            if dd.empty:
                continue
            ww = dd[dd.kind == "wrapper"]
            ee = dd[dd.kind == "embedded"]
            si.append({"dataset": ds_name, "task": task, "n_k": int(dd.k.nunique()),
                       "wrapper_diag_mean": round(float(np.mean([
                           ww[(ww.k == k) & (ww.eval_model == m) & (ww.criterion == m)]
                           .cac_spearman.mean() for k in sorted(dd.k.unique())
                           for m in models if m in crits])), 4),
                       "embedded_mean": round(float(ee.cac_spearman.mean()), 4),
                       "embedded_cstar_mean": round(float(ee[ee.criterion == levels_e[0]]
                                                          .cac_spearman.mean()), 4),
                       "embedded_low_mean": round(float(ee[ee.criterion == levels_e[1]]
                                                        .cac_spearman.mean()), 4),
                       "share_above_band": round(float((dd.cac_spearman > band).mean()), 4)})

    pd.DataFrame(si).to_csv(os.path.join(cac_dir, "si_table.csv"), index=False,
                            encoding="utf-8")
    L.save_json(os.path.join(cac_dir, "summary.json"),
                {"summary": summary, "cells": cells, "band": band,
                 "c_levels": cfg["embedded"]["c_levels"]})
    for task, s in summary.items():
        print("[%s] wrapper mean=%.3f diag=%.3f (>band %.0f%%); embedded mean=%.3f (>band %.0f%%)"
              % (task, s["wrapper_mean"], s["wrapper_diag_mean"],
                 100 * s["wrapper_share_above_band"], s["embedded_mean"],
                 100 * s["embedded_share_above_band"]))
        print("        embedded levels: %s" % s["embedded_by_level"])
    print("rows=%d, si rows=%d" % (len(df), len(si)))


if __name__ == "__main__":
    main()
