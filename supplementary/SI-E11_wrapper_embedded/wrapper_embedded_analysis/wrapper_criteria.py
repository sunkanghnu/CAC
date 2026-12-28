"""Batch stage 2: wrapper criterion matrices for every dataset and the first five k."""
from __future__ import annotations

import os
import sys
import time

import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, THIS_DIR)

import wrapper_embedded_lib as L


def main():
    cfg = L.load_config()
    exp = L.experiment_cfg()
    pr = cfg["protocol"]
    seed = pr["subset_seed"]
    log = {"cells": [], "t0": time.time()}
    for ds_cfg in cfg["datasets"]:
        name = ds_cfg["name"]
        ds, cache, tag = L.prepare_dataset(exp, name)
        levels = L.k_levels(cache, ds.task, seed)[:pr["k_window"]]
        print("[%s] %s p=%d n_train=%d, k=%s"
              % (ds.task, name, ds.n_features, ds.X_train.shape[0], [k for k, _ in levels]))
        for k, q in levels:
            t0 = time.time()
            names, crit, src = L.run_wrapper(cfg, exp, name, k, q)
            log["cells"].append({"dataset": name, "task": ds.task, "k": k, "q": q,
                                 "source": src, "names": names,
                                 "wall_s": round(time.time() - t0, 1),
                                 "col_std": [round(float(v), 6) for v in crit.std(0)],
                                 "n_distinct": [int(np.unique(np.round(c, 12)).size)
                                                for c in crit.T]})
    log["total_s"] = round(time.time() - log["t0"], 1)
    L.save_json(os.path.join(L.out_dir(cfg, "qc"), "batch_wrapper.json"), log)
    print("wrapper batch done: %d cells in %.1f min"
          % (len(log["cells"]), log["total_s"] / 60))


if __name__ == "__main__":
    main()
