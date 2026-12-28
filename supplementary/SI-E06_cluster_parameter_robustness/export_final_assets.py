# -*- coding: utf-8 -*-
"""Export the three SI S6 cluster-robustness figures into final_assets/figures.

Canonical outputs live in `final_summary/figures/`; this script copies them to
the numbered V4 SI filenames so `final_assets/build.py --verify` can check them.
"""
from __future__ import annotations

import os
import shutil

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

SRC = os.path.join(HERE, "final_summary", "figures")
DST = os.path.join(PROJECT_ROOT, "paper", "final_assets", "figures")
MAP = {
    "fig1_scaling_sensitivity": "si-fig10",
    "fig2_graph_k_sensitivity": "si-fig11",
    "fig3_k_and_model_sensitivity": "si-fig12",
}

os.makedirs(DST, exist_ok=True)
for src_stem, dst_stem in MAP.items():
    for ext in (".png", ".svg"):
        src = os.path.join(SRC, src_stem + ext)
        if not os.path.isfile(src):
            raise FileNotFoundError(src)
        dst = os.path.join(DST, dst_stem + ext)
        shutil.copy2(src, dst)
        print("exported", dst)