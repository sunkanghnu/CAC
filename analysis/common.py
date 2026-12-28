# -*- coding: utf-8 -*-
"""analysis.common: shared statistics utilities.

Single track (no more full-vs-primary duplicate outputs):
* PRIMARY: FSR<=50%, first 5 k levels per dataset; used by all stats/summaries/tables
  except trend plots (standard filenames, no suffix).
* FULLFSR: 10%-90% nine levels; only for the fig4 CAC/TA trend (*_fullfsr suffix).

Authoritative k levels: high-dim (p>>n) uses LOWK_GRID_V2; others read the k column of
``results/<ds>/summary_<ds>_cac.csv``. Long tables are fully rewritten by evaluate.
"""
import os
import sys
import numpy as np
import pandas as pd

EXPERIMENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if EXPERIMENT not in sys.path:
    sys.path.insert(0, EXPERIMENT)
from plot_style import RES, CACHE, ID2DISP, SUPER_CLS, SUPER_REG, SUPER_CLU  # noqa: E402

DATA = os.path.join(EXPERIMENT, "data")   # synthetic data dir

TASKS = ["classification", "regression", "clustering"]
SUPERSETS = {"classification": SUPER_CLS, "regression": SUPER_REG,
             "clustering": SUPER_CLU}

PRIMARY_CAP = 5                          # number of PRIMARY FSR<=50% levels

# Low-k grid v2 for high-dim (p>>n): 10%-90% nine levels normalized by n
# (k = round(FSR x n), FSR in {0.1,...,0.9}); PRIMARY uses the first five levels
# fig4 uses all nine; the old formal FSR grid (k~p*fsr) is no longer used
LOWK_GRID_V2 = {
    "tox_171": [7, 14, 21, 28, 34, 41, 48, 55, 62],          # n_tr=68
    "prostate": [6, 11, 17, 22, 27, 33, 38, 44, 49],          # n_tr=54
    # smk_can_187 / arcene / newsgroups20 de-registered 2026-11-28; grids removed
    # with them so no stale name can drive a k window.
    # dorothea removed 2026-11-04 (replaced by ovarian)
    "gisette": [100, 200, 301, 400, 500, 600, 701, 800, 900],  # min(n_tr=1500, n_te=1000)=1000
    "newsgroups20_tfidf": [200, 400, 600, 800, 1000, 1200, 1400, 1600, 1800],  # n_tr=n_te=2000
    "riboflavin": [3, 6, 8, 11, 14, 17, 20, 22, 25],         # n_tr=28 (regression)
    "ovarian": [10, 20, 30, 40, 50, 60, 70, 80, 90],         # min(n_tr=101, n_te=152)=101
}


def cache_dir(ds):
    """Per-dataset cache directory: ``cache/<ds>__<tag>`` when tagged, else ``cache/<ds>``.

    The pipeline writes ``cache/<ds>__rawtrain-v1`` (fseval/pipeline.py:DATA_CACHE_TAG);
    analysis modules must not assume the untagged layout.
    """
    import glob as _glob
    hits = sorted(_glob.glob(os.path.join(CACHE, ds + "__*")))
    return hits[-1] if hits else os.path.join(CACHE, ds)


def task_of(ds):
    for t in TASKS:
        if os.path.exists(os.path.join(RES, ds, "kendall_w_{}.csv".format(t))):
            return t
    return ""


def all_k_of(ds, task):
    """Authoritative nine levels (ascending): high-dim uses LOWK_GRID_V2; others use the summary k column."""
    if ds in LOWK_GRID_V2:
        return sorted(int(k) for k in LOWK_GRID_V2[ds])
    s = pd.read_csv(os.path.join(RES, ds, "summary_{}_cac.csv".format(ds)))
    return sorted(int(x) for x in s["k"].unique())


def k_levels(ds, task):
    """PRIMARY FSR<=50% levels (ascending list, first PRIMARY_CAP levels)."""
    return all_k_of(ds, task)[:PRIMARY_CAP]


def k_cap_set(ds, task):
    """Set of PRIMARY levels."""
    return set(k_levels(ds, task))


def fullgrid_k_levels(ds, task):
    """FULLFSR nine levels, used **only** for the fig4 CAC / TA trend."""
    return all_k_of(ds, task)


def is_sup(mid, task):
    return ID2DISP.get(mid, mid) in SUPERSETS[task]


def pair_prob(a, b):
    """P(X>Y) with ties split 0.5."""
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    x = np.asarray(a, float)[:, None]
    y = np.asarray(b, float)[None, :]
    return float((x > y).mean() + 0.5 * (x == y).mean())


def cond_stats(cac_s, cac_u, acc_s=None, acc_u=None):
    """P and mean difference within one condition (dataset x FSR level)."""
    row = {"P_cac": pair_prob(cac_s, cac_u),
           "diff_cac": np.mean(cac_s) - np.mean(cac_u) if len(cac_s) and len(cac_u) else np.nan}
    if acc_s is not None and acc_u is not None:
        row["P_oa"] = pair_prob(acc_s, acc_u)
        row["diff_oa"] = np.mean(acc_s) - np.mean(acc_u) if len(acc_s) and len(acc_u) else np.nan
    return row


_REGISTRY = None


def registry():
    """Dataset -> task map from configs/datasets.yaml (the only authoritative list).

    Directory scanning is no longer used: results/ still holds de-registered and
    backup folders (arcene, smk_can_187, gli_85, _backup_*), and those must never
    reach a statistics table or figure.
    """
    global _REGISTRY
    if _REGISTRY is None:
        from fseval.config import Config
        _REGISTRY = {ds: str(cfg.get("task", "")) for ds, cfg in Config().datasets.items()}
    return _REGISTRY


def real_datasets(task):
    """Registered real datasets for a task (excludes synthetic; sorted)."""
    reg = registry()
    return sorted(d for d, t in reg.items()
                  if not d.startswith(("synthetic", "syn_")) and t == task)


def kendall_w(rank_matrix):
    """Kendall's coefficient of concordance W. rank_matrix: objects x raters (ranks)."""
    n, m = rank_matrix.shape
    if n < 2 or m < 2:
        return np.nan
    R = rank_matrix.sum(axis=1)
    S = np.sum((R - R.mean()) ** 2)
    return 12.0 * S / (m ** 2 * (n ** 3 - n))


def rank_of(x):
    """Average rank within each row along axis=1 (ties averaged)."""
    return pd.DataFrame(x).rank(axis=1, method="average").to_numpy()


# Regression accuracy anomaly threshold: accuracy < REGR_ANOM_THR = model-failure outlier, dropped as NaN in stats.
# (prediction-error norm > 1.1x y norm).
# Known hits: only riboflavin k=25, LNR column, 4 subsets.
# Dropped after loading baseline; cache and CAC/RBP keep raw values.
REGR_ANOM_THR = -0.1


def nanpct(x, q):
    """NaN-aware percentile (np.percentile does not support NaN)."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    return float(np.percentile(x, q)) if x.size else float("nan")


def write_table(df, filename):
    """Write to results/<filename>; return the absolute path."""
    path = os.path.join(RES, filename)
    df.to_csv(path, index=False, encoding="utf-8")
    return path
