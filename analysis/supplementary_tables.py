# -*- coding: utf-8 -*-
"""Generate supplementary tables T1-T5 as standalone CSV files.

Output dir: experiment/paper/supplementary/
  T1 datasets_overview        - 24 datasets: task, n, p, n_classes, source
  T2 methods_overview         - 30 methods: supervision, type, mechanism, citation, availability
  T3 CAC matrices per task    - method x dataset mean CAC (CACsp averaged over k levels)
  T4 RBP matrices per task    - method x dataset median RBP (true percentile)
  T5 experiment_configuration - global experimental settings
"""
import os
import sys
import numpy as np
import pandas as pd
import yaml

EXP = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(EXP, "paper", "supplementary")
sys.path.insert(0, EXP)
from fseval.datasets import load_dataset          # noqa: E402
from common import k_levels                       # noqa: E402

os.makedirs(OUT, exist_ok=True)

# Paper uses only syn_cls/syn_reg (p=100, seed=43); older synthetic sets excluded from all supplementary tables.
CURRENT_SYNTHETIC = {"syn_cls", "syn_reg"}


def is_current(ds: str) -> bool:
    if ds.startswith(("synthetic", "syn_")):
        return ds in CURRENT_SYNTHETIC
    return True


def load_cfgs():
    with open(os.path.join(EXP, "configs", "datasets.yaml"), encoding="utf-8") as f:
        ds_cfg = yaml.safe_load(f)["datasets"]
    with open(os.path.join(EXP, "configs", "experiment.yaml"), encoding="utf-8") as f:
        exp_cfg = yaml.safe_load(f)
    return ds_cfg, exp_cfg


# ---------------------------------------------------------------------------
# T1: dataset overview -------------------------------------------------------
def make_t1(ds_cfg):
    rows = []
    for name, cfg in ds_cfg.items():
        if not is_current(name):
            continue
        try:
            ds = load_dataset(name, os.path.join(EXP, cfg["file"]), cfg)
            X = ds.X if ds.X is not None else ds.X_train
            n = X.shape[0]
            if ds.X is not None and ds.X_test is not None and ds.pre_split:
                n = X.shape[0] + ds.X_test.shape[0]
            elif ds.X is None and ds.X_test is not None:
                n = ds.X_train.shape[0] + ds.X_test.shape[0]
            p = ds.n_features
            if cfg["task"] == "classification":
                y = ds.y if ds.y is not None else ds.y_train
                if y is not None:
                    n_classes = int(len(np.unique(y))) if np.ndim(y) <= 1 else int(y.shape[1])
                else:
                    n_classes = "-"
            else:
                n_classes = "-"
        except Exception as e:                     # fall back to config annotations
            n, p, n_classes = "-", "-", cfg.get("num_clusters") or "-"
            print("  [warn] %s load failed: %s" % (name, e))
        rows.append({"dataset_id": name, "display": cfg["display"], "task": cfg["task"],
                     "n_samples": n, "n_features": p, "n_classes_or_targets": n_classes,
                     "num_clusters": cfg.get("num_clusters", "-"),
                     "data_file": cfg["file"], "pre_split": cfg.get("pre_split", False)})
    df = pd.DataFrame(rows)
    path = os.path.join(OUT, "supplementary_table_T1_datasets_overview.csv")
    df.to_csv(path, index=False)
    print("saved", path, "(%d rows)" % len(df))
    return df


# ---------------------------------------------------------------------------
# T2: methods overview -------------------------------------------------------
# Order matches the global method order (15 supervised first, 16 unsupervised; 31 total).
METHODS = [
    # (id, display, supervised, category, mechanism, citation, availability)
    ("anova_f", "ANOVA F", 1, "SU", "F-test between feature and target",
     "Classical statistical method", "scipy/sklearn"),
    ("relieff", "ReliefF (RReliefF)", 1, "SU",
     "Nearest-neighbor relevance weighting (ReliefF for classification; "
     "RReliefF for regression targets)",
     "Kononenko, ECML 1994; Robnik-Šikonja & Kononenko, ICML 1997; MLJ 53, 2003",
     "skrebate / in-house"),
    ("information_gain", "Info Gain", 1, "SU", "Mutual information between feature and target",
     "Classical method", "sklearn / in-house"),
    ("mrmr", "mRMR", 1, "SM", "Max-relevance min-redundancy greedy selection",
     "Peng, Long & Ding, IEEE TPAMI 2005", "skfeature-chappers"),
    ("erfs", "ERFS", 1, "SM", "Efficient robust feature selection (L2,1 regression)",
     "Nie et al., AAAI 2010", "in-house"),
    ("cmim", "CMIM", 1, "SM", "Conditional mutual information maximization",
     "Fleuret, JMLR 5:1531-1555, 2004", "skfeature-chappers"),
    ("disr", "DISR", 1, "SM", "Double input symmetrical relevance (subset-level)",
     "Meyer & Bontempi, ECML 2006", "skfeature-chappers"),
    ("fcbf", "FCBF", 1, "SM", "Fast correlation-based filter with symmetric uncertainty",
     "Yu & Liu, ICML 2003", "skfeature-chappers / Bioconductor"),
    ("dcor", "dCor", 1, "SU", "Distance correlation with target",
     "Székely, Rizzo & Bakirov, Ann. Statist. 35(6), 2007", "PyPI dcor"),
    ("bahsic", "BAHSIC", 1, "SM", "Backward elimination with HSIC kernel dependence",
     "Song et al., Bioinformatics 23(13), 2007", "in-house (~30 lines)"),
    ("sis", "SIS", 1, "SU", "Sure independence screening by marginal correlation",
     "Fan & Lv, JRSS-B 70(5), 2008", "CRAN SIS / in-house"),
    ("hiton_pc", "HITON-PC", 1, "SM", "Markov-blanket / parent-children causal discovery",
     "Aliferis et al., JMLR 11, 2010", "PyPI pyCausalFS"),
    ("hsiclasso", "HSIC-Lasso", 1, "SM", "Feature-wise kernelized Lasso with HSIC",
     "Yamada et al., Neural Computation 26(1), 2014", "PyPI pyHSICLasso"),
    ("cart", "CART Impurity", 1, "SM",
     "CART impurity-based importance (refit on each candidate subset)",
     "Breiman et al., Classification and Regression Trees, 1984", "sklearn / in-house"),
    ("variance", "Variance", 0, "UU", "Feature variance as relevance score",
     "Classical filter method", "sklearn / in-house"),
    ("laplacian_score", "Lap Score", 0, "UU", "Laplacian-score locality preservation",
     "He, Cai & Niyogi, NIPS 2005", "skfeature-chappers"),
    ("spectrum", "SPECtrum", 0, "UU", "Spectral decomposition of the Laplacian",
     "Zhao & Liu, ICML 2007", "in-house"),
    ("ndfs", "NDFS", 0, "UM", "Non-negative discriminative spectral feature selection",
     "Li et al., AAAI 2012", "skfeature-chappers"),
    ("mcfs", "MCFS", 0, "UM", "Spectral regression with L1 regularization",
     "Cai, Zhang & He, ICML 2010", "skfeature-chappers"),
    ("rspca", "RSPCA", 0, "UM", "Robust sparse PCA based scoring",
     "Classical method", "in-house"),
    ("sim_entropy", "Sim Entropy", 0, "UU", "Similarity-based entropy of the feature set",
     "Classical information-theoretic method", "in-house"),
    ("rep_entropy", "Rep Entropy", 0, "UU", "Entropy of the eigenvalues of the covariance matrix",
     "Classical information-theoretic method", "in-house"),
    ("mutual_correlation", "Mutual Corre", 0, "UM", "Pairwise feature correlation score",
     "Classical method", "in-house"),
    ("mici", "MICI", 0, "UM", "Maximal information compression index",
     "Mitra, Murthy & Pal, IEEE TPAMI 2002", "in-house"),
    ("mdcm", "MDCM", 0, "UM", "Max determinant of the subset covariance matrix",
     "Classical method", "in-house"),
    ("linear_dependency", "Linear Depend", 0, "UM", "Eigenvalue-based linear dependence",
     "Classical method", "in-house"),
    ("mpmr", "MPMR", 0, "UM", "Max-projection minimal-redundancy",
     "Classical method", "in-house"),
    ("fsmwk", "FS-MWK++", 0, "UM", "Minkowski-weighted k-means feature weight stability",
     "Zhang & de Amorim, Information Sciences 755:123807, 2026",
     "GitHub xzhang4-ops1/FSMWK"),
    ("concrete_ae", "Concrete AE", 0, "UM", "Concrete relaxation autoencoder (deep learning)",
     "Balın, Abid & Zou, ICML 2019 (PMLR 97)", "PyPI concrete-autoencoder"),
    ("inf_fs", "Inf-FS", 0, "UM", "Infinite feature selection (graph centrality)",
     "Roffo et al., ICCV 2015", "MATLAB FSLib / in-house"),
]


def make_t2():
    rows = []
    for m in METHODS:
        rows.append({"method_id": m[0], "display_name": m[1], "supervised": m[2],
                     "category": m[3], "mechanism": m[4], "citation": m[5],
                     "open_source_availability": m[6]})
    df = pd.DataFrame(rows)
    path = os.path.join(OUT, "supplementary_table_T2_methods_overview.csv")
    df.to_csv(path, index=False)
    print("saved", path, "(%d rows)" % len(df))
    return df


# ---------------------------------------------------------------------------
# T3/T4: CAC and RBP matrices ------------------------------------------------
RES = os.path.join(EXP, "results")


def _task_of(ds):
    if not is_current(ds):
        return ""
    for t in ["classification", "regression", "clustering"]:
        if os.path.exists(os.path.join(RES, ds, "kendall_w_{}.csv".format(t))):
            return t
    return ""


def _matrix(task, kind):
    """T3/T4 single-task matrix: kind='cac' uses mean CACsp_mean, 'rbp' uses median RBP_mean."""
    dss = [d for d in os.listdir(RES)
           if not d.startswith("_") and _task_of(d) == task]
    is_cac = kind == "cac"
    src = "summary_{}_cac.csv" if is_cac else "summary_{}_rbp.csv"
    group_col, val_col = ("metric", "CACsp_mean") if is_cac else ("method", "RBP_mean")
    meth_rows = {}
    for ds in dss:
        keep = k_levels(ds, task)             # PRIMARY FSR<=50% (high-dim = low-k grid v2)
        df = pd.read_csv(os.path.join(RES, ds, src.format(ds)))
        df = df[df["k"].isin(keep)]
        for m, v in df.groupby(group_col):
            meth_rows.setdefault(m, {})[ds] = (v[val_col].mean() if is_cac
                                              else v[val_col].median())
    out = pd.DataFrame(meth_rows).T            # methods x datasets
    out.index.name = "method"
    return out


def _write_matrix(task, kind):
    """Write a single T3/T4 matrix CSV."""
    out = _matrix(task, kind)
    tag = {"classification": "a", "regression": "b", "clustering": "c"}[task]
    n, label = ("T3", "CAC_matrix") if kind == "cac" else ("T4", "RBP_matrix")
    path = os.path.join(OUT, "supplementary_table_{}_{}_{}_{}.csv"
                        .format(n, tag, label, task))
    out.to_csv(path)
    print("saved", path, "(%dx%d)" % out.shape)
    return out


def make_t3_classification():
    return _write_matrix("classification", "cac")


def make_t3_regression():
    return _write_matrix("regression", "cac")


def make_t3_clustering():
    return _write_matrix("clustering", "cac")


def make_t4_classification():
    return _write_matrix("classification", "rbp")


def make_t4_regression():
    return _write_matrix("regression", "rbp")


def make_t4_clustering():
    return _write_matrix("clustering", "rbp")


# ---------------------------------------------------------------------------
# T5: experiment configuration ----------------------------------------------
def make_t5(exp_cfg):
    rows = [
        {"setting": "random_seed", "value": exp_cfg["random"]["seed"]},
        {"setting": "q_max_random_subsets", "value": exp_cfg["random"]["q"]},
        {"setting": "q_sensitivity_levels", "value": exp_cfg["random"]["q_sensitivity"]},
        {"setting": "fsr_grid", "value": "10%%..100%%, %d steps" % exp_cfg["fsr"]["num_steps"]},
        {"setting": "fsr_start_end", "value": "%s..%s" % (exp_cfg["fsr"]["start"], exp_cfg["fsr"]["end"])},
        {"setting": "default_train_test_ratio", "value": exp_cfg["split"]["test_size"]},
        {"setting": "parallel_jobs", "value": exp_cfg["parallel"]["jobs"]},
        {"setting": "highdim_full_stats_threshold_p", "value": exp_cfg["highdim"]["max_features_full_stats"]},
        {"setting": "highdim_ultra_features_threshold", "value": exp_cfg["highdim"]["ultra_features"]},
        {"setting": "classification_models", "value": "SVM, RFC, LRC, KNN, DST (sklearn)"},
        {"setting": "regression_models", "value": "LNR, RDR, LSR, GBR, RFR (sklearn)"},
        {"setting": "clustering_models", "value": "KMS, AGC, SPC, DBC, BIR (sklearn)"},
        {"setting": "cac_definition", "value": "CAC = direction-adjusted rank correlation "
                                               "(Spearman) between subset criterion values "
                                               "and task performance across random subsets"},
        {"setting": "rbp_definition", "value": "RBP = empirical percentile of method accuracy "
                                               "in the random-baseline accuracy distribution"},
        {"setting": "result_file_structure", "value": "per dataset: summary_cac / summary_rbp / "
                                                      "cac_{task} / rbp_{task} / cac_sensitivity / "
                                                      "rbp_sensitivity / kendall_w_{task} (CSV)"},
        {"setting": "caching", "value": "baseline / metrics / fsacc / ranking / selection / "
                                        "subsets / shared / splits under cache/<dataset>/"},
    ]
    df = pd.DataFrame(rows)
    path = os.path.join(OUT, "supplementary_table_T5_experiment_configuration.csv")
    df.to_csv(path, index=False)
    print("saved", path, "(%d rows)" % len(df))


def make_t1_auto():
    """No-arg wrapper for analysis.rebuild single-table calls."""
    ds_cfg, _ = load_cfgs()
    return make_t1(ds_cfg)


def make_t5_auto():
    """No-arg wrapper for analysis.rebuild single-table calls."""
    _, exp_cfg = load_cfgs()
    return make_t5(exp_cfg)


# ---------------------------------------------------------------------------
def main():
    ds_cfg, exp_cfg = load_cfgs()
    print("[T1] loading datasets for shape info (may take a while)...")
    make_t1(ds_cfg)
    make_t2()
    make_t3_classification()
    make_t3_regression()
    make_t3_clustering()
    make_t4_classification()
    make_t4_regression()
    make_t4_clustering()
    make_t5(exp_cfg)
    print("all supplementary tables done ->", OUT)


if __name__ == "__main__":
    main()
