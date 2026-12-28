"""Experiment 2: kNN graph-neighborhood sensitivity for graph/spectral FSFs.

Runs on the first five FSR levels (10%-50%) of the six clustering datasets.
TA side is fixed to the validated main-experiment partitions; only the criterion
values of Laplacian Score, SPECtrum, MCFS and NDFS are recomputed for
graph_k in {3, 5, 10, 20, 30}.  At graph_k=5, values are taken from the main
cache in full runs; smoke runs recompute them and verify exact agreement.

All new files live under graph_k_sensitivity/smoke or graph_k_sensitivity/full.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import glob
import sys
import time

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import eigsh
from skfeature.utility.construct_W import construct_W
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from joblib import Parallel, delayed

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)
import common as c  # noqa: E402
from fseval.config import Config  # noqa: E402
from fseval.pipeline import DatasetExperiment  # noqa: E402
from fseval.methods import build_selectors  # noqa: E402
from fseval.methods import laplacian_fast  # noqa: E402
from fseval.methods.mcfs import _centered_gram_residual  # noqa: E402
from fseval.methods.mcfs_fast import mcfs_residual  # noqa: E402
from fseval import highdim  # noqa: E402
from fseval.logging_utils import get_logger  # noqa: E402

log = get_logger()

E2_METHODS = ["laplacian_score", "spectrum", "mcfs", "ndfs"]
GRAPH_KS = [3, 5, 10, 20, 30]
TOL = 1e-8


# ------------------------------ graph-k implementations ------------------------------
def _knn_cosine_graph(X: np.ndarray, k: int, block: int = 512):
    """Binary symmetric cosine kNN graph, exactly matching skfeature construct_W.

    Row-blockwise top-(k+1) selection with argpartition avoids materializing and
    fully argsorting the n x n similarity matrix.  On ties at the boundary this
    may select a different neighbour among exact ties, but graph semantics are
    unchanged; the k=5 smoke QC checks exact agreement with the main cache.
    """
    import scipy.sparse as sp
    Xc = np.array(X, dtype=float, copy=True)
    n = Xc.shape[0]
    norms = np.sqrt((Xc * Xc).sum(axis=1))
    Xc /= np.maximum(norms, 1e-12)[:, None]
    kk = min(int(k) + 1, n)
    rows, cols = [], []
    for s in range(0, n, int(block)):
        e = min(s + int(block), n)
        S = Xc[s:e] @ Xc.T
        if kk >= n:
            idx = np.argsort(-S, axis=1)[:, :kk]
        else:
            part = np.argpartition(-S, kth=kk - 1, axis=1)[:, :kk]
            r0 = np.arange(e - s)[:, None]
            idx = part[r0, np.argsort(-S[r0, part], axis=1)]
        rows.append(np.repeat(np.arange(s, e), kk))
        cols.append(idx.ravel())
    r = np.concatenate(rows)
    cc = np.concatenate(cols)
    W = sp.coo_matrix((np.ones(r.size, dtype=float), (r, cc)), shape=(n, n)).tocsr()
    W.data[:] = 1.0
    W = W.maximum(W.T)
    return W.tocsc()


def laplacian_criterion_k(sel, X_metric, selected, graph_k: int) -> float:
    sel_idx = np.asarray(selected, dtype=int).ravel()
    if sel_idx.size < 2:
        return 0.0
    X = highdim.dense_cols(X_metric, sel_idx)
    ridx = sel._row_sample(X)
    if ridx is not None:
        X = X[ridx]
    W = _knn_cosine_graph(X, graph_k)
    centered = bool(sel.params.get("centered", False))
    scores = laplacian_fast.vectorized_scores(X, W, centered=centered)
    return float(np.sum(scores))


def spectrum_criterion_k(sel, X_metric, selected, graph_k: int) -> float:
    sel_idx = np.asarray(selected, dtype=int).ravel()
    if sel_idx.size < 2:
        return 0.0
    X = highdim.dense_cols(X_metric, sel_idx)
    ridx = sel._row_idx(X.shape[0])
    if ridx is not None:
        X = X[ridx]
    W = _knn_cosine_graph(X, graph_k).toarray()
    return float(np.sum(sel._spec_scores(X, W)))


def compute_mcfs_yks(X: np.ndarray, n_clusters: int, graph_k: int) -> np.ndarray:
    Xc = (X.toarray() if hasattr(X, "toarray")
          else np.array(X, dtype=float, copy=True))
    W = _knn_cosine_graph(Xc, int(graph_k)).tocsr()
    d = np.asarray(np.abs(W.sum(axis=1))).ravel()
    D = diags(d, format="csr")
    L = D - W
    _, yks = eigsh(A=L, k=int(n_clusters), M=D, which="LM", sigma=0.01,
                   tol=1e-6, maxiter=10000, v0=np.ones(Xc.shape[0]))
    return np.asarray(yks, dtype=float)


def mcfs_criterion_k(X_metric, selected, yks) -> float:
    sel_idx = np.asarray(selected)
    Xs = highdim.dense_cols(X_metric, sel_idx)
    fast = _centered_gram_residual(Xs, yks)
    if fast is not None:
        return float(fast)
    return float(mcfs_residual(Xs, yks))


def _ndfs_cosine_graph(X: np.ndarray, k: int, block: int = 1024):
    import scipy.sparse as sp
    n = X.shape[0]
    nrm = np.sqrt((X * X).sum(axis=1, keepdims=True))
    X /= np.maximum(nrm, 1e-12)
    kk = min(int(k) + 1, n)
    rows, cols = [], []
    for s in range(0, n, block):
        e = min(s + block, n)
        S = X[s:e] @ X.T
        if kk >= n:
            idx = np.argsort(-S, axis=1)[:, :kk]
        else:
            part = np.argpartition(-S, kth=kk - 1, axis=1)[:, :kk]
            r0 = np.arange(e - s)[:, None]
            idx = part[r0, np.argsort(-S[r0, part], axis=1)]
        rows.append(np.repeat(np.arange(s, e), kk))
        cols.append(idx.ravel())
    r = np.concatenate(rows)
    cc = np.concatenate(cols)
    W = sp.coo_matrix((np.ones(r.size, dtype=float), (r, cc)), shape=(n, n)).tocsr()
    W.data[:] = 1.0
    return W.maximum(W.T)


def _ndfs_fast_k(X: np.ndarray, n_clusters: int, alpha: float, beta: float,
                 gamma: float, max_iter: int = 60, seed: int = 42,
                 tol: float = 1e-5, graph_k: int = 5) -> np.ndarray:
    from scipy.linalg import cho_factor, cho_solve
    from sklearn.cluster import KMeans

    X = np.array(X, dtype=float, copy=True)
    n_samples, n_features = X.shape
    W = _ndfs_cosine_graph(X, graph_k)
    deg = np.asarray(W.sum(axis=1)).ravel()

    def lap_mul(F):
        return deg[:, None] * F - W @ F

    km = KMeans(n_clusters=n_clusters, init="k-means++", n_init=1,
                max_iter=100, random_state=int(seed)).fit(X)
    Y = np.zeros((n_samples, n_clusters))
    Y[np.arange(n_samples), km.labels_] = 1.0
    F = Y @ np.sqrt(np.linalg.inv(Y.T @ Y))
    eye_c = np.identity(n_clusters)

    woodbury = n_features > n_samples
    XtX = None if woodbury else X.T @ X
    dvec = np.ones(n_features)
    obj_prev = None
    Wm = None
    for _ in range(max_iter):
        diag = beta * dvec + 1e-6
        dinv = 1.0 / diag
        G = X.T @ F
        if not woodbury:
            cf = cho_factor(XtX + np.diag(diag), lower=True, check_finite=False)
            Wm = cho_solve(cf, G, check_finite=False)
        else:
            Yd = X * dinv
            Z = Yd @ X.T
            cf = cho_factor(np.identity(n_samples) + Z, lower=True, check_finite=False)
            P1 = dinv[:, None] * G
            Y2 = cho_solve(cf, X @ P1, check_finite=False)
            Wm = P1 - Yd.T @ Y2
        quad = float(np.sum(G * Wm))
        LF = lap_mul(F)
        obj = (float(np.sum(F * LF)) + alpha * (float(np.sum(F * F)) - quad)
               + gamma / 4 * np.linalg.norm(F.T @ F - eye_c, "fro") ** 2)
        if obj_prev is not None and abs(obj - obj_prev) <= tol * max(abs(obj), 1.0):
            break
        obj_prev = obj
        MF = LF + alpha * F - alpha * (X @ Wm)
        denominator = MF + gamma * (F @ (F.T @ F))
        den = denominator.copy()
        small = np.abs(den) < 1e-12
        den[small] = 1e-12
        F = F * np.divide(gamma * F, den)
        F = F @ np.diag(np.sqrt(np.diag(1.0 / (F.T @ F + 1e-16))))
        row_norm = np.sqrt((Wm * Wm).sum(1))
        row_norm[row_norm < 1e-16] = 1e-16
        dvec = 0.5 / row_norm
    return Wm


def ndfs_criterion_k(sel, X_metric, selected, graph_k: int) -> float:
    sel_idx = np.asarray(selected, dtype=int).ravel()
    if sel_idx.size < 2:
        return 0.0
    X = sel._criterion_rows(X_metric)
    Xs = highdim.dense_cols(X, sel_idx)
    if Xs.shape[0] < 3:
        return 0.0
    k_clusters = int(sel._num_clusters) if sel._task == "clustering" else 2
    max_iter = sel.params.get("criterion_max_iter")
    if max_iter is None:
        max_iter = (sel.auto_criterion_max_iter
                    if sel_idx.size >= sel.auto_criterion_min_dim else 60)
    try:
        Wmat = _ndfs_fast_k(Xs, k_clusters, sel._alpha, sel._beta, sel._gamma,
                            seed=sel._sample_seed, max_iter=int(max_iter),
                            graph_k=graph_k)
        return float(np.sum(np.linalg.norm(Wmat, axis=1)))
    except Exception as e:  # noqa: BLE001
        log.warning("NDFS criterion failed k=%s (graph_k=%s): %s", sel_idx.size, graph_k, e)
        return 0.0


def compute_one_subset(method_id, sel, X_metric, selected, graph_k, yks=None):
    if method_id == "laplacian_score":
        return laplacian_criterion_k(sel, X_metric, selected, graph_k)
    if method_id == "spectrum":
        return spectrum_criterion_k(sel, X_metric, selected, graph_k)
    if method_id == "mcfs":
        return mcfs_criterion_k(X_metric, selected, yks)
    if method_id == "ndfs":
        return ndfs_criterion_k(sel, X_metric, selected, graph_k)
    raise KeyError(method_id)


# ------------------------------ IO / setup helpers ------------------------------
def path_criteria(out_root, dataset, graph_k, fsr_idx, k_subset, q, method_id):
    d = os.path.join(out_root, "cache", "criteria", dataset, f"graph_k{graph_k}")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"fsr{fsr_idx}_k{k_subset}_q{q}_{method_id}.npy")


def path_mcfs_y(out_root, dataset, graph_k):
    d = os.path.join(out_root, "cache", "mcfs_y", dataset)
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"graph_k{graph_k}.npy")


def path_ta(out_root, dataset, k_subset, q):
    d = os.path.join(out_root, "cache", "ta", dataset)
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"k{k_subset}_q{q}.npz")


def load_ta_matrix(out_root, dataset, k_subset, q, y, single_label):
    p = path_ta(out_root, dataset, k_subset, q)
    if os.path.exists(p):
        z = np.load(p, allow_pickle=False)
        acc = np.asarray(z["acc"])
        ari = np.asarray(z["ari"]) if "ari" in z and z["ari"].size else None
        nmi = np.asarray(z["nmi"]) if "nmi" in z and z["nmi"].size else None
        if acc.shape == (q, len(c.MODEL_ORDER)):
            return acc, ari, nmi
    labels_by_model = {}
    acc_cols, ari_cols, nmi_cols = [], [], []
    for model in c.MODEL_ORDER:
        labels, acc, _src = c.load_main_rawclust(dataset, k_subset, q, model)
        labels_by_model[model] = labels
        acc_cols.append(acc)
        if single_label:
            ari = np.array([adjusted_rand_score(y, lab) for lab in labels], dtype=float)
            nmi = np.array([normalized_mutual_info_score(y, lab, average_method="arithmetic")
                            for lab in labels], dtype=float)
        else:
            ari = np.full(q, np.nan)
            nmi = np.full(q, np.nan)
        ari_cols.append(ari)
        nmi_cols.append(nmi)
    acc = np.column_stack(acc_cols)
    ari = np.column_stack(ari_cols)
    nmi = np.column_stack(nmi_cols)
    np.savez_compressed(p, acc=acc, ari=ari, nmi=nmi,
                        models=np.asarray(c.MODEL_ORDER),
                        dataset=np.asarray(dataset), k=np.asarray(k_subset),
                        q=np.asarray(q))
    return acc, (ari if single_label else None), (nmi if single_label else None)


def make_exp_state(cfg, name, out_root):
    cfg2 = Config()
    cfg2.cache_dir = os.path.join(out_root, "cache", "_pipeline")
    cfg2.result_dir = os.path.join(out_root, "results_pipeline")
    os.makedirs(cfg2.cache_dir, exist_ok=True)
    os.makedirs(cfg2.result_dir, exist_ok=True)
    # Internal per-method parallelism off; outer joblib=jobs uses threads.
    cfg2.experiment["parallel"]["jobs"] = 1
    exp = DatasetExperiment(cfg2, name)
    exp.prepare()
    hd = exp._hd()
    selectors = {s.name: s for s in build_selectors(
        cfg2, "clustering", E2_METHODS, params_override=exp.params_override)}
    for s in selectors.values():
        s.with_highdim(hd, exp.task, exp.ds.num_clusters)
    return exp, selectors, hd


def run_dataset(cfg, name, out_root, levels, graph_ks, jobs, recompute_k5=False,
                verify_baseline_levels=0):
    exp, selectors, hd = make_exp_state(cfg, name, out_root)
    ds = exp.ds
    X_metric = np.asarray(getattr(ds, "X_scaled", ds.X), dtype=float)
    X_org = np.asarray(exp._org_for_side("test"), dtype=float)
    y = np.asarray(ds.y)
    multi = ds.multi_lbl_true is not None
    single_label = name in c.SINGLE_LABEL_DATASETS
    base_dirs = os.path.join(out_root, "cache")
    qc_rows = []
    t_ds = time.time()

    # Prepare MCFS Y for each needed graph_k once (skip k=5 in full mode unless recomputing).
    mcfs_y = {}
    for graph_k in graph_ks:
        if graph_k == 5 and not recompute_k5:
            continue
        p = path_mcfs_y(out_root, name, graph_k)
        if os.path.exists(p):
            mcfs_y[graph_k] = np.asarray(np.load(p, allow_pickle=False), dtype=float)
        else:
            t0 = time.time()
            yks = compute_mcfs_yks(X_metric, ds.num_clusters, graph_k)
            np.save(p, yks)
            mcfs_y[graph_k] = yks
            log.info("[%s] MCFS Y graph_k=%d built %.1fs shape=%s", name, graph_k,
                     time.time() - t0, yks.shape)

    # Ensure baseline rawclust copies exist only at experiment root once; TA cache uses main labels.
    for fsr_idx, (k_subset, q) in enumerate(levels):
        fsr = c.FSR_NOMINAL[fsr_idx] if fsr_idx < len(c.FSR_NOMINAL) else float(fsr_idx + 1) / 10
        subsets = c.load_main_subsets(name, k_subset, q)
        ta_acc, ta_ari, ta_nmi = load_ta_matrix(out_root, name, k_subset, q, y, single_label)
        # Enumerate columns needing work.
        jobs_list = []
        for graph_k in graph_ks:
            for method_id in E2_METHODS:
                cp = path_criteria(out_root, name, graph_k, fsr_idx, k_subset, q, method_id)
                # graph_k=5 in full mode: copy validated main metric column
                if graph_k == 5 and not recompute_k5:
                    if not os.path.exists(cp):
                        arr, _ = c.load_main_metric(name, method_id, k_subset, q)
                        np.save(cp, arr)
                    continue
                if os.path.exists(cp):
                    arr = np.asarray(np.load(cp, allow_pickle=False), dtype=float)
                    if arr.shape == (q,):
                        if (graph_k != 5) or not recompute_k5:
                            continue
                jobs_list.append((graph_k, method_id, cp))

        # For smoke recompute k=5 and verify; jobs include k=5.
        def run_col(graph_k, method_id, cp):
            sel = build_selectors(cfg, "clustering", [method_id],
                                  params_override=exp.params_override)[0]
            sel.with_highdim(hd, exp.task, ds.num_clusters)
            Xm = X_org if getattr(sel, "input", "standardized") == "raw" else X_metric
            yks = mcfs_y.get(graph_k)
            vals = np.empty(q, dtype=float)
            for i in range(q):
                vals[i] = compute_one_subset(method_id, sel, Xm, subsets[i], graph_k, yks)
            tmp = cp + ".tmp.npy"
            np.save(tmp, vals)
            os.replace(tmp, cp)
            return graph_k, method_id, time.time()

        if jobs_list:
            t0 = time.time()
            log.info("[%s] fsr%d k=%d q=%d: %d columns, jobs=%d", name, fsr_idx,
                     k_subset, q, len(jobs_list), jobs)
            for graph_k, method_id, _ in Parallel(n_jobs=jobs, prefer="threads")(
                    delayed(run_col)(gk, mid, cp) for gk, mid, cp in jobs_list):
                pass
            log.info("[%s] fsr%d k=%d: columns done %.1fs", name, fsr_idx, k_subset,
                     time.time() - t0)

        # Compute CAC rows for this level.
        ids = list(E2_METHODS)
        _all_ids, displays, directions = c.clustering_method_meta(cfg)
        ta = {"ACC": ta_acc}
        if single_label and ta_ari is not None:
            ta["ARI"] = ta_ari
            ta["NMI"] = ta_nmi
        for graph_k in graph_ks:
            metric_cols = []
            for mid in ids:
                p = path_criteria(out_root, name, graph_k, fsr_idx, k_subset, q, mid)
                if not os.path.exists(p):
                    raise RuntimeError(f"missing criterion {p}")
                metric_cols.append(np.asarray(np.load(p, allow_pickle=False), dtype=float).reshape(q))
            metrics = np.column_stack(metric_cols)
            rows = c.compute_condition_rows(
                name, fsr_idx, fsr, k_subset, q, metrics, ta,
                c.MODEL_ORDER, ids, displays, directions,
                extra={"graph_k": int(graph_k)})
            if graph_k == 5 and recompute_k5:
                for mid in ids:
                    main_arr, _ = c.load_main_metric(name, mid, k_subset, q)
                    rec = np.asarray(np.load(path_criteria(out_root, name, 5, fsr_idx,
                                                           k_subset, q, mid),
                                             allow_pickle=False), dtype=float)
                    maxdiff = float(np.max(np.abs(rec - main_arr)))
                    qc_rows.append({
                        "dataset": name, "fsr_idx": fsr_idx, "k_subset": k_subset,
                        "q": q, "method_id": mid, "graph_k": 5,
                        "max_abs_diff_vs_main": maxdiff,
                        "passed": bool(maxdiff <= TOL),
                    })
                    log.info("[QC %s] %s graph_k=5 k=%d maxdiff=%.3e %s", name, mid,
                             k_subset, maxdiff, "PASS" if maxdiff <= TOL else "FAIL")
        log.info("[%s] fsr%d k=%d scored", name, fsr_idx, k_subset)

    if qc_rows:
        qdf = pd.DataFrame(qc_rows)
        if not qdf["passed"].all():
            raise RuntimeError("smoke baseline QC failed: " + str(qdf[~qdf["passed"]].to_dict("records")))
    log.info("[%s] done in %.1fs", name, time.time() - t_ds)
    return qc_rows


def collect_rows(out_root, datasets, levels_by_ds=None):
    rows = []
    root = os.path.join(out_root, "results", "unit")
    if not os.path.isdir(root):
        return pd.DataFrame()
    for ds in datasets:
        d = os.path.join(root, ds)
        if not os.path.isdir(d):
            continue
        for p in sorted(glob.glob(os.path.join(d, "*.csv"))):
            rows.append(pd.read_csv(p))
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def write_summary(unit_df, out_root):
    if unit_df.empty:
        return None, None
    outd = os.path.join(out_root, "results")
    os.makedirs(outd, exist_ok=True)
    unit_path = os.path.join(outd, "unit_graph_k.csv")
    unit_df.to_csv(unit_path, index=False, encoding="utf-8")
    # Aggregate: per dataset/fsr/graph_k/method/model/objective rows are unit.
    # Method-level per graph_k/objective: mean CAC over dataset x fsr x model.
    # Treat Yeast as ACC-only naturally (no ARI/NMI rows).
    g = unit_df.groupby(["graph_k", "objective", "method_id", "method"], as_index=False)
    summ = g.agg(
        n_cells=("cac_spearman", "size"),
        n_datasets=("dataset", "nunique"),
        mean_cac=("cac_spearman", "mean"),
        sd_cac=("cac_spearman", "std"),
        mean_abs_cac=("cac_spearman", lambda s: float(np.mean(np.abs(s)))),
        max_abs_cac=("cac_spearman", lambda s: float(np.max(np.abs(s)))),
        frac_abs_gt_0139=("cac_spearman", lambda s: float(np.mean(np.abs(s) > 0.139))),
    )
    summ_path = os.path.join(outd, "summary_graph_k_by_method.csv")
    summ.to_csv(summ_path, index=False, encoding="utf-8")
    return unit_path, summ_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--max-levels", type=int, default=5)
    ap.add_argument("--graph-ks", nargs="*", type=int, default=GRAPH_KS)
    ap.add_argument("--jobs", type=int, default=18)
    ap.add_argument("--out-subdir", default="full")
    ap.add_argument("--recompute-k5", action="store_true")
    ap.add_argument("--verify-baseline-levels", type=int, default=0)
    args = ap.parse_args()

    out_root = os.path.join(c.ROOT, "graph_k_sensitivity", args.out_subdir)
    c.ensure_dir(out_root)
    c.configure_logging(os.path.join(c.ROOT, "logs", f"graph_k_sensitivity_{args.out_subdir}.log"))
    names = args.datasets or c.CLUSTERING_DATASETS
    levels_by_ds = {name: c.parse_subset_levels(name, args.max_levels) for name in names}
    # Cache raw labels used by the TA side (copies from the main cache, read-only source).
    mo = os.path.join(out_root, "cache")
    c.copy_rawclust_to_dir(mo, names, levels_by_ds)
    cfg = Config()
    all_qc = []
    for name in names:
        levels = levels_by_ds[name]
        qcs = run_dataset(cfg, name, out_root, levels, args.graph_ks, args.jobs,
                          recompute_k5=args.recompute_k5)
        all_qc.extend(qcs)
        # accumulate per-dataset unit rows
        # gather from a sidecar written below if needed
    # Save summaries for available datasets by recomputing rows from caches
    # (lightweight; TA and criterion arrays are cached).
    # For full run and partial run, write unit file fresh from what is available.
    rows = []
    _ids, displays, directions = c.clustering_method_meta(cfg)
    for name in names:
        levels = levels_by_ds[name]
        y = None
        # need y only for ARI/NMI; load from dataset once
        exp, _sels, _hd = make_exp_state(cfg, name, out_root)
        y = np.asarray(exp.ds.y)
        single_label = name in c.SINGLE_LABEL_DATASETS
        for fsr_idx, (k_subset, q) in enumerate(levels):
            fsr = c.FSR_NOMINAL[fsr_idx]
            ta_acc, ta_ari, ta_nmi = load_ta_matrix(out_root, name, k_subset, q, y, single_label)
            ta = {"ACC": ta_acc}
            if single_label and ta_ari is not None:
                ta["ARI"] = ta_ari
                ta["NMI"] = ta_nmi
            for graph_k in args.graph_ks:
                cols = []
                ok = True
                for mid in E2_METHODS:
                    p = path_criteria(out_root, name, graph_k, fsr_idx, k_subset, q, mid)
                    if not os.path.exists(p):
                        ok = False
                        break
                    cols.append(np.asarray(np.load(p, allow_pickle=False), dtype=float).reshape(q))
                if not ok:
                    continue
                rows.extend(c.compute_condition_rows(
                    name, fsr_idx, fsr, k_subset, q, np.column_stack(cols), ta,
                    c.MODEL_ORDER, E2_METHODS, displays, directions,
                    extra={"graph_k": int(graph_k)}))
        # per-dataset rows can be persisted as we go in this loop later
    unit_df = pd.DataFrame(rows)
    if not unit_df.empty:
        # also write per-dataset units
        for name in names:
            outd = os.path.join(out_root, "results", "unit", name)
            os.makedirs(outd, exist_ok=True)
            sub = unit_df[unit_df["dataset"] == name]
            if not sub.empty:
                sub.to_csv(os.path.join(outd, "cac.csv"), index=False, encoding="utf-8")
    unit_path, summ_path = write_summary(unit_df, out_root)
    if all_qc:
        pd.DataFrame(all_qc).to_csv(os.path.join(out_root, "results", "smoke_qc.csv"),
                                    index=False, encoding="utf-8")
    if unit_path:
        print(f"[done] unit={unit_path} summary={summ_path} rows={len(unit_df)}")
    else:
        print("[done] no rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())