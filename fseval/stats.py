"""Shared base statistics cached per component so each component invalidates independently."""
from __future__ import annotations

import hashlib
import inspect
import os
import textwrap
import ast

import numpy as np
import pandas as pd
from sklearn.feature_selection import f_classif, f_regression, mutual_info_classif, mutual_info_regression
from sklearn.metrics.pairwise import cosine_similarity
from skfeature.function.similarity_based import SPEC

from . import highdim
from .entropy_dual import similarity_entropy_full, svd_entropy_dual
from .skrebate_compat import make_relieff
from .logging_utils import get_logger
from .methods._legacy_metrics import (
    laplacian_score, similarity_entropy, svd_entropy, variance_score,
    mcfs_parameter,
)

log = get_logger()

FSF_ORDER_CLASSIFICATION = [
    "variance", "sim_entropy", "rep_entropy", "laplacian_score", "spectrum",
    "mutual_correlation", "mici", "mdcm", "linear_dependency", "mpmr",
    "mcfs", "rspca", "anova_f", "relieff", "information_gain", "mrmr", "erfs",
    # added methods (classification)
    "cmim", "disr", "fcbf", "dcor", "bahsic", "ndfs", "inf_fs", "sis",
    "hiton_pc", "fsmwk", "hsiclasso", "concrete_ae", "cart",
]
FSF_ORDER_REGRESSION = [
    "variance", "sim_entropy", "rep_entropy", "laplacian_score", "spectrum",
    "mutual_correlation", "mici", "mdcm", "linear_dependency", "mpmr",
    "mcfs", "rspca", "anova_f", "information_gain", "mrmr", "erfs",
    # added methods (regression; ReliefF=clf, RReliefF=reg, NDFS=unsupervised)
    "cmim", "disr", "fcbf", "dcor", "bahsic", "ndfs", "inf_fs", "sis",
    "hiton_pc", "fsmwk", "rrelieff", "hsiclasso", "concrete_ae", "cart",
]
FSF_ORDER_CLUSTERING = [
    "variance", "sim_entropy", "rep_entropy", "laplacian_score", "spectrum",
    "mutual_correlation", "mici", "mdcm", "linear_dependency", "mpmr",
    "mcfs", "rspca",
    # added methods (unsupervised)
    "ndfs", "inf_fs", "fsmwk", "concrete_ae",
]

COMPONENTS = ("variance", "entropy", "laplacian", "anova",
              "mutual_info", "relieff", "rrelieff", "mcfs", "mrmr_corr")

# scores key -> owning component (also used by statkeys to resolve dependencies).
SCORE_TO_COMPONENT = {
    "variance": "variance",
    "sim_entropy": "entropy",
    "rep_entropy": "entropy",
    "laplacian_score": "laplacian",
    "anova_f": "anova",
    "information_gain": "mutual_info",
    "relieff": "relieff",
    "rrelieff": "rrelieff",
}
GROUP_TO_COMPONENT = {
    "matrices": "entropy",
    "mcfs": "mcfs",
}

# Modules each component depends on (changes there alter component values).
# NOTE 2026-12-01: the relieff criterion's wide-matrix branch now calls
# methods/relieff.py::_fit_scores, but that module is deliberately NOT listed
# below: adding it would rekey every cached relieff component (24 datasets).
# If methods/relieff.py or methods/relieff_vec.py is ever edited, the relieff
# component key must be rekeyed manually in the same commit.
_COMP_MODULES = {
    "variance": ["highdim.py", "methods/_legacy_metrics.py"],
    "entropy": ["highdim.py", "entropy_dual.py", "spectral_gram.py", "methods/_legacy_metrics.py"],
    "laplacian": ["highdim.py", "methods/_legacy_metrics.py"],
    "anova": ["highdim.py"],
    "mutual_info": ["highdim.py", "fast_ig.py"],
    "relieff": ["highdim.py", "relieff_vec.py", "skrebate_compat.py"],
    "rrelieff": ["highdim.py", "methods/rrelieff.py"],
    "mcfs": ["highdim.py", "methods/_legacy_metrics.py"],
    "mrmr_corr": ["highdim.py"],
}

# High-dim knobs affecting each component (included in key to avoid stale hits).
_COMP_KNOBS = {
    "variance": (),
    "entropy": ("max_features_full_stats", "ultra_features", "sample_seed", "gram_shared"),
    "laplacian": ("max_features_full_stats", "max_samples_for_graph", "sample_seed"),
    "anova": ("ultra_features", "max_features_full_stats"),
    "mutual_info": ("ultra_features", "max_features_full_stats", "ig_binary"),
    "relieff": ("max_features_full_stats", "ultra_features", "max_samples_for_graph", "sample_seed"),
    "rrelieff": ("max_features_full_stats", "ultra_features", "sample_seed"),
    "mcfs": ("max_features_full_stats", "sample_seed"),
    "mrmr_corr": (),
}

_FSEVAL_ROOT = os.path.dirname(os.path.abspath(__file__))


def _ast_digest(path: str) -> str:
    with open(path, encoding="utf-8") as f:
        tree = ast.parse(f.read(), filename=path)
    return hashlib.sha1(ast.dump(tree, annotate_fields=True,
                                 include_attributes=False).encode()).hexdigest()


def _func_digest(fn) -> str:
    """AST digest of a function body (ignores docstring/comments; logic and constants matter)."""
    src = textwrap.dedent(inspect.getsource(fn))
    node = ast.parse(src)
    for n in ast.walk(node):
        if isinstance(n, ast.FunctionDef):
            body = n.body
            if body and isinstance(body[0], ast.Expr) and \
                    isinstance(getattr(body[0], "value", None), ast.Constant) and \
                    isinstance(body[0].value.value, str):
                n.body = body[1:] or [ast.Pass()]
            break
    return hashlib.sha1(ast.dump(node, annotate_fields=True,
                                 include_attributes=False).encode()).hexdigest()


def component_hash(name: str, highdim_cfg: dict) -> str:
    """Cache key for one component: its code + dependent modules + affecting high-dim knobs."""
    fn = getattr(SharedStats, "_c_" + name)
    parts = [_func_digest(fn)]
    for rel in _COMP_MODULES.get(name, ()):
        p = os.path.join(_FSEVAL_ROOT, rel)
        if os.path.isfile(p):
            parts.append(_ast_digest(p))
    for knob in _COMP_KNOBS.get(name, ()):
        parts.append(f"{knob}={highdim_cfg.get(knob)}")
    return hashlib.sha1("|".join(parts).encode()).hexdigest()[:10]


def component_hashes(highdim_cfg: dict) -> dict[str, str]:
    return {c: component_hash(c, highdim_cfg) for c in COMPONENTS}


class _Store(dict):
    """Lazy stats container: a missing key triggers loading/computing its owning component."""

    def __init__(self, owner, group, mapping=None):
        super().__init__(mapping or {})
        self._owner = owner
        self._group = group

    def __reduce__(self):
        # Degrade to a plain dict in joblib workers (owner need not be pickled).
        return (dict, (dict(self),))

    def __missing__(self, key):
        comp = self._owner._component_for(self._group, key)
        if comp is None:
            raise KeyError(key)
        self._owner.ensure(comp)
        return dict.__getitem__(self, key)


class SharedStats:
    """Base stats on the metric-side matrix (test for clf/reg, full for clustering), cached per component."""

    def __init__(self, X_metric, y_metric, X_org, task, num_clusters,
                 highdim_cfg: dict, n_jobs: int = 1, cache=None,
                 namespace: str = "", needed=None):
        self.task = task
        self.p = X_metric.shape[1]
        self.n = X_metric.shape[0]
        self.highdim_cfg = highdim_cfg
        self.max_full = highdim_cfg["max_features_full_stats"]
        self.max_graph = highdim_cfg.get("max_samples_for_graph")
        self.seed = highdim_cfg["sample_seed"]
        self.full = self.p <= self.max_full
        self.n_jobs = n_jobs
        self.num_clusters = num_clusters
        self.fsf_order = (FSF_ORDER_CLUSTERING if task == "clustering"
                          else FSF_ORDER_REGRESSION if task == "regression"
                          else FSF_ORDER_CLASSIFICATION)

        self._cache = cache
        self._ns = namespace
        self._done: set[str] = set()
        self.scores = _Store(self, "scores")
        self.matrices = _Store(self, "matrices")
        self.mrmr = _Store(self, "mrmr")
        self.mcfs = _Store(self, "mcfs")

        self._prepare(X_metric, y_metric, X_org, n_jobs)
        for name in (needed if needed is not None else COMPONENTS):
            if name in COMPONENTS:
                self.ensure(name)

    # ---------------- preprocessing (shared, cheap) ----------------
    def _prepare(self, X, y, X_org, n_jobs):
        self.X, self.y, self.X_org = X, y, X_org
        ultra_lim = int(self.highdim_cfg.get("ultra_features", 50000))
        if self.p <= ultra_lim:
            if hasattr(X, "toarray"):
                X = X.toarray()
            if X_org is not None and hasattr(X_org, "toarray"):
                X_org = X_org.toarray()
        self.X, self.X_org = X, X_org
        self.ultra = self.p > ultra_lim
        if self.ultra:
            self._f_idx = highdim.subsample_features(self.p, self.max_full, self.seed)
            self.X_eff = _dense_cols(X, self._f_idx)
        else:
            self._f_idx = None
            self.X_eff = X
        self._Xg = None

    def _extend(self, a):
        return highdim.extend_scores_to_full(a, self._f_idx, self.p) if self.ultra else a

    @property
    def Xg(self):
        """Matrix for graph methods (row-subsampled, densified when needed)."""
        if self._Xg is None:
            if self.ultra:
                Xg = self.X_eff
            else:
                rows = (highdim.subsample_rows(self.n, self.max_graph, self.seed)
                        if self.max_graph is not None else None)
                Xg = self.X[rows] if rows is not None else self.X
                if hasattr(Xg, "toarray"):
                    Xg = Xg.toarray()
            self._Xg = Xg
        return self._Xg

    # ---------------- component dispatch ----------------
    def _component_for(self, group, key):
        if group == "scores":
            return SCORE_TO_COMPONENT.get(key)
        if group in GROUP_TO_COMPONENT:
            return GROUP_TO_COMPONENT[group]
        if group == "mrmr":
            return "mrmr_corr" if key == "corr_matrix" else "anova"
        return None

    def ensure(self, name: str):
        if name in self._done:
            return
        payload = None
        path = None
        if self._cache is not None:
            path = self._cache.shared_comp_path(self._ns, name,
                                                component_hash(name, self.highdim_cfg))
            if os.path.exists(path):
                payload = self._cache.load_pkl(path)
        if payload is None:
            import time as _t
            t0 = _t.time()
            payload = getattr(self, "_c_" + name)()
            msg = "[shared-stats] %s done in %.1fs%s" % (
                name, _t.time() - t0, "" if self._cache is not None else " (uncached)")
            log.info(msg)
            print(msg, flush=True)
            if path is not None:
                self._cache.save_pkl(path, payload)
        for group, kv in payload.items():
            dict.update(self._get_store(group), kv)
        self._done.add(name)

    def _get_store(self, group):
        return {"scores": self.scores, "matrices": self.matrices,
                "mrmr": self.mrmr, "mcfs": self.mcfs}[group]

    # ---------------- components ----------------
    def _c_variance(self):
        X = self.X_org if self.X_org is not None else self.X
        return {"scores": {"variance": variance_score(X)}}

    def _c_entropy(self):
        X = self.X
        out_s, out_m = {}, {}
        if self.full:
            sim = np.abs(cosine_similarity(X.T))
            sim[sim > 1] = 1
            out_m["similarity"] = sim
            out_s["sim_entropy"] = similarity_entropy(X, similarity_matrix=sim)
            out_m["covariance"] = np.cov(X, rowvar=False)
            # similarity_org: cosine similarity of raw X_org, used by MICI.
            if self.X_org is not None:
                Xo = (self.X_org.toarray() if hasattr(self.X_org, "toarray")
                      else np.asarray(self.X_org, dtype=float))
                so = np.abs(cosine_similarity(Xo.T))
                so[so > 1] = 1
                out_m["similarity_org"] = so
            out_m["autocorrelation"] = X.T @ X
        else:
            # Same formula, chunked: exact and memory-safe for very large p.
            out_s["sim_entropy"] = similarity_entropy_full(X)
        return {"scores": out_s, "matrices": out_m}

    def _c_laplacian(self):
        return {"scores": {"laplacian_score": self._extend(laplacian_score(self.Xg))}}

    def _c_anova(self):
        if self.task == "classification":
            F_values, _ = f_classif(self.X, self.y)
        else:
            F_values, _ = f_regression(self.X, self.y)
        F = np.nan_to_num(F_values, nan=0.0, posinf=0.0, neginf=0.0)
        return {"scores": {"anova_f": F}, "mrmr": {"F_values": F}}

    def _c_mutual_info(self):
        if (self.task == "classification"
                and bool(self.highdim_cfg.get("ig_binary", False))):
            from .fast_ig import binary_ig_scores
            mi = binary_ig_scores(self.X, self.y)
        elif self.task == "classification":
            mi = self._extend(
                mutual_info_classif(self.X_eff, self.y, random_state=42))
        else:
            mi = self._extend(
                mutual_info_regression(self.X_eff, self.y, random_state=42))
        return {"scores": {"information_gain": np.asarray(mi, dtype=float)}}

    def _c_relieff(self):
        if self.ultra or self.p > self.max_full:
            # Wide-matrix path: reuse the selection-side ReliefF scorer so the
            # criterion evaluates the same objective as the method itself
            # (skrebate-equivalent accumulation, hits included, per-class
            # count normalisation).  The previous short-cut scored subsets with
            # a misses-only distance sum, which is a different quantity.
            from .methods.relieff import _fit_scores
            X = self.X_eff
            if hasattr(X, "toarray"):
                X = X.toarray()
            X = np.asarray(X, dtype=float)
            y = np.asarray(self.y)
            if self.max_graph is not None and X.shape[0] > self.max_graph:
                rng = np.random.default_rng(self.seed)
                sub = rng.choice(X.shape[0], self.max_graph, replace=False)
                X, y = X[sub], y[sub]
            n_neighbors = min(100, int(np.ceil(0.3 * X.shape[0])))
            return {"scores": {"relieff": self._extend(
                _fit_scores(X, y, n_neighbors, self.seed))}}
        from skrebate import ReliefF
        n_neighbors = min(100, int(np.ceil(0.3 * self.n)))
        rlf = make_relieff(n_neighbors=n_neighbors,
                           n_features_to_select=self.p, n_jobs=self.n_jobs)
        rlf_X, rlf_y = self.X, self.y
        if self.max_graph is not None and self.n > self.max_graph:
            rng = np.random.default_rng(self.seed)
            sub = rng.choice(self.n, self.max_graph, replace=False)
            rlf_X, rlf_y = self.X[sub], self.y[sub]
        np.random.seed(self.seed)
        rlf.fit(rlf_X, rlf_y)
        return {"scores": {"relieff": np.asarray(rlf.feature_importances_, dtype=float)}}

    def _c_rrelieff(self):
        from .methods.rrelieff import rrelieff_scores
        if self.ultra or self.p > self.max_full:
            return {"scores": {"rrelieff": self._extend(
                rrelieff_scores(self.X_eff, self.y, seed=self.seed))}}
        return {"scores": {"rrelieff": rrelieff_scores(self.X, self.y, seed=self.seed)}}

    def _c_mcfs(self):
        """MCFS: kNN graph + eigsh for first k_clusters eigenvectors (only yks used); fixed v0 for reproducibility."""
        import scipy.sparse as sp
        from scipy.sparse.linalg import eigsh
        from skfeature.utility.construct_W import construct_W

        k_clusters = self.num_clusters if self.task == "clustering" else 2
        # construct_W normalizes in place, so copy; sparse inputs densified (graph methods need dense).
        Xc = (self.X.toarray() if hasattr(self.X, "toarray")
              else np.array(self.X, dtype=float, copy=True))
        W = sp.csr_matrix(construct_W(Xc, neighbor_mode="knn",
                                      weight_mode="binary", k=5))
        d = np.asarray(np.abs(W.sum(axis=1))).ravel()
        D = sp.diags(d, format="csr")
        L = D - W
        _, yks = eigsh(A=L, k=k_clusters, M=D, which="LM", sigma=0.01,
                       tol=1e-6, maxiter=10000, v0=np.ones(Xc.shape[0]))
        return {"mcfs": {"yks": yks, "x_corr": None, "xty": None}}

    def _c_mrmr_corr(self):
        return {"mrmr": {"corr_matrix": self.matrices.get("correlation")}}


def _dense_cols(X, cols) -> np.ndarray:
    """Select given columns of X and densify (toarray for sparse); bounded, memory-safe."""
    import scipy.sparse as sp
    Xs = X[:, cols]
    if sp.issparse(Xs):
        return np.asarray(Xs.toarray(), dtype=float)
    return np.asarray(Xs, dtype=float)


# Default component set per task: derived from FSF order; clustering skips supervised-only components.
def default_components(task: str) -> tuple:
    if task == "clustering":
        return ("variance", "entropy", "laplacian", "mcfs", "mrmr_corr")
    if task == "regression":
        return ("variance", "entropy", "laplacian", "anova",
                "mutual_info", "rrelieff", "mcfs", "mrmr_corr")
    return ("variance", "entropy", "laplacian", "anova",
            "mutual_info", "relieff", "mcfs", "mrmr_corr")
