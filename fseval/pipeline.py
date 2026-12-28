"""Full per-dataset experiment pipeline: prepare, baseline, metrics, methods, evaluate."""
from __future__ import annotations

import copy
import math
import os
import threading
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from . import evaluation as ev
from .cache import Cache
from .config import Config
from .datasets import load_dataset
from .logging_utils import get_logger
from .methods import build_selectors, registry_ids


from .models import build_models, effective_model_specs
from .stats import (FSF_ORDER_CLASSIFICATION, FSF_ORDER_REGRESSION,
                    FSF_ORDER_CLUSTERING, SharedStats)

log = get_logger()

# Train-only standardization protocol (2026-11-25): for datasets with a
# train/test split, the scaler is fitted on train rows only and applied to both
# sides.  Clustering and pre_split datasets keep their existing global view.
# Old caches stay on disk and are never read by the new split-dataset tag.
DATA_CACHE_TAG = "rawtrain-v1"
LEGACY_CACHE_TAG = "globalstd-v1"

# Criterion paths whose per-subset work is heavy enough that subset-level
# parallelism wins even after the method-level pool has been filled.  They are
# scheduled first, in the parent process, so the two pools never nest.
_HEAVY_CRITERION_METHODS = frozenset({"spectrum", "concrete_ae", "rep_entropy"})


def _criterion_subset_job(sel, stats, Xm, y_metric, X_org, subset):
    return float(sel.criterion(stats, Xm, y_metric, X_org, subset))


def _subset_index_job(sel, stats, Xm, y_metric, X_org, subset, idx):
    """Same call as ``_criterion_subset_job``, tagged with its subset index."""
    return idx, float(sel.criterion(stats, Xm, y_metric, X_org, subset))



def _cluster_labels_to_acc(labels, y_true, multi_lbl_true, X_select):
    """Clustering accuracy; KNN reassigns noise points for multi-label data."""
    labels = np.asarray(labels)
    if multi_lbl_true is not None:
        if labels.min() < 0:
            if labels.max() < 0:
                labels.fill(0)
            else:
                noise_mask = (labels == -1)
                knn = NearestNeighbors(n_neighbors=1).fit(X_select[~noise_mask])
                _, idx = knn.kneighbors(X_select[noise_mask])
                labels[noise_mask] = labels[~noise_mask][idx.flatten()]
        from .methods._legacy_metrics import evaluate_clustering
        acc, _, _ = evaluate_clustering(multi_lbl_true, labels)
        return acc
    from .methods._legacy_metrics import cluster_acc
    return cluster_acc(y_true, labels)


class DatasetExperiment:
    def __init__(self, cfg: Config, dataset_name: str, force: bool = False,
                 params_override: dict | None = None):
        self.cfg = cfg
        self.ds_name = dataset_name
        self.ds_cfg = cfg.dataset(dataset_name)
        self.task = self.ds_cfg["task"]
        self.force = force
        # Per-dataset method params (e.g. Riboflavin's small-n settings) merged with
        # CLI overrides; CLI wins for the same method/key.
        merged = {mid: dict(vals) for mid, vals in (self.ds_cfg.get("method_params") or {}).items()}
        for mid, vals in (params_override or {}).items():
            merged.setdefault(mid, {}).update(vals)
        self.params_override = merged
        self.pre_split = bool(self.ds_cfg.get("pre_split", False))
        cache_tag = (LEGACY_CACHE_TAG
                     if self.task == "clustering" or self.pre_split
                     else DATA_CACHE_TAG)
        self.cache = Cache(cfg.cache_dir, f"{dataset_name}__{cache_tag}")
        self.result_dir = os.path.join(cfg.result_dir, dataset_name)
        os.makedirs(self.result_dir, exist_ok=True)

        self.ds = None
        self.models = None
        self.num_sets = None
        self.side = "test" if self.task != "clustering" else "full"
        order = (FSF_ORDER_CLUSTERING if self.task == "clustering"
                 else FSF_ORDER_REGRESSION if self.task == "regression"
                 else FSF_ORDER_CLASSIFICATION)
        # Temp method exclusion via FSEVAL_EXCLUDE; only affects this run.
        excl = {m.strip() for m in os.environ.get("FSEVAL_EXCLUDE", "").split(",") if m.strip()}
        self.excluded = sorted(m for m in order if m in excl)
        self.fsf_order = [m for m in order if m not in excl]
        if self.excluded:
            log.info("[%s] FSEVAL_EXCLUDE active, skipping methods: %s",
                     dataset_name, ",".join(self.excluded))

    def _hd(self) -> dict:
        """High-dim/sampling config: global highdim section plus per-dataset override."""
        base = dict(self.cfg.experiment["highdim"])
        # Nested-parallel guard for methods that open their own thread pool.
        # This is not part of any stats component hash and is ignored by methods
        # that do not read it.
        base["_pipeline_jobs"] = int(self.cfg.experiment["parallel"]["jobs"])
        override = self.ds_cfg.get("highdim") or {}
        base.update(override)
        return base

    # ------------------------------------------------------------------
    @staticmethod
    def _nonconstant_cols(A) -> np.ndarray:
        """Boolean mask of the columns of A that are not constant (NaN ignored)."""
        if hasattr(A, "toarray"):
            A = A.toarray()
        A = np.asarray(A)
        return np.nanmax(A, axis=0) != np.nanmin(A, axis=0)

    def _drop_constant_columns(self, ds, ref):
        """Remove the columns that are constant on the fitting side `ref`.

        `ref` holds the TRAINING rows (the full matrix for clustering), so the
        test side never decides which columns survive.  Every stored matrix of
        the dataset is restricted to the kept columns.
        """
        keep = self._nonconstant_cols(ref)
        if bool(keep.all()):
            return ds
        p_old, p_new = int(keep.size), int(keep.sum())
        for attr in ("X", "X_org", "X_train", "X_test", "X_org_train", "X_org_test"):
            M = getattr(ds, attr, None)
            if M is not None:
                setattr(ds, attr, M[:, keep])
        log.info("[%s] dropped %d constant column(s) of the fitting side: p %d -> %d",
                 self.ds_name, p_old - p_new, p_old, p_new)
        return ds

    def prepare(self):
        if self.ds is not None:
            return self
        ds = load_dataset(self.ds_name, self.cfg.dataset_file(self.ds_name), self.ds_cfg)
        p = ds.n_features
        log.info("[%s] loaded: %s, n=%d, p=%d, task=%s",
                 self.ds_name, ds, ds.X.shape[0] if ds.X is not None else ds.X_train.shape[0], p, self.task)

        if ds.pre_split or self.task == "clustering":
            ds = self._drop_constant_columns(
                ds, ds.X if ds.X is not None else ds.X_org_train)
            if self.task == "clustering":
                ds.X_org = ds.X
                ds.X_scaled = (StandardScaler().fit_transform(ds.X)
                               if getattr(ds, "standardize", True) else ds.X)
            self.ds = ds
            return self

        split_cfg = self.ds_cfg.get("split", {})
        test_size = split_cfg.get("test_size", self.cfg.experiment["split"]["test_size"])
        rstate = split_cfg.get("random_state", self.cfg.experiment["split"]["random_state"])

        # Split (cache indices for reproducibility).
        splits_path = self.cache.splits_path()
        if self.cache.has(splits_path) and not self.force:
            log.info("cache hit: splits/%s", os.path.basename(splits_path))
            idx = self.cache.load_pkl(splits_path)
        else:
            n = ds.X.shape[0]
            idx = train_test_split(np.arange(n), test_size=test_size, random_state=rstate)
            self.cache.save_pkl(splits_path, idx)
        tr_idx, te_idx = idx

        # Constant columns (2026-11-25): decided on the TRAINING rows only.
        ds = self._drop_constant_columns(ds, ds.X[tr_idx])

        # Protocol decision (2026-11-24): keep the experiment's fixed
        # Train-only standardization (2026-11-25): fit the scaler on the
        # training rows only, then transform both sides.  Raw matrices remain
        # separate for selectors that declare raw input.
        raw_tr, raw_te = ds.X[tr_idx], ds.X[te_idx]
        ds.X_org_train, ds.X_org_test = raw_tr, raw_te
        if getattr(ds, "standardize", True):
            sc = StandardScaler().fit(raw_tr)
            ds.X_train = sc.transform(raw_tr)
            ds.X_test = sc.transform(raw_te)
        else:
            ds.X_train, ds.X_test = raw_tr, raw_te
        ds.y_train, ds.y_test = ds.y[tr_idx], ds.y[te_idx]
        self.ds = ds
        return self

    def _org_for_side(self, side: str):
        """Raw matrix for the given side; pre_split datasets return per-side matrices."""
        if side == "train" and self.ds.X_org_train is not None:
            return self.ds.X_org_train
        if side == "test" and self.ds.X_org_test is not None:
            return self.ds.X_org_test
        return self.ds.X_org

    def _num_sets(self) -> np.ndarray:
        if self.num_sets is None:
            # Prefer explicit per-dataset levels; rescale by min(n_train, n_test, p) when p >> n.
            preset = self.ds_cfg.get("num_sets")
            if preset:
                self.num_sets = np.asarray(sorted(int(k) for k in preset), dtype=int)
                return self.num_sets
            # FSR base = min(n_train, n_test, p); k cannot exceed the available samples.
            fsr = self.cfg.experiment["fsr"]
            base = self.fsr_base()
            levels = np.ceil((np.linspace(fsr["start"], fsr["end"],
                                          fsr["num_steps"]) - 1e-8) * base).astype(int)
            self.num_sets = np.unique(np.clip(levels, 1, max(1, base)))
        return self.num_sets

    def fsr_base(self) -> int:
        """FSR base = min(n_train, n_test, p); min(n, p) if unsplit (clustering)."""
        p = self.ds.n_features
        if self.task == "clustering" or getattr(self.ds, "pre_split", False):
            X = self.ds.X if self.ds.X is not None else self.ds.X_train
            n = 0 if X is None else X.shape[0]
        else:
            n_tr = 0 if self.ds.X_train is None else self.ds.X_train.shape[0]
            n_te = 0 if self.ds.X_test is None else self.ds.X_test.shape[0]
            n = min(x for x in (n_tr, n_te) if x) if (n_tr or n_te) else p
        return int(min(n or p, p))

    def _q_eff(self, k: int) -> int:
        q = int(self.cfg.experiment["random"]["q"])
        p = self.ds.n_features
        if k < 5 or p - k < 5:
            return int(min(q, math.comb(p, k)))
        return q

    # ------------------------------------------------------------------
    # Stage 1: random baseline
    # ------------------------------------------------------------------
    def run_baseline(self, jobs: int = 1):
        self.prepare()
        model_items_all = self._model_items()
        if self.task == "clustering":
            X_all, y_all = self.ds.X, self.ds.y
            multi_lbl = self.ds.multi_lbl_true
        else:
            X_all = y_all = None
            multi_lbl = None
        seed = int(self.cfg.experiment["random"]["seed"])
        p = self.ds.n_features
        mhs = self._model_hashes(model_items_all)

        for k in self._num_sets():
            q_eff = self._q_eff(k)
            subsets_path = self.cache.subsets_path(self.task, k, q_eff, seed)
            missing = []
            for name, model in model_items_all:
                bp = self.cache.baseline_model_path(
                    self.task, k, q_eff, seed, mhs[name], name)
                rp = self.cache.rawpred_path(
                    self.task, k, q_eff, seed, mhs[name], name)
                raw_ok = (self.task != "classification" or self.cache.has(rp))
                if self.force or not self.cache.has(bp) or not raw_ok:
                    missing.append((name, model))
            if not missing:
                log.info("[%s][baseline] k=%d: all %d model caches present",
                         self.ds_name, k, len(model_items_all))
                continue
            if self.cache.has(subsets_path) and not self.force:
                log.info("cache hit: subsets/%s", os.path.basename(subsets_path))
                subsets = self.cache.load_npy(subsets_path)
            else:
                subsets = self._draw_subsets(k, q_eff, p, seed)
                self.cache.save_npy(subsets_path, subsets)
            log.info("[%s][baseline] k=%d, q=%d, models to compute=%s",
                     self.ds_name, k, q_eff, ",".join(n for n, _ in missing))

            if jobs > 1 and q_eff > 1:
                rows = joblib.Parallel(n_jobs=jobs, backend=self.cfg.experiment["parallel"]["backend"])(
                    joblib.delayed(self._eval_subset)(self.ds, subsets[i], missing, multi_lbl)
                    for i in range(q_eff))
            else:
                rows = [self._eval_subset(self.ds, s, missing, multi_lbl)
                        for s in subsets]

            for c, (name, _) in enumerate(missing):
                accs = np.array([r[0][c] for r in rows], dtype=float)
                bp = self.cache.baseline_model_path(
                    self.task, k, q_eff, seed, mhs[name], name)
                self.cache.save_npy(bp, accs)
            self._save_baseline_outputs(k, q_eff, seed, missing, rows, multi_lbl)
        return self

    def _ensure_models(self):
        """Build the configured estimator list after the dataset is prepared."""
        if self.ds is None:
            self.prepare()
        if self.models is None:
            self.build_models()
        return self.models

    def _model_items(self):
        self._ensure_models()
        return list(self.models.items())

    def _model_hashes(self, model_items=None):
        """Per-model cache keys.

        A model's cache must depend only on its own resolved spec, not on the
        full five-model bundle.  This is what lets an SVM-only change invalidate
        the SVM column while RFC/LRC/KNN/DST keep their caches.
        """
        if getattr(self, "_model_hash_cache", None) is None:
            from .cache import param_hash
            specs = effective_model_specs(self.cfg, self.task, self.ds_cfg)
            self._model_hash_cache = {
                name: param_hash({"task": self.task, "model": name,
                                  "spec": spec,
                                  "num_clusters": self.ds.num_clusters})
                for name, spec in specs.items()
            }
        if model_items is None:
            return dict(self._model_hash_cache)
        names = [name for name, _ in model_items]
        return {name: self._model_hash_cache[name] for name in names}

    def _missing_model_items(self, mid: str, ph: str, k: int, model_items):
        """Models lacking OA or raw-prediction cache for one method/k."""
        mhs = self._model_hashes(model_items)
        missing = []
        for name, model in model_items:
            acc_path = self.cache.fsacc_model_path(mid, ph, k, mhs[name], name)
            raw_path = self.cache.fsraw_model_path(mid, ph, k, mhs[name], name)
            raw_ok = (self.task != "classification" or self.cache.has(raw_path))
            if self.force or not self.cache.has(acc_path) or not raw_ok:
                missing.append((name, model))
        return missing

    def _load_baseline_matrix(self, k: int, q: int, seed: int, model_names):
        """Reassemble (q, n_models) random-baseline OA from per-model files."""
        mhs = self._model_hashes()
        cols = []
        for name in model_names:
            arr = self.cache.load_npy(
                self.cache.baseline_model_path(self.task, k, q, seed,
                                                mhs[name], name))
            if arr is None:
                return None
            cols.append(np.asarray(arr).reshape(-1))
        return np.column_stack(cols) if cols else None

    def _load_fsacc_row(self, mid: str, ph: str, k: int, model_names):
        """Reassemble one method's (n_models,) OA row from per-model files."""
        mhs = self._model_hashes()
        vals = []
        for name in model_names:
            arr = self.cache.load_npy(
                self.cache.fsacc_model_path(mid, ph, k, mhs[name], name))
            if arr is None:
                return None
            vals.append(float(np.asarray(arr).reshape(-1)[0]))
        return np.asarray(vals, dtype=float)

    def _draw_subsets(self, k: int, q_eff: int, p: int, seed: int) -> np.ndarray:

        """Fixed-seed deduplicated random feature subsets as sorted (q, k) indices."""
        rng = np.random.default_rng(seed + k)
        seen, out = set(), []
        while len(out) < q_eff:
            s = tuple(sorted(rng.choice(p, size=k, replace=False).tolist()))
            if s in seen:
                continue
            seen.add(s)
            out.append(s)
        return np.array(out, dtype=int)

    def _eval_subset(self, ds, selected, model_items, multi_lbl):
        """Train/evaluate all models on one subset.

        Returns (accs, preds, scores):
            accs   : list, one accuracy per model
            preds  : (n_models, n_test) predicted labels / values
            scores : (n_models, n_test) positive-class score, NaN if unavailable
        """
        accs, preds, scores = [], [], []
        for name, model in model_items:
            acc, pred, score = self._eval_one_detail(model, ds, selected, multi_lbl)
            accs.append(acc)
            preds.append(pred)
            scores.append(score)
        return accs, np.asarray(preds), np.asarray(scores)

    def _eval_one(self, model, ds, selected, multi_lbl):
        """Compatibility wrapper returning only the task accuracy."""
        return self._eval_one_detail(model, ds, selected, multi_lbl)[0]

    def _eval_one_detail(self, model, ds, selected, multi_lbl):
        """Fit a fresh clone on one subset and return (acc, prediction, score)."""
        if self.task == "clustering":
            X_select = getattr(ds, "X_scaled", ds.X)[:, selected]
            m = clone(model)
            labels = m.fit_predict(X_select)
            n = labels.shape[0]
            return (float(_cluster_labels_to_acc(labels, ds.y, multi_lbl, X_select)),
                    np.asarray(labels), np.full(n, np.nan, dtype=float))

        X_train = ds.X_train[:, selected]
        X_test = ds.X_test[:, selected]
        m = clone(model)
        m.fit(X_train, ds.y_train)
        y_pred = np.asarray(m.predict(X_test)).reshape(-1)
        if self.task == "classification":
            acc = float(accuracy_score(ds.y_test, y_pred))
            score = self._positive_score(m, X_test)
            if score is None:
                score = np.full(len(y_pred), np.nan, dtype=float)
            return acc, y_pred, score

        pred = y_pred.astype(float)
        acc = float(1 - np.linalg.norm(ds.y_test - pred) / (np.linalg.norm(ds.y_test) + 1e-10))
        return acc, pred, np.full(len(pred), np.nan, dtype=float)

    @staticmethod
    def _positive_score(model, X):
        """Scalar score oriented to the second class; None for multiclass scores.

        For binary classifiers the score is what future AUROC/ranking metrics need.
        Multiclass decision_function is deliberately not reduced to an arbitrary
        column; raw labels already support OA/bACC/F1/confusion matrix.
        """
        if hasattr(model, "predict_proba"):
            proba = np.asarray(model.predict_proba(X))
            if proba.ndim == 2 and proba.shape[1] == 2:
                classes = np.asarray(getattr(model, "classes_", []))
                if classes.size and len(classes) == 2:
                    col = int(np.where(classes == classes[-1])[0][0])
                else:
                    col = 1
                return proba[:, col].astype(float)
            return None
        if hasattr(model, "decision_function"):
            d = np.asarray(model.decision_function(X))
            if d.ndim == 1:
                return d.astype(float)
            if d.ndim == 2 and d.shape[1] == 2:
                return d[:, 1].astype(float)
        return None

    def _encode_labels(self, values, classes):
        """Encode labels to 0..n_classes-1 in the shared class order."""
        return np.searchsorted(classes, np.asarray(values)).astype(np.int16)

    def _save_baseline_outputs(self, k, q, seed, model_items, rows, multi_lbl):
        """Persist per-model raw predictions and confusion matrices for the baseline.

        The q x n_test prediction matrix is the source of truth; the OA array is
        only a derived cache.  Keeping per-model files makes an SVM-only rerun
        independent of the other four classifiers.
        """
        if self.task != "classification" or multi_lbl is not None:
            return
        classes = np.unique(np.concatenate([np.asarray(self.ds.y_train),
                                            np.asarray(self.ds.y_test)]))
        y_true = self._encode_labels(self.ds.y_test, classes)
        mhs = self._model_hashes(model_items)
        for c, (name, _) in enumerate(model_items):
            pred = np.stack([r[1][c] for r in rows]).astype(np.int16)
            pred = self._encode_labels(pred, classes)
            score = np.stack([r[2][c] for r in rows]).astype(np.float32)
            flat_true = np.tile(y_true, q)
            confusion = confusion_matrix(flat_true, pred.reshape(-1),
                                         labels=np.arange(len(classes))).astype(np.int32)
            path = self.cache.rawpred_path(self.task, k, q, seed,
                                           mhs[name], name)
            np.savez_compressed(path, y_true=y_true, pred=pred, score=score,
                                classes=np.asarray(classes),
                                confusion=confusion,
                                model=np.asarray(name),
                                model_hash=np.asarray(mhs[name]))
            log.info("cache save: %s", os.path.relpath(path, self.cache.root))

            cm_rows = []
            for ti in range(len(classes)):
                for pi in range(len(classes)):
                    cm_rows.append({"k": k, "model": name,
                                    "true_class": classes[ti], "pred_class": classes[pi],
                                    "count": int(confusion[ti, pi])})
            path = os.path.join(
                self.result_dir,
                f"confusion_baseline_{self.ds_name}_{self.task}_k{k}_{name}.csv")
            ev.write_csv_full(path, pd.DataFrame(cm_rows))

    def _save_method_outputs(self, method, k, ph, model_items, preds, scores):
        """Persist per-model raw predictions and confusion for one method/k.

        One npz per classifier, not a five-model bundle: an SVM-only rerun
        rewrites only the SVM raw file; the other four stay byte-identical.
        """
        if self.task != "classification":
            return
        classes = np.unique(np.concatenate([np.asarray(self.ds.y_train),
                                            np.asarray(self.ds.y_test)]))
        y_true = self._encode_labels(self.ds.y_test, classes)
        mhs = self._model_hashes(model_items)
        for c, (name, _) in enumerate(model_items):
            pred = self._encode_labels(preds[c], classes)
            score = np.asarray(scores[c], dtype=np.float32).reshape(-1)
            confusion = confusion_matrix(y_true, pred,
                                         labels=np.arange(len(classes))).astype(np.int32)
            path = self.cache.fsraw_model_path(method, ph, k,
                                                mhs[name], name)
            np.savez_compressed(path, y_true=y_true, pred=pred, score=score,
                                classes=np.asarray(classes),
                                confusion=confusion,
                                model=np.asarray(name),
                                model_hash=np.asarray(mhs[name]))
            log.info("cache save: %s", os.path.relpath(path, self.cache.root))

    # ------------------------------------------------------------------
    # Stage 2: criterion values (shared stats + subset criteria)
    # ------------------------------------------------------------------
    def _load_or_build_stats(self):
        """Load shared stats per component, computing only missing ones and reusing the rest."""
        from .statkeys import task_components
        from .stats import SharedStats, component_hashes

        ns = f"{self.task}_{self.side}"
        hashes = component_hashes(self._hd())
        needed = task_components(self.cfg, self.task, self.fsf_order)
        paths = {c: self.cache.shared_comp_path(ns, c, hashes[c]) for c in needed}
        if self.force:
            for p in paths.values():
                if os.path.exists(p):
                    os.remove(p)
        missing = [c for c, p in paths.items() if not os.path.exists(p)]
        if missing:
            log.info("[%s][metrics] shared stats: computing %s (%d components cached)",
                     self.ds_name, ",".join(missing), len(needed) - len(missing))
        else:
            log.info("[%s][metrics] shared stats: all %d components cached", self.ds_name, len(needed))
        return SharedStats(
            getattr(self.ds, "X_scaled", self.ds.X) if self.task == "clustering" else self.ds.X_test,
            self.ds.y if self.task == "clustering" else self.ds.y_test,
            self._org_for_side("test"), self.task, self.ds.num_clusters,
            self._hd(),
            n_jobs=int(self.cfg.experiment["parallel"]["jobs"]),
            cache=self.cache, namespace=ns, needed=needed)

    def _append_timing(self, filename: str, header, row):
        """Upsert one timing row under results/<dataset>.

        Keyed by every identity column (``dataset``, ``k``, ``method``); a rerun
        of the same column replaces its previous row instead of appending a
        duplicate.  Parent process writes these sequentially, so no concurrent
        writers are involved.
        """
        path = os.path.join(self.result_dir, filename)
        new = pd.DataFrame([row], columns=header)
        if os.path.exists(path):
            old = pd.read_csv(path)
            keys = [c for c in header if c not in ("seconds", "q", "jobs")]
            keep = pd.Series(True, index=old.index)
            for name in keys:
                keep &= old[name].astype(str) == str(row[header.index(name)])
            out = pd.concat([old.loc[~keep], new], ignore_index=True)
        else:
            out = new
        out.to_csv(path, index=False, encoding="utf-8")

    _RNG_SHARED_METHODS = frozenset({"concrete_ae", "hsiclasso", "relieff", "rrelieff"})

    def _load_cell_budget(self) -> dict:
        """(k, method) -> (first_cell_seconds, steady_cell_seconds) from the cost probe.

        Written by ``tools/probe_cell_budget.py``.  Only used as a scheduling
        weight: a wrong weight costs makespan, never correctness.
        """
        path = os.path.join(self.result_dir, "budget_probe_serial.csv")
        if not os.path.exists(path):
            path = os.path.join(self.result_dir, "budget_probe.csv")
        if not os.path.exists(path):
            return {}
        try:
            df = pd.read_csv(path)
        except Exception:
            return {}
        out = {}
        for (k, mid), grp in df.groupby(["k", "method"], sort=False):
            by_sub = dict(zip(grp["subset"].astype(int),
                              grp["seconds_cell"].astype(float)))
            first = float(by_sub.get(0, 0.0))
            steady = [by_sub[i] for i in (1, 2) if i in by_sub]
            out[(int(k), str(mid))] = (first, float(min(steady)) if steady else first)
        return out

    def run_metrics(self, jobs: int = 1):
        """Criterion values with per-method caching; compute only missing FSF columns.

        Columns are collected across ALL k tiers first and then dispatched from a
        single longest-first queue, instead of running k by k and waiting for the
        slowest method of each tier.  Each column is computed by exactly one
        thread on a private selector copy, so one column's cells are still
        evaluated strictly in subset order by that thread: the values equal the
        serial per-column path.
        """
        self.prepare()
        stats = self._load_or_build_stats()
        hd = self._hd()
        selectors = {s.name: s.with_highdim(hd, self.task, self.ds.num_clusters)
                     for s in build_selectors(self.cfg, self.task,
                                              params_override=self.params_override)}
        # Dataset-level criterion policy: methods that offer an approximate
        # criterion (currently only Rep-Entropy / Renyi-2 moments) switch to it
        # only when the largest subset is large enough to make the exact path
        # infeasible.  Small datasets keep the exact implementation.
        max_k_gate = int(np.max(self._num_sets()))
        for _s in selectors.values():
            _gate = getattr(_s, "set_criterion_gate", None)
            if callable(_gate):
                _gate(max_k_gate)
        seed = int(self.cfg.experiment["random"]["seed"])
        p = self.ds.n_features
        X_metric = (getattr(self.ds, "X_scaled", self.ds.X)
                    if self.task == "clustering" else self.ds.X_test)
        y_metric = self.ds.y_test if self.task != "clustering" else self.ds.y
        X_org = self._org_for_side("test")
        budget = self._load_cell_budget()

        pending = []
        for k in self._num_sets():
            if k == p:
                continue
            q_eff = self._q_eff(k)
            subsets_path = self.cache.subsets_path(self.task, k, q_eff, seed)
            subsets = self.cache.load_npy(subsets_path)
            if subsets is None:
                subsets = self._draw_subsets(k, q_eff, p, seed)
                self.cache.save_npy(subsets_path, subsets)
            n_q = int(subsets.shape[0])

            missing = []
            for mid in self.fsf_order:
                ph = self._param_hash_for(mid, "crit")
                mp = self.cache.metric_path(mid, ph, self.task, k, q_eff, seed)
                if not self.cache.has(mp):
                    missing.append((mid, mp))
            if not missing:
                log.info("[%s][metrics] k=%d: all %d FSFs cached",
                         self.ds_name, k, len(self.fsf_order))
                continue

            log.info("[%s][metrics] k=%d: %d/%d FSFs to compute (uncached: %s)",
                     self.ds_name, k, len(missing), len(self.fsf_order),
                     ",".join(mid for mid, _ in missing))

            # Legacy ng20 alias: three slow methods keep their dedicated
            # per-cell checkpoint branch and are drained before the queue.
            if self.ds_name == "newsgroups20":
                from . import metrics_ng20 as _ng
                fast_ids = [mid for mid, _ in missing if mid in _ng.FAST_METHODS]
                if fast_ids:
                    self._run_ng20_cells(fast_ids, X_metric, subsets, k,
                                         q_eff, seed, jobs)
                    missing = [(mid, mp) for mid, mp in missing
                               if mid not in _ng.FAST_METHODS]
                    if not missing:
                        continue

            for mid, mp in missing:
                first, steady = budget.get((k, mid), (1.0, 1.0))
                pending.append({"k": k, "mid": mid, "mp": mp, "q_eff": q_eff,
                                "subsets": subsets,
                                "weight": first + max(0, n_q - 1) * steady})

        if not pending:
            return self

        workers = max(1, int(jobs or 1))
        log.info("[%s][metrics] queue: %d columns / %d cells, predicted %.0f s, workers=%d",
                 self.ds_name, len(pending),
                 sum(int(t["subsets"].shape[0]) for t in pending),
                 sum(t["weight"] for t in pending), workers)
        if workers == 1:
            for task in pending:                       # same order as the serial loop
                self._run_one_column(task, selectors[task["mid"]],
                                     stats, X_metric, y_metric, X_org)
        else:
            self._run_metric_queue(pending, selectors, stats, X_metric, y_metric,
                                   X_org, workers)
        return self

    def _compute_column(self, task, sel, stats, X_metric, y_metric, X_org):
        """Criterion values of one (method, k) column; no cache or log writes."""
        mid, subsets = task["mid"], task["subsets"]
        n_q = int(subsets.shape[0])
        # Raw-input selectors (Variance, MDCM) must see the raw test matrix;
        # all others keep the train-fitted standardized view.
        Xm = X_org if getattr(sel, "input", "standardized") == "raw" else X_metric
        t0 = time.time()
        if mid == "rep_entropy" and n_q > 1:
            # Very long exact column: keep per-cell checkpoints so a killed run
            # resumes instead of losing the whole column.
            col = self._heavy_cells_checkpointed(
                sel, stats, Xm, y_metric, X_org, subsets, task["mp"], 1)
        else:
            # Optional whole-column interface: batch all q subsets at once.
            fn = getattr(sel, "criterion_column", None)
            if callable(fn):
                col = np.asarray(fn(stats, Xm, y_metric, X_org, subsets),
                                 dtype=float).reshape(-1)
            else:
                col = np.asarray([sel.criterion(stats, Xm, y_metric, X_org, subsets[i])
                                  for i in range(n_q)], dtype=float)
        return col, time.time() - t0, n_q

    def _run_one_column(self, task, sel, stats, X_metric, y_metric, X_org):
        col, elapsed, n_q = self._compute_column(task, sel, stats, X_metric,
                                                 y_metric, X_org)
        self._save_column(task, col, elapsed, n_q, 1)

    def _save_column(self, task, col, elapsed, n_q, workers):
        """Persist one column, then act as a heartbeat in the log and timing CSV."""
        mid, k, mp = task["mid"], task["k"], task["mp"]
        self.cache.save_npy(mp, col)
        if mid == "rep_entropy":
            for sfx in (".partial.npy", ".done.npy"):
                tmp = mp[:-4] + sfx
                if os.path.exists(tmp):
                    os.remove(tmp)
        self._append_timing("timing_metrics.csv",
                            ["dataset", "k", "method", "seconds", "q", "jobs"],
                            [self.ds_name, k, mid, f"{elapsed:.3f}", n_q, workers])

    def _run_metric_queue(self, pending, selectors, stats, X_metric, y_metric,
                          X_org, workers):
        """Longest-first queue over (method, k) columns, drained by a thread pool.

        A column is never split across threads, and each task works on a deep
        copy of its selector, so no two threads share mutable method state.  The
        pool is primed with ``2*workers`` tasks: with the queue sorted by
        predicted cost the first batch is the heavy tail, which is exactly what
        keeps the last workers busy until the end.
        """
        from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED

        rng_lock = threading.Lock()       # methods that touch process-global RNG
        queue = sorted(pending, key=lambda t: -t["weight"])
        window = workers * 2
        t0 = time.time()
        n_done = 0

        def _one(task):
            sel = selectors[task["mid"]]
            try:
                sel = copy.deepcopy(sel)
            except Exception:                 # not copyable: fall back to sharing
                pass
            locked = task["mid"] in self._RNG_SHARED_METHODS
            if locked:
                rng_lock.acquire()
            try:
                return self._compute_column(task, sel, stats, X_metric, y_metric, X_org)
            finally:
                if locked:
                    rng_lock.release()

        with ThreadPoolExecutor(max_workers=workers) as ex:
            inflight = {}
            idx = 0
            while idx < len(queue) or inflight:
                while idx < len(queue) and len(inflight) < window:
                    f = ex.submit(_one, queue[idx])
                    inflight[f] = queue[idx]
                    idx += 1
                done, _ = wait(list(inflight), return_when=FIRST_COMPLETED)
                for f in done:
                    task = inflight.pop(f)
                    col, elapsed, n_q = f.result()
                    self._save_column(task, col, elapsed, n_q, workers)
                    n_done += 1
                    if n_done % 10 == 0 or n_done == len(queue):
                        log.info("[%s][metrics] %d/%d columns done, %.1f s elapsed, %.0f s left (est)",
                                 self.ds_name, n_done, len(queue),
                                 time.time() - t0,
                                 sum(t["weight"] for t in queue[idx:])
                                 / max(1, workers))

    def _run_heavy_cells(self, items, selectors, stats, X_metric, y_metric,
                         X_org, subsets, k, q_eff, seed, jobs):
        """Compute heavy criterion columns by subset-level thread parallelism.

        The per-subset call still uses the legacy ``criterion`` implementation,
        so values are bit-identical to the serial path.  Threads are used only
        for these two methods and run in the parent before the method-level
        joblib pool starts, avoiding nested pools and keeping at most four
        workers.  Each column is saved immediately as a heartbeat.
        """
        n_q = int(subsets.shape[0])
        for mid, _mp in items:
            sel = selectors[mid]
            Xm = (X_org if getattr(sel, "input", "standardized") == "raw"
                  else X_metric)
            # Concrete AE calls torch.manual_seed inside every training; threads
            # share that global RNG and would not reproduce the serial values.
            # Use processes for it, threads for Spectrum (no global RNG).
            prefer = "processes" if mid == "concrete_ae" else "threads"
            if mid == "spectrum":
                # Closed-form SPEC has no eigensolve, so subset-level threads
                # can use the full job pool.  Still guard peak memory on very
                # large row counts (each worker holds an n x n graph).
                n_jobs = max(1, min(int(jobs or 1), 16))
                if Xm.shape[0] > 4000:
                    n_jobs = min(n_jobs, 4)
            elif mid == "rep_entropy":
                # One cell is k eigensolves of (k-1)x(k-1); each thread holds
                # only a few k x k copies, so the full pool is safe here.
                n_jobs = max(1, min(int(jobs or 1), 16))
            else:
                n_jobs = max(1, min(4, int(jobs or 1)))
            ph = self._param_hash_for(mid, "crit")
            mp = self.cache.metric_path(mid, ph, self.task, k, q_eff, seed)
            t0 = time.time()
            if mid == "rep_entropy":
                # Very long column (hours at large k): keep per-cell
                # checkpoints so a killed run resumes instead of losing it.
                col = self._heavy_cells_checkpointed(
                    sel, stats, Xm, y_metric, X_org, subsets, mp, n_jobs)
            else:
                vals = joblib.Parallel(n_jobs=n_jobs, prefer=prefer)(
                    joblib.delayed(_criterion_subset_job)(
                        sel, stats, Xm, y_metric, X_org, subsets[i])
                    for i in range(n_q))
                col = np.asarray(vals, dtype=float).reshape(-1)
            self.cache.save_npy(mp, col)
            if mid == "rep_entropy":
                for sfx in (".partial.npy", ".done.npy"):
                    tmp = mp[:-4] + sfx
                    if os.path.exists(tmp):
                        os.remove(tmp)
            elapsed = time.time() - t0
            self._append_timing(
                "timing_metrics.csv",
                ["dataset", "k", "method", "seconds", "q", "jobs"],
                [self.ds_name, k, mid, f"{elapsed:.3f}", n_q, n_jobs])
            log.info("[%s][metrics] k=%d %s done %.1fs (heavy subset=%s, workers=%d)",
                     self.ds_name, k, mid, elapsed, prefer, n_jobs)

    def _heavy_cells_checkpointed(self, sel, stats, Xm, y_metric, X_org,
                                  subsets, mp, n_jobs):
        """Resumable subset-level computation of one slow criterion column.

        Every cell goes through the unchanged ``criterion`` call, so the values
        equal the serial path; only the execution order changes.  Finished cells
        are flushed to ``*.partial.npy`` with a ``*.done.npy`` flag, so an
        interrupted run resumes instead of recomputing the whole column.
        """
        n_q = int(subsets.shape[0])
        stem = mp[:-4]
        pp, dp = stem + ".partial.npy", stem + ".done.npy"
        vals = done = None
        if os.path.exists(pp) and os.path.exists(dp):
            try:
                v_check = np.load(pp, mmap_mode="r")
                d_check = np.load(dp, mmap_mode="r")
                if v_check.shape == (n_q,) and d_check.shape == (n_q,):
                    vals = np.lib.format.open_memmap(
                        pp, mode="r+", dtype=np.float64, shape=(n_q,))
                    done = np.lib.format.open_memmap(
                        dp, mode="r+", dtype=bool, shape=(n_q,))
            except Exception:
                vals = done = None
        if vals is None:
            vals = np.lib.format.open_memmap(
                pp, mode="w+", dtype=np.float64, shape=(n_q,))
            vals[:] = np.nan
            done = np.lib.format.open_memmap(
                dp, mode="w+", dtype=bool, shape=(n_q,))
            done[:] = False

        todo = np.flatnonzero(~np.asarray(done))
        if todo.size < n_q:
            log.info("[%s][metrics] rep_entropy resume: %d/%d cells pending",
                     self.ds_name, int(todo.size), n_q)
        if todo.size:
            items = joblib.Parallel(
                n_jobs=n_jobs, prefer="threads", return_as="generator_unordered")(
                joblib.delayed(_subset_index_job)(
                    sel, stats, Xm, y_metric, X_org, subsets[int(i)], int(i))
                for i in todo)
            n_done = 0
            for i, v in items:
                vals[int(i)] = v
                done[int(i)] = True
                n_done += 1
                # Memmap flush is an OS-level sync; do it every ten cells so the
                # resume granularity stays fine without paying a sync per cell.
                if n_done % 10 == 0 or n_done == todo.size:
                    vals.flush()
                    done.flush()
                    log.info("[%s][metrics] rep_entropy cells %d/%d",
                             self.ds_name, n_done, int(todo.size))
        col = np.array(vals, dtype=float).reshape(-1)   # copy: detach from the mmap
        del vals, done
        return col

    def _run_ng20_cells(self, mids, X_metric, subsets, k, q_eff, seed, jobs):
        """Compute ng20 slow-method columns cell by cell with checkpoint/resume support."""
        import joblib
        from . import metrics_ng20 as ng

        n_q = int(subsets.shape[0])
        path, shape = ng.prepare_X(X_metric, self.cache.root)
        n_jobs = max(1, min(4, int(jobs or 1)))

        cols = {}
        for mid in mids:
            ph = self._param_hash_for(mid, "crit")
            mp = self.cache.metric_path(mid, ph, self.task, k, q_eff, seed)
            if self.cache.has(mp):
                continue
            stem = mp[:-4]
            pp, dp = stem + ".partial.npy", stem + ".done.npy"
            if not (os.path.exists(pp) and os.path.exists(dp)):
                a = np.lib.format.open_memmap(pp, mode="w+", dtype=np.float64,
                                              shape=(n_q,))
                a[:] = np.nan
                a.flush()
                del a
                d = np.lib.format.open_memmap(dp, mode="w+", dtype=bool,
                                              shape=(n_q,))
                d[:] = False
                d.flush()
                del d
            cols[mid] = (mp, pp, dp)
        if not cols:
            return

        vmap = {mid: np.lib.format.open_memmap(pp, mode="r+", dtype=np.float64,
                                               shape=(n_q,))
                for mid, (_m, pp, _d) in cols.items()}
        dmap = {mid: np.lib.format.open_memmap(dp, mode="r+", dtype=bool,
                                               shape=(n_q,))
                for mid, (_m, _p, dp) in cols.items()}
        todo = [(mid, i) for mid in cols for i in range(n_q) if not dmap[mid][i]]
        log.info("[%s][ng20] k=%d cells: %d cols / %d todo (%d done), %d procs",
                 self.ds_name, k, len(cols), len(todo),
                 len(cols) * n_q - len(todo), n_jobs)

        def _cell(mid, i, cols):
            # Pass cols explicitly so the (q, k) subset table is not serialized to every worker.
            try:
                val = float(ng.compute_cell(mid, path, shape, cols))
                err = None if np.isfinite(val) else "nonfinite criterion value"
                return mid, i, val, err
            except Exception as exc:  # noqa: BLE001
                return mid, i, float("nan"), "%s: %s" % (type(exc).__name__, exc)

        t0, n_done = time.time(), 0
        if todo:
            items = joblib.Parallel(
                n_jobs=n_jobs,
                backend=self.cfg.experiment["parallel"]["backend"],
                return_as="generator_unordered")(
                    joblib.delayed(_cell)(mid, i, subsets[i]) for mid, i in todo)
            for mid, i, val, err in items:
                vmap[mid][i] = val
                # Non-finite values stay unfinished so NaN is never cached as done.
                dmap[mid][i] = (err is None)
                vmap[mid].flush()
                dmap[mid].flush()
                n_done += 1
                if err:
                    log.warning("[%s][ng20] k=%d %s i=%d failed: %s (record NaN)",
                                self.ds_name, k, mid, i, err)
                if n_done % 50 == 0 or n_done == len(todo):
                    log.info("[%s][ng20] k=%d cells %d/%d, elapsed %.0fs",
                             self.ds_name, k, n_done, len(todo), time.time() - t0)

        for mid in list(cols):
            mp, pp, dp = cols[mid]
            if not bool(np.all(dmap[mid])):
                log.warning("[%s][ng20] k=%d %s incomplete (%d cells), checkpoint kept",
                            self.ds_name, k, mid, int((~dmap[mid]).sum()))
                continue
            v, d = vmap.pop(mid), dmap.pop(mid)
            vals = np.array(v, dtype=float, copy=True)
            v.flush()
            d.flush()
            del v, d
            self.cache.save_npy(mp, vals)
            # Archive checkpoint files by moving (not deleting) them out of metrics/.
            done_dir = os.path.join(self.cache.root, "_ng20_done")
            try:
                os.makedirs(done_dir, exist_ok=True)
                for f in (pp, dp):
                    if os.path.exists(f):
                        os.replace(f, os.path.join(done_dir, os.path.basename(f)))
            except OSError as exc:
                log.warning("[%s][ng20] checkpoint archive failed (result unaffected): %s", self.ds_name, exc)
            log.info("[%s][ng20] k=%d %s column saved (%d values, elapsed %.0fs)",
                     self.ds_name, k, mid, n_q, time.time() - t0)
        vmap.clear()
        dmap.clear()

    # ------------------------------------------------------------------
    # Stage 3: method selection + model evaluation (method-level parallelism)
    # ------------------------------------------------------------------
    def run_methods(self, method_ids=None, jobs: int = 1, force: bool = False):
        self.prepare()
        ids = method_ids or registry_ids(self.cfg, self.task)
        ids = [m for m in ids if m in self.cfg.method_registry(self.task)
               and m not in getattr(self, "excluded", ())]
        if not ids:
            log.warning("[%s] no methods selected for task=%s", self.ds_name, self.task)
            return self
        seed = int(self.cfg.experiment["random"]["seed"])
        p = self.ds.n_features

        selectors = build_selectors(self.cfg, self.task, ids, self.params_override)
        # Skip a method entirely when all its selection/ranking and fsacc caches are present.
        todo, n_skip = [], 0
        for sel in selectors:
            if not force and self._method_fully_cached(sel, p):
                n_skip += 1
                log.info("[%s][methods] %s fully cached, skip fit",
                         self.ds_name, sel.display_name)
            else:
                todo.append(sel)
        if n_skip:
            log.info("[%s][methods] %d/%d methods fully cached, skipped",
                     self.ds_name, n_skip, len(selectors))
        if not todo:
            return self

        # Selection side must reach the largest k (no -1); the grid already excludes k=p.
        max_k = int(np.max(self._num_sets()))
        # Stream per-method results and log each immediately to avoid watchdog false positives.
        if jobs > 1 and len(todo) > 1:
            results = joblib.Parallel(
                n_jobs=jobs, backend=self.cfg.experiment["parallel"]["backend"],
                return_as="generator_unordered")(
                joblib.delayed(self._run_one_method)(sel, max_k, p, seed, force)
                for sel in todo)
        else:
            results = (self._run_one_method(sel, max_k, p, seed, force) for sel in todo)

        # Parent-process heartbeat: log unconditionally every 10 min so slow fits are not killed.
        import threading
        stop_hb = threading.Event()
        state = {"done": 0}

        def _heartbeat():
            t0 = time.time()
            while not stop_hb.wait(600):
                log.info("[%s][methods] heartbeat: %.0f min elapsed, %d/%d methods done",
                         self.ds_name, (time.time() - t0) / 60,
                         state["done"], len(todo))

        hb = threading.Thread(target=_heartbeat, daemon=True)
        hb.start()
        try:
            for sel, n_cached, n_new, timing in results:
                state["done"] += 1
                self._append_timing("timing_methods.csv",
                                    ["dataset", "method", "fit_s", "selection_s",
                                     "fsacc_s", "total_s", "cache_hit", "computed"],
                                    [self.ds_name, sel.name, timing["fit_s"],
                                     timing["selection_s"], timing["fsacc_s"],
                                     timing["total_s"], n_cached, n_new])
                log.info("[%s][methods] %s done (cache-hit=%d, computed=%d, fit=%.1fs, select=%.1fs, fsacc=%.1fs, total=%.1fs) [%d/%d]",
                         self.ds_name, sel.display_name, n_cached, n_new,
                         timing["fit_s"], timing["selection_s"], timing["fsacc_s"],
                         timing["total_s"], state["done"], len(todo))
        finally:
            stop_hb.set()
        return self

    def _approx_plan(self, name: str, p: int):
        """Thresholded selection-side screening plan.

        The global ``experiment.selection_approx`` block supplies defaults; a
        dataset may override the method list / target size.  Screening is never
        applied below ``min_features``, so low-dimensional datasets keep the
        exact method path.
        """
        cfg = dict(self.cfg.experiment.get("selection_approx") or {})
        cfg.update(self.ds_cfg.get("selection_approx") or {})
        if not cfg.get("enabled"):
            return None
        if int(p) < int(cfg.get("min_features", 4000)):
            return None
        # "all" screens every method with one shared pool; a list limits it to those methods.
        raw = cfg.get("methods")
        methods = [str(raw)] if isinstance(raw, str) else [str(m) for m in (raw or [])]
        if methods and "all" not in methods and name not in methods:
            return None
        # Override candidate-pool size per method; others use target_features.
        per = (cfg.get("target_features_by_method") or {}).get(name)
        if per is not None:
            cfg = dict(cfg)
            cfg["target_features"] = int(per)
        return cfg

    @staticmethod
    def _expand_ranking(screen, order, p: int):
        """Expand a screened ranking back to all p features; append unscreened by original index."""
        a = np.asarray(order, dtype=int)
        if screen is None:
            return a
        mapped = np.asarray(screen, dtype=int)[a]
        rest = np.setdiff1d(np.arange(p), mapped, assume_unique=False)
        return np.concatenate([mapped, rest])

    @staticmethod
    def _map_selection(screen, idx):
        a = np.asarray(idx, dtype=int)
        if screen is None:
            return a
        return np.asarray(screen, dtype=int)[a]

    def _method_fully_cached(self, sel, p: int) -> bool:
        """Whether all k-level caches (ranking/selection + per-model fsacc/raw) exist."""
        ph = self._param_hash_for(sel.name, "select")     # ranking / selection key
        phf = self._param_hash_for(sel.name, "fsacc")     # selection-side key, no model bundle
        ks = [int(k) for k in self._num_sets() if int(k) != p]
        model_items = self._model_items()
        mhs = self._model_hashes(model_items)
        if not ks:
            return False
        if sel.mode == "ranking":
            if not self.cache.has(self.cache.ranking_path(sel.name, ph)):
                return False
        else:
            if not all(self.cache.has(self.cache.selection_path(sel.name, ph, k))
                       for k in ks):
                return False
        for k in ks:
            for name, _ in model_items:
                acc = self.cache.fsacc_model_path(sel.name, phf, k, mhs[name], name)
                raw = self.cache.fsraw_model_path(sel.name, phf, k, mhs[name], name)
                if not self.cache.has(acc):
                    return False
                if self.task == "classification" and not self.cache.has(raw):
                    return False
        return True

    @staticmethod
    def _as_ranking(a, p: int, name: str) -> np.ndarray:
        """Validate full ranking: integer permutation of 0..p-1 of length p; repair and warn if invalid."""
        a = np.asarray(a)
        if np.issubdtype(a.dtype, np.floating) and np.all(np.isfinite(a)) \
                and np.all(a == np.round(a)):
            a = a.astype(int)
        if not np.issubdtype(a.dtype, np.integer):
            raise TypeError("[%s] ranking dtype=%s (expected integer indices)" % (name, a.dtype))
        a = a.ravel()
        if a.size != p:
            raise ValueError("[%s] ranking length %d != p=%d" % (name, a.size, p))
        if a.min() < 0 or a.max() >= p:
            raise ValueError("[%s] ranking out of range [%d,%d] (p=%d)"
                             % (name, a.min(), a.max(), p))
        if np.unique(a).size != p:
            _, first = np.unique(a, return_index=True)
            keep = a[np.sort(first)]
            seen = np.zeros(p, dtype=bool)
            seen[keep] = True
            miss = np.flatnonzero(~seen)
            log.warning("[%s] ranking not a permutation (unique %d/%d), %d missing appended",
                        name, keep.size, p, miss.size)
            a = np.concatenate([keep, miss])
        return a

    @staticmethod
    def _as_index(a, k: int, p: int, name: str) -> np.ndarray:
        """Validate subset indices: distinct integers of length k in [0,p)."""
        a = np.asarray(a)
        if np.issubdtype(a.dtype, np.floating) and np.all(np.isfinite(a)) \
                and np.all(a == np.round(a)):
            a = a.astype(int)
        if not np.issubdtype(a.dtype, np.integer):
            raise TypeError("[%s] selected dtype=%s (expected integer indices)" % (name, a.dtype))
        a = a.ravel()
        if a.size < k:
            raise ValueError("[%s] selected only %d < k=%d" % (name, a.size, k))
        a = a[:k]
        if a.min() < 0 or a.max() >= p:
            raise ValueError("[%s] selected out of range [%d,%d] (p=%d)"
                             % (name, a.min(), a.max(), p))
        if np.unique(a).size != k:
            raise ValueError("[%s] selected has duplicate indices (unique %d/%d)"
                             % (name, np.unique(a).size, k))
        return a

    def _dense_for_fit(self, X):
        """Convert sparse training matrix to dense when size allows; keep sparse and warn if too large."""
        import scipy.sparse as sp
        if not sp.issparse(X):
            return X
        n, p = X.shape
        mb = n * p * 8 / 1e6
        if mb > 1600:
            log.warning("[%s] sparse training matrix too large (%.0f MB), keeping sparse", self.ds_name, mb)
            return X
        log.info("[%s] sparse training matrix -> dense (%dx%d, %.0f MB)",
                 self.ds_name, n, p, mb)
        return np.asarray(X.toarray(), dtype=float)

    def _selection_cached_for_all_k(self, sel, p: int) -> bool:
        """True when every k-level selection (or a full ranking) is already cached.

        Used to skip selector fitting when only raw predictions/fsacc are missing,
        e.g. after a model-configuration change.  This avoids rerunning expensive
        search methods just to recompute classifier outputs.
        """
        ks = [int(k) for k in self._num_sets() if int(k) != p]
        if not ks:
            return False
        ph = self._param_hash_for(sel.name, "select")
        if sel.mode == "ranking":
            if not getattr(sel, "reuse_ranking_across_k", False):
                # A ranking expanded to p may only be valid up to the max_k it
                # was built for; without per-k selection caches we cannot skip.
                return False
            rp = self.cache.ranking_path(sel.name, ph)
            if not self.cache.has(rp):
                return False
            try:
                return len(np.asarray(self.cache.load_npy(rp)).ravel()) == p
            except Exception:
                return False
        return all(self.cache.has(self.cache.selection_path(sel.name, ph, k)) for k in ks)

    def _run_one_method(self, sel, max_k, p, seed, force):
        # Re-apply logging setup in the worker process so method logs reach the log file.
        from .logging_utils import setup_logging
        setup_logging()
        multi_lbl = self.ds.multi_lbl_true if self.task == "clustering" else None
        ph = self._param_hash_for(sel.name, "select")
        phf = self._param_hash_for(sel.name, "fsacc")
        n_cached = n_new = 0
        t_method = time.time()
        t_fit = t_sel = t_acc = 0.0

        # Cross-k reuse for k-independent ranking methods: the full-p ranking is
        # independent of k. If it is already cached, skip fit/scoring entirely and
        # only fill missing fsacc levels (the usual k=200 -> k=400 incremental case).
        # Only methods that explicitly opt in are affected; CMIM etc. build their
        # ranking greedily up to max_k and must keep the old path.
        if (sel.mode == "ranking" and not force
                and getattr(sel, "reuse_ranking_across_k", False)):
            rank_path = self.cache.ranking_path(sel.name, ph)
            if self.cache.has(rank_path):
                try:
                    ranking = self._as_ranking(
                        self.cache.load_npy(rank_path), p, sel.name)
                except Exception:
                    log.warning("[%s] ranking cache invalid, falling back to fit",
                                sel.name)
                else:
                    multi_lbl = (self.ds.multi_lbl_true
                                 if self.task == "clustering" else None)
                    model_items = self._model_items()
                    for k in self._num_sets():
                        if k == p:
                            continue
                        selected = ranking[:int(k)]
                        n_cached += 1
                        missing = self._missing_model_items(
                            sel.name, phf, k, model_items)
                        if not missing:
                            log.info("[%s][methods] %s k=%d: all %d model caches present",
                                     self.ds_name, sel.name, k, len(model_items))
                            continue
                        t_acc0 = time.time()
                        accs, preds, scores = self._eval_subset(
                            self.ds, selected, missing, multi_lbl)
                        t_acc += time.time() - t_acc0
                        mhs = self._model_hashes(missing)
                        for c, (name, _) in enumerate(missing):
                            self.cache.save_npy(
                                self.cache.fsacc_model_path(
                                    sel.name, phf, k, mhs[name], name),
                                np.asarray([accs[c]], dtype=float))
                        self._save_method_outputs(sel.name, k, phf, missing,
                                                  preds, scores)
                    timing = {"fit_s": 0.0, "selection_s": round(t_sel, 3),
                              "fsacc_s": round(t_acc, 3),
                              "total_s": round(time.time() - t_method, 3)}
                    log.info("[%s][methods] %s reused cached ranking, skipped fit",
                             self.ds_name, sel.name)
                    return sel, n_cached, n_new, timing

        if self.task == "clustering":
            X_std = getattr(self.ds, "X_scaled", self.ds.X)
            X_raw = self.ds.X_org if self.ds.X_org is not None else self.ds.X
            y_sel = self.ds.y
        else:
            X_std, X_raw = self.ds.X_train, self.ds.X_org_train
            y_sel = self.ds.y_train
        X_sel = X_raw if getattr(sel, "input", "standardized") == "raw" else X_std
        if not getattr(sel, "accepts_sparse", False):
            X_sel = self._dense_for_fit(X_sel)
        # Densify X_org only for selectors that read the original matrix. dCor
        # does not use X_org and can keep the sparse training matrix.
        if getattr(sel, "uses_org", True):
            X_org_fit = self._dense_for_fit(X_raw)
        else:
            X_org_fit = X_raw
        # Selection-side approximation (dataset-level only); it changes only how features are picked.
        plan = self._approx_plan(sel.name, self.ds.n_features)
        screen = None
        if plan is not None:
            from .approx import screen_features, record
            statistic = str(plan.get("statistic", "chi2"))
            target = int(plan.get("target_features", 3000))
            # One pool per dataset, identical for every method.  The statistic is computed
            # on the raw training matrix: standardized training columns all have variance 1.
            screen = screen_features(X_raw, y_sel, self.task, target, seed,
                                     statistic=statistic)
            X_sel = np.ascontiguousarray(X_sel[:, screen])
            if X_org_fit.shape[1] == p:
                X_org_fit = np.ascontiguousarray(X_org_fit[:, screen])
            log.info("[%s][approx] %s selection-side screening %d -> %d (%s, raw training matrix, this dataset only)",
                     self.ds_name, sel.name, p, screen.size, statistic)
            record(self.ds_name, self.cache.root,
                   {sel.name: {"p": int(p), "kept": int(screen.size), "seed": int(seed),
                               "target": target, "statistic": statistic}})
        # CMIM criterion is estimated on X_test; reuse its row count so that
        # selection and criterion share exactly one adaptive bin count.
        if sel.name == "cmim":
            Xm = (getattr(self.ds, "X_scaled", self.ds.X)
                  if self.task == "clustering" else self.ds.X_test)
            sel._metric_rows = int(Xm.shape[0])
        reuse_sel = (not force) and self._selection_cached_for_all_k(sel, p)
        if reuse_sel:
            log.info("[%s][methods] %s selection fully cached, skip selector fit",
                     self.ds_name, sel.name)
        else:
            t_fit0 = time.time()
            sel.fit(X_sel, y_sel, num_clusters=self.ds.num_clusters,
                    max_k=max_k, highdim=self._hd(),
                    task=self.task, X_org=X_org_fit)
            t_fit = time.time() - t_fit0
        # Vectorized scoring fast path (declared methods only), equivalent to the reference scoring.
        if plan is not None:
            fast = (plan.get("fast_scores") or {}).get(sel.name)
            if fast:
                from . import approx as _ap
                t0 = time.time()
                sc = np.asarray(getattr(_ap, fast)(X_sel, y_sel), dtype=float)
                desc = bool(getattr(sel, "descending", True))
                sel._ranking = (np.argsort(-sc) if desc else np.argsort(sc)).astype(int)
                sel._scores = sc
                log.info("[%s][approx] %s vectorized scoring (%s, %.1f s)",
                         self.ds_name, sel.name, fast, time.time() - t0)

        model_items = self._model_items()
        path = None


        def _picked(k):
            """Selection for k of search methods; nestable paths are computed once at max_k and sliced."""
            nonlocal path
            if not getattr(sel, "nestable_path", False):
                return self._map_selection(screen, np.asarray(sel.select(k)))
            if path is None:
                # A cached smaller level can seed the greedy path to skip earlier steps.
                init = None
                if callable(getattr(sel, "resume_search", None)):
                    for kk in sorted((x for x in self._num_sets() if x < max_k),
                                     reverse=True):
                        pth = self.cache.selection_path(sel.name, ph, kk)
                        if self.cache.has(pth):
                            cand = self.cache.load_npy(pth)
                            if cand is not None and len(cand) == kk:
                                init = cand
                                log.info("[%s][methods] %s resuming from cached k=%d (%d features)",
                                         self.ds_name, sel.name, kk, kk)
                            break
                t0 = time.time()
                if init is not None:
                    path = np.asarray(sel.resume_search(max_k, init), dtype=int)
                else:
                    path = np.asarray(sel.select(max_k), dtype=int)
                log.info("[%s][methods] %s forward path computed once to k=%d (%.1fs), slicing prefixes",
                         self.ds_name, sel.name, max_k, time.time() - t0)
            return path[:k]

        for k in self._num_sets():
            if k == p:
                continue
            t_sel0 = time.time()
            if sel.mode == "ranking":
                rank_path = self.cache.ranking_path(sel.name, ph)
                if self.cache.has(rank_path) and not force:
                    try:
                        ranking = self._as_ranking(
                            self.cache.load_npy(rank_path), p, sel.name)
                    except Exception:
                        # Stale/corrupt cache (non-permutation or float ranking) -> recompute.
                        log.warning("[%s] ranking cache invalid, recomputing", sel.name)
                        ranking = self._as_ranking(
                            self._expand_ranking(screen, np.asarray(sel.ranking), p), p, sel.name)
                        self.cache.save_npy(rank_path, ranking)
                        n_new += 1
                    else:
                        n_cached += 1
                else:
                    ranking = self._as_ranking(
                            self._expand_ranking(screen, np.asarray(sel.ranking), p), p, sel.name)
                    self.cache.save_npy(rank_path, ranking)
                    n_new += 1
                selected = ranking[:k]
            else:
                sel_path = self.cache.selection_path(sel.name, ph, k)
                if self.cache.has(sel_path) and not force:
                    try:
                        selected = self._as_index(
                            self.cache.load_npy(sel_path), k, p, sel.name)
                    except Exception:
                        # Old version may have written float/duplicate indices -> recompute.
                        log.warning("[%s] k=%d selection cache invalid, recomputing", sel.name, k)
                        selected = self._as_index(_picked(k), k, p, sel.name)
                        self.cache.save_npy(sel_path, selected)
                        n_new += 1
                    else:
                        n_cached += 1
                else:
                    selected = self._as_index(_picked(k), k, p, sel.name)
                    self.cache.save_npy(sel_path, selected)
                    n_new += 1

            t_sel += time.time() - t_sel0
            missing = self._missing_model_items(sel.name, phf, k, model_items)
            if not missing:
                log.info("[%s][methods] %s k=%d: all %d model caches present",
                         self.ds_name, sel.name, k, len(model_items))
                continue
            t_acc0 = time.time()
            accs, preds, scores = self._eval_subset(
                self.ds, selected, missing, multi_lbl)
            t_acc += time.time() - t_acc0
            mhs = self._model_hashes(missing)
            for c, (name, _) in enumerate(missing):
                self.cache.save_npy(
                    self.cache.fsacc_model_path(
                        sel.name, phf, k, mhs[name], name),
                    np.asarray([accs[c]], dtype=float))
            self._save_method_outputs(sel.name, k, phf, missing, preds, scores)
        timing = {"fit_s": round(t_fit, 3), "selection_s": round(t_sel, 3),
                  "fsacc_s": round(t_acc, 3), "total_s": round(time.time() - t_method, 3)}
        return sel, n_cached, n_new, timing

    # ------------------------------------------------------------------
    # Stage 4: evaluation and summary
    # ------------------------------------------------------------------
    def run_evaluate(self, method_ids=None, fix: bool = False):
        """Evaluate: aggregate CI/NA/RBP from cache and fully overwrite all result tables."""
        self.prepare()
        ids = method_ids or registry_ids(self.cfg, self.task)
        ids = [m for m in ids if m in self.cfg.method_registry(self.task)
               and m not in getattr(self, "excluded", ())]
        seed = int(self.cfg.experiment["random"]["seed"])
        p = self.ds.n_features
        model_names = [name for name, _ in self._model_items()]

        fsf_names = [self.cfg.methods[mid]["display"] for mid in self.fsf_order]
        method_names = [self.cfg.methods[mid]["display"] for mid in ids]
        # CAC direction d_f: +1 if higher score is better, -1 otherwise.
        selectors = build_selectors(self.cfg, self.task, self.fsf_order, self.params_override)
        directions = [1 if s.descending else -1 for s in selectors]
        k_levels = [int(k) for k in self._num_sets() if int(k) != p]

        # q sensitivity levels: slice from the q_max cache, no recomputation.
        q_levels = [int(x) for x in self.cfg.experiment["random"].get("q_sensitivity", [])]
        q_levels = sorted(set(q_levels + [self._q_eff(p - 1)]))  # include effective max level
        cac_long_path = os.path.join(self.result_dir, f"cac_{self.task}.csv")
        rbp_long_path = os.path.join(self.result_dir, f"rbp_{self.task}.csv")

        # -- Dependency pre-check: list missing and block (or --fix to auto-compute) --
        missing = self._missing_eval_deps(ids, k_levels)
        if missing:
            if not fix:
                log.error("[%s][evaluate] %d missing dependencies, cannot evaluate:",
                          self.ds_name, len(missing))
                for kind, k, mid in missing[:50]:
                    log.error("    missing %s k=%s method=%s", kind, k, mid)
                log.error("    compute them first (e.g. python run.py --dataset %s "
                          "--stages metrics/methods), or rerun with --fix",
                          self.ds_name)
                raise RuntimeError("evaluate dependency check failed for %s" % self.ds_name)
            self._fix_eval_deps(missing)

        cac_q_cache, rbp_q_cache = {}, {}
        cac_rows, rbp_rows = {}, {}   # accumulated rows for full long-table rewrite (unique key -> row)
        fs_accs_by_k = {}   # k -> (fs_accs, meth_done), q-independent
        k_ok = []           # only successfully completed k levels for main/sensitivity summary
        for k in k_levels:
            q_max = self._q_eff(k)
            accs = self._load_baseline_matrix(k, q_max, seed, model_names)
            cols = [self.cache.load_npy(
                self.cache.metric_path(mid, self._param_hash_for(mid, "crit"),
                                       self.task, k, q_max, seed))
                for mid in self.fsf_order]
            metrics = np.column_stack(cols) if all(c is not None for c in cols) else None
            if accs is None or metrics is None:
                log.warning("[%s][evaluate] missing baseline/metrics for k=%d, skipped",
                            self.ds_name, k)
                continue
            k_ok.append(k)
            fs_accs, meth_done = [], []
            for mid in ids:
                acc = self._load_fsacc_row(
                    mid, self._param_hash_for(mid, "fsacc"), k, model_names)
                if acc is None:
                    continue
                fs_accs.append(acc)
                meth_done.append(mid)
            if fs_accs:
                fs_accs_by_k[k] = (np.array(fs_accs), meth_done)

            for q in q_levels:
                q_eff = min(q, q_max)
                if q_eff < 2:
                    continue
                sp, kd, spp, kdp = ev.compute_cac(accs[:q_eff], metrics[:q_eff], directions)
                cac_q_cache.setdefault(q, {})[k] = (sp, kd, spp, kdp)
                # Accumulate in memory (later q overwrites same key); full rewrite after the loop.
                for row in ev.cac_long_rows(k, model_names, fsf_names,
                                            sp, kd, spp, kdp, directions):
                    cac_rows[(k, row["metric"], row["model"])] = row
                if k in fs_accs_by_k:
                    fs, mdone = fs_accs_by_k[k]
                    rbp = ev.compute_rbp(fs, accs[:q_eff])
                    rbp_q_cache.setdefault(q, {})[k] = (fs, accs[:q_eff], mdone)
                    for row in ev.rbp_long_rows(
                            k, model_names,
                            [self.cfg.methods[m]["display"] for m in mdone], fs, rbp):
                        rbp_rows[(k, row["method"], row["model"])] = row

        # Two main long tables: full overwrite with current k levels and all methods.
        ev.write_long_full(cac_long_path, list(cac_rows.values()), ev.CAC_LONG_COLUMNS)
        ev.write_long_full(rbp_long_path, list(rbp_rows.values()), ev.RBP_LONG_COLUMNS)

        # Main (q_max) summary + sensitivity long tables.
        if cac_q_cache:
            cac_main = cac_q_cache.get(max(q_levels), {})
            if cac_main:
                ev.write_summary_cac(self.result_dir, self.ds_name, self.task, model_names,
                                    fsf_names, list(cac_main), cac_main, directions)
                ev.write_kendall_w(self.result_dir, self.ds_name, self.task, list(cac_main), cac_main, fsf_names)
                # Per-method results: one CSV per (dataset, method).
                ev.write_method_csvs(self.result_dir, self.ds_name, self.task, model_names,
                                     self.fsf_order, list(cac_main), cac_q_cache, rbp_q_cache, directions)
            ev.write_cac_sensitivity(self.result_dir, self.ds_name, self.task, model_names,
                                    fsf_names, k_ok, list(cac_q_cache), cac_q_cache, directions)
        if rbp_q_cache:
            rbp_main = rbp_q_cache.get(max(q_levels), {})
            if rbp_main:
                fsacc_by, base_by = {}, {}
                for k, (fs, base, mdone) in rbp_main.items():
                    base_by[k] = base
                    for r, mid in enumerate(mdone):
                        fsacc_by[(mid, k)] = fs[r:r + 1]
                ev.write_summary_rbp(self.result_dir, self.ds_name, self.task, model_names,
                                    ids, list(rbp_main), fsacc_by, base_by)
            ev.write_rbp_sensitivity(self.result_dir, self.ds_name, self.task, model_names,
                                    ids, k_levels, list(rbp_q_cache), rbp_q_cache)

        log.info("[%s][evaluate] done -> %s", self.ds_name, self.result_dir)
        self._export_method_prediction_tables(ids, k_levels)
        return self

    def _export_method_prediction_tables(self, ids, k_levels):
        """Export per-method raw classification results and confusion matrices.

        The fsraw npz files (one per method/k/model, written by
        ``_save_method_outputs``) remain the source of truth; this stage only
        derives two human-readable tables so that OA is never the only kept
        quantity:

        * ``method_metrics_<dataset>.csv``  - OA, balanced accuracy, macro/weighted
          F1, macro precision/recall per method/k/model (binary TN/FP/FN/TP too).
        * ``method_confusion_<dataset>.csv`` - long-form confusion counts
          (method, k, model, true_class, pred_class, count).

        Classification only; regression has no confusion matrix.
        """
        if self.task != "classification":
            return
        seed = int(self.cfg.experiment["random"]["seed"])
        mhs = self._model_hashes()
        model_names = [name for name, _ in self._model_items()]
        metric_rows, cm_rows = [], []
        missing, mismatch = 0, 0
        y_ref = None
        for mid in ids:
            ph = self._param_hash_for(mid, "fsacc")
            display = self.cfg.methods[mid]["display"]
            for k in k_levels:
                for name in model_names:
                    path = self.cache.fsraw_model_path(mid, ph, k, mhs[name], name)
                    if not self.cache.has(path):
                        missing += 1
                        continue
                    with np.load(path) as z:
                        y = np.asarray(z["y_true"]).reshape(-1).astype(int)
                        pred = np.asarray(z["pred"]).reshape(-1).astype(int)
                        classes = np.asarray(z["classes"]).reshape(-1)
                        cm_saved = np.asarray(z["confusion"], dtype=int)
                    if y_ref is None:
                        y_ref = y
                    labels = np.arange(len(classes))
                    cm = confusion_matrix(y, pred, labels=labels)
                    if not np.array_equal(cm, cm_saved):
                        mismatch += 1
                        log.warning("[%s][evaluate] %s k=%d %s: stored confusion "
                                    "differs from y_true/pred, exporting recomputed one",
                                    self.ds_name, mid, k, name)
                    support = np.bincount(y, minlength=len(classes)) > 0
                    present = labels[support]
                    per_class_recall = recall_score(
                        y, pred, labels=present, average=None, zero_division=0)
                    row = {
                        "dataset": self.ds_name, "task": self.task,
                        "method": mid, "method_display": display,
                        "k": k, "model": name,
                        "n_test": int(y.size), "n_classes": int(len(classes)),
                        "acc": float(np.mean(y == pred)),
                        "bacc": float(np.mean(per_class_recall)),
                        "f1_macro": float(f1_score(
                            y, pred, labels=present, average="macro", zero_division=0)),
                        "f1_weighted": float(f1_score(
                            y, pred, average="weighted", zero_division=0)),
                        "precision_macro": float(precision_score(
                            y, pred, labels=present, average="macro", zero_division=0)),
                    }
                    if len(classes) == 2:
                        row.update({"TN": int(cm[0, 0]), "FP": int(cm[0, 1]),
                                    "FN": int(cm[1, 0]), "TP": int(cm[1, 1])})
                    metric_rows.append(row)
                    for ti, cls in enumerate(classes):
                        for pi, pcls in enumerate(classes):
                            cm_rows.append({
                                "dataset": self.ds_name, "task": self.task,
                                "method": mid, "k": k, "model": name,
                                "true_class": int(cls), "pred_class": int(pcls),
                                "count": int(cm[ti, pi]),
                            })
        if not metric_rows:
            log.warning("[%s][evaluate] no fsraw files found; prediction tables not written",
                        self.ds_name)
            return
        path = os.path.join(self.result_dir, f"method_metrics_{self.ds_name}.csv")
        ev.write_csv_full(path, pd.DataFrame(metric_rows))
        path_cm = os.path.join(self.result_dir, f"method_confusion_{self.ds_name}.csv")
        ev.write_csv_full(path_cm, pd.DataFrame(cm_rows))
        log.info("[%s][evaluate] raw-result tables: %d metric rows, %d confusion rows "
                 "(missing raw=%d, confusion mismatch=%d)",
                 self.ds_name, len(metric_rows), len(cm_rows), missing, mismatch)

    def _nn_rows_methods(self) -> set:
        """Methods that build a sample x n matrix and therefore read max_rows_nn."""
        names = getattr(self, "_nn_rows_names", None)
        if names is None:
            names = {s.name for s in build_selectors(self.cfg, self.task, self.fsf_order,
                                                     self.params_override)
                     if getattr(s, "uses_nn_rows", False)}
            self._nn_rows_names = names
        return names

    def _param_hash_for(self, mid: str, part: str = "select") -> str:
        """Compose a part-specific cache key (crit / select / fsacc) for this method.

        The method identity enters the key as a manually controlled version
        token (``fseval.method_versions``), not as a source digest: edits that
        leave the numbers unchanged must not invalidate caches.
        """
        from .cache import compose_hash, param_hash
        from .method_versions import crit_token, select_token
        spec = self.cfg.methods[mid]
        params = dict(spec.get("params", {}))
        params.update((self.params_override or {}).get(mid, {}))
        if part != "crit":
            params = {k: v for k, v in params.items() if not k.startswith("crit_")}
            # Selection-side screening changes the selected pool; it must enter
            # the select/fsacc key even though it is not a method parameter.
            if self.ds is not None:
                plan = self._approx_plan(mid, self.ds.n_features)
                if plan is not None:
                    params["_selection_approx"] = plan
        ph = param_hash(params)
        # The unified n x n row cap is a global knob.  It enters the key of the
        # methods that read it, and only of those.
        if mid in self._nn_rows_methods():
            params["_max_rows_nn"] = int(self._hd().get("max_rows_nn", 5000))
            ph = param_hash(params)
        if part == "crit":
            return compose_hash(ph, crit_token(mid), self._method_comp_hash(mid))
        if part == "fsacc":
            # Model identity is appended as a separate per-model cache suffix,
            # not hashed into the whole five-model bundle.
            return compose_hash(ph, select_token(mid))

        return compose_hash(ph, select_token(mid))

    def _module_file(self, mid: str) -> str:
        """Absolute path of the implementation module (for source hashing)."""
        import importlib
        mod_name = self.cfg.methods[mid]["module"]
        return importlib.import_module(mod_name).__file__

    def _model_hash(self) -> str:
        """Hash of resolved model specs (global defaults + dataset overrides) and cluster count.

        The resolved spec, not just the dataset override, is hashed so that a
        change in models.yaml cannot silently reuse stale baseline/fsacc caches.
        """
        from .cache import param_hash
        payload = {
            "task": self.task,
            "models": effective_model_specs(self.cfg, self.task, self.ds_cfg),
            "num_clusters": self.ds.num_clusters,
        }
        return param_hash(payload)

    def _stats_hash(self) -> str:
        """Composite hash of all components (kept for compatibility; unused by new keys)."""
        import hashlib
        from .stats import component_hashes
        h = component_hashes(self._hd())
        payload = "|".join(f"{k}={v}" for k, v in sorted(h.items()))
        return hashlib.sha1(payload.encode()).hexdigest()[:10]

    def _comp_hashes(self) -> dict:
        from .stats import component_hashes
        if getattr(self, "_comp_hash_cache", None) is None:
            self._comp_hash_cache = component_hashes(self._hd())
        return self._comp_hash_cache

    def _method_comp_hash(self, mid: str) -> str:
        """Stat-component hashes for the criterion key (only components read by this method)."""
        from .statkeys import method_components
        deps = sorted(method_components(mid, self._module_file(mid)))
        h = self._comp_hashes()
        return "|".join(f"{c}:{h[c]}" for c in deps)

    def _missing_eval_deps(self, ids, k_levels):
        """List missing evaluate dependencies as (kind, k, model_or_method) tuples."""
        seed = int(self.cfg.experiment["random"]["seed"])
        model_names = [name for name, _ in self._model_items()]
        missing = []
        for k in k_levels:
            q_max = self._q_eff(k)
            for name in model_names:
                if not self.cache.has(self.cache.baseline_model_path(
                        self.task, k, q_max, seed, self._model_hashes()[name], name)):
                    missing.append(("baseline", k, name))
                if self.task == "classification" and not self.cache.has(
                        self.cache.rawpred_path(
                            self.task, k, q_max, seed,
                            self._model_hashes()[name], name)):
                    missing.append(("baseline_raw", k, name))
            for mid in self.fsf_order:
                if not self.cache.has(self.cache.metric_path(
                        mid, self._param_hash_for(mid, "crit"), self.task, k, q_max, seed)):
                    missing.append(("metrics", k, mid))
            for mid in ids:
                for name in model_names:
                    if not self.cache.has(self.cache.fsacc_model_path(
                            mid, self._param_hash_for(mid, "fsacc"), k,
                            self._model_hashes()[name], name)):
                        missing.append(("fsacc", k, f"{mid}:{name}"))
                    if self.task == "classification" and not self.cache.has(
                            self.cache.fsraw_model_path(
                                mid, self._param_hash_for(mid, "fsacc"), k,
                                self._model_hashes()[name], name)):
                        missing.append(("fsraw", k, f"{mid}:{name}"))
        return missing

    def _fix_eval_deps(self, missing):
        """Auto-compute missing dependencies (--fix): baseline/metrics by k, fsacc by method."""
        need_bs_k = sorted({k for kind, k, _ in missing
                           if kind in ("baseline", "baseline_raw")})
        need_met_k = sorted({k for kind, k, _ in missing if kind == "metrics"})
        need_mids = sorted({m.split(":", 1)[0] for kind, _, m in missing
                            if kind in ("fsacc", "fsraw")})
        if need_bs_k:
            self.run_baseline(jobs=int(self.cfg.experiment["parallel"]["jobs"]))
        if need_met_k:
            self.run_metrics(jobs=int(self.cfg.experiment["parallel"]["jobs"]))
        if need_mids:
            self.run_methods(method_ids=need_mids,
                             jobs=int(self.cfg.experiment["parallel"]["jobs"]))
        log.info("[%s][evaluate] --fix: missing dependencies computed "
                 "(baseline_k=%s, metrics_k=%s, methods=%s)",
                 self.ds_name, need_bs_k, need_met_k, need_mids)

    # ------------------------------------------------------------------
    def build_models(self):
        # tf-idf style sparse matrices cannot be mean-centered per subset.
        self.prepare()
        from scipy import sparse as _sp
        _x = getattr(self.ds, "X_train", None)
        if _x is None:
            _x = getattr(self.ds, "X", None)
        self.models = build_models(self.cfg, self.task, self.ds_cfg,
                                   sparse=_x is not None and _sp.issparse(_x))
        # Wrap LRC in OneVsRestClassifier for multiclass datasets (liblinear is binary only).
        if self.task == "classification" and "LRC" in self.models:
            y_tr = getattr(self.ds, "y_train", None)
            if y_tr is not None and len(np.unique(y_tr)) >= 3:
                from sklearn.multiclass import OneVsRestClassifier
                self.models["LRC"] = OneVsRestClassifier(self.models["LRC"])
        return self
