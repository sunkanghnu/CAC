"""Build task models from models.yaml with per-dataset overrides.

A model spec may declare `preprocess: standardize`; the estimator is then wrapped
in a per-subset Pipeline(StandardScaler -> estimator), so scaling is fitted on the
training split of that subset only and reused for its test split.  The experiment
keeps a fixed all-data standardized view for the metric/model side; the model
pipeline still refits on each selected training subset, which preserves the
historical SVM path.
"""
from __future__ import annotations

import copy
import importlib

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import Config


def effective_model_specs(cfg: Config, task: str, dataset_cfg: dict) -> dict:
    """Return the resolved model spec per model, including dataset overrides.

    Used by build_models and by the cache hash.  Keeping one resolver prevents
    a situation where a global models.yaml change does not invalidate caches.
    """
    resolved = {}
    base_models = cfg.models[task]
    overrides = dataset_cfg.get("models", {}) or {}
    for key, base_spec in base_models.items():
        spec = copy.deepcopy(base_spec)
        params = dict(spec.get("params", {}))
        params.update(overrides.get(key, {}) or {})
        spec["params"] = params
        resolved[key] = spec
    return resolved


def build_models(cfg: Config, task: str, dataset_cfg: dict, sparse: bool = False) -> dict:
    """Return {model_abbrev: instance}; dataset_cfg["models"] overrides params by name.

    sparse=True (tf-idf input) keeps the per-subset scaler without centering:
    StandardScaler cannot center sparse matrices, and centering a row-normalized
    tf-idf matrix is meaningless anyway.
    """
    specs = effective_model_specs(cfg, task, dataset_cfg)
    models = {}
    for key, spec in specs.items():
        params = dict(spec.get("params", {}))
        if task == "clustering" and key in ("KMS", "AGC", "SPC", "BIR"):
            params["n_clusters"] = dataset_cfg["num_clusters"]
        mod = importlib.import_module(spec["module"])
        cls = getattr(mod, spec["class"])
        estimator = cls(**params)
        preprocess = spec.get("preprocess")
        if preprocess == "standardize":
            estimator = make_pipeline(StandardScaler(with_mean=not sparse), estimator)
        elif preprocess not in (None, "none"):
            raise ValueError(f"Unknown preprocess '{preprocess}' for model {key}")
        models[key] = estimator
    return models
