"""Config loading and path resolution.

Relative paths resolve against the repository root (parent of this package).
"""
from __future__ import annotations

import os
import copy

import yaml

PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(PACKAGE_DIR)          # repository root
CONFIG_DIR = os.path.join(PROJECT_ROOT, "configs")


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge two dicts (override wins)."""
    out = copy.deepcopy(base)
    for k, v in override.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


class Config:
    """Load and aggregate the experiment/methods/models/datasets YAML files."""

    def __init__(self, experiment_file: str | None = None,
                 methods_file: str | None = None,
                 models_file: str | None = None,
                 datasets_file: str | None = None):
        self.experiment_file = experiment_file or os.path.join(CONFIG_DIR, "experiment.yaml")
        self.methods_file = methods_file or os.path.join(CONFIG_DIR, "methods.yaml")
        self.models_file = models_file or os.path.join(CONFIG_DIR, "models.yaml")
        self.datasets_file = datasets_file or os.path.join(CONFIG_DIR, "datasets.yaml")

        with open(self.experiment_file, encoding="utf-8") as f:
            self.experiment = yaml.safe_load(f)
        with open(self.methods_file, encoding="utf-8") as f:
            self.methods = yaml.safe_load(f)["methods"]
        with open(self.models_file, encoding="utf-8") as f:
            self.models = yaml.safe_load(f)
        with open(self.datasets_file, encoding="utf-8") as f:
            self.datasets = yaml.safe_load(f)["datasets"]

        self._resolve_paths()

    # ---------- paths ----------
    def _resolve_paths(self):
        p = self.experiment["paths"]
        self.data_dir = self._abs(p["data_dir"])
        self.cache_dir = self._abs(p["cache_dir"])
        self.result_dir = self._abs(p["result_dir"])
        for d in (self.cache_dir, self.result_dir):
            os.makedirs(d, exist_ok=True)

    def _abs(self, rel: str) -> str:
        if os.path.isabs(rel):
            return rel
        return os.path.normpath(os.path.join(PROJECT_ROOT, rel))

    # ---------- datasets ----------
    @property
    def dataset_names(self) -> list:
        return list(self.datasets)

    def dataset(self, name: str) -> dict:
        if name not in self.datasets:
            raise KeyError(f"Unknown dataset: {name} (available: {sorted(self.datasets)})")
        return self.datasets[name]

    def dataset_file(self, name: str) -> str:
        rel = self.datasets[name]["file"]
        return rel if os.path.isabs(rel) else os.path.normpath(os.path.join(self.data_dir, rel))

    # ---------- methods ----------
    def method_registry(self, task: str) -> dict:
        """Return the {id: spec} registry available for this task."""
        return {mid: spec for mid, spec in self.methods.items()
                if task in spec.get("task_types", [])}

    # ---------- models ----------
    def model_spec(self, task: str, key: str) -> dict:
        spec = copy.deepcopy(self.models[task][key])
        return spec
