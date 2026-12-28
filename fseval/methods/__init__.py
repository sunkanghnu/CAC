"""Selector registry: build selectors from configs/methods.yaml."""
from __future__ import annotations

import importlib


def build_selector(spec: dict, params_override: dict | None = None):
    mod = importlib.import_module(spec["module"])
    cls = getattr(mod, spec["class"])
    params = dict(spec.get("params", {}))
    params.update(params_override or {})
    return cls(params=params)


def build_selectors(cfg, task: str, method_ids=None, params_override: dict | None = None):
    """Build selectors available for a task, in registry order."""
    registry = cfg.method_registry(task)
    ids = method_ids if method_ids is not None else list(registry)
    selectors = []
    for mid in ids:
        spec = registry[mid]
        sel = build_selector(spec, (params_override or {}).get(mid))
        sel.name = mid
        sel.display_name = spec.get("display", mid)
        selectors.append(sel)
    return selectors


def registry_ids(cfg, task: str) -> list[str]:
    return list(cfg.method_registry(task))
