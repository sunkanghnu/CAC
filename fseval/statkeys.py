"""Resolve which statistic components each method depends on, for fine-grained cache keys."""
from __future__ import annotations

import ast
import os

from .stats import COMPONENTS, SCORE_TO_COMPONENT

_GROUP_COMPS = {
    "scores": set(SCORE_TO_COMPONENT.values()),
    "matrices": {"entropy"},
    "mrmr": {"anova", "mrmr_corr"},
    "mcfs": {"mcfs"},
}


def _parse(path: str) -> ast.Module:
    with open(path, encoding="utf-8") as f:
        return ast.parse(f.read(), filename=path)


def _find_criterion(tree: ast.Module):
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "criterion":
            return node
    return None


def _score_key_from_module(path: str) -> str | None:
    tree = _parse(path)
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            for sub in node.body:
                if isinstance(sub, ast.Assign):
                    for t in sub.targets:
                        if isinstance(t, ast.Name) and t.id == "score_key" \
                                and isinstance(sub.value, ast.Constant) \
                                and isinstance(sub.value.value, str):
                            return sub.value.value
    return None


def method_components(mid: str, module_path: str) -> set[str]:
    """Set of statistic components a criterion depends on, with conservative fallback to all."""
    key = _score_key_from_module(module_path)
    if key:
        comp = SCORE_TO_COMPONENT.get(key)
        if comp:
            return {comp}
    tree = _parse(module_path)
    fn = _find_criterion(tree)
    if fn is None:
        return set(COMPONENTS)

    funcs = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    comps: set[str] = set()
    unknown = False
    seen = {id(fn)}
    work = [fn]
    while work:
        cur = work.pop()
        explained: set[int] = set()
        for node in ast.walk(cur):
            # Follow stats passed to same-module helpers (expand recursively).
            if isinstance(node, ast.Call):
                for a in node.args:
                    if isinstance(a, ast.Name) and a.id == "stats":
                        explained.add(id(a))
                        fname = None
                        f = node.func
                        if isinstance(f, ast.Attribute):
                            fname = f.attr
                        elif isinstance(f, ast.Name):
                            fname = f.id
                        nxt = funcs.get(fname)
                        if nxt is not None and id(nxt) not in seen:
                            seen.add(id(nxt))
                            work.append(nxt)
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) \
                    and node.value.id == "stats":
                explained.add(id(node.value))
                if node.attr in _GROUP_COMPS:
                    comps |= _GROUP_COMPS[node.attr]
                # Other attrs (max_graph/seed/_phi_cache) are config/caches, not data dependencies.
        for node in ast.walk(cur):
            if isinstance(node, ast.Name) and node.id == "stats" and id(node) not in explained:
                unknown = True
    if unknown:
        return set(COMPONENTS)
    return comps


def task_components(cfg, task: str, fsf_order) -> list[str]:
    """Union of components needed by all FSFs of a task (drives SharedStats precompute)."""
    out: set[str] = set()
    for mid in fsf_order:
        spec = cfg.methods.get(mid)
        if not spec:
            continue
        mod = spec.get("module")
        if not mod:
            continue
        try:
            import importlib
            path = importlib.import_module(mod).__file__
        except Exception:                       # noqa: BLE001
            out |= set(COMPONENTS)
            continue
        out |= method_components(mid, path)
    # ReliefF is classification-only and RReliefF regression-only.  The parser
    # falls back to all components for a few methods, which must not trigger the
    # irrelevant n^2 kernel on the other task.
    if task != "regression":
        out.discard("rrelieff")
    if task != "classification":
        out.discard("relieff")
    if not out:
        out = set(COMPONENTS)
    return [c for c in COMPONENTS if c in out]
