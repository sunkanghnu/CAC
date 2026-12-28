"""Source hashing: AST-based code fingerprints for cache keys.

Byte hashing would invalidate all caches on any comment/blank-line edit, so AST
hashing keeps only structure and constants. Fingerprints use the reachable-
function closure from the entry points of each side, so editing the selection
side does not invalidate the expensive criterion-value caches. Shared modules
enter both fingerprints since they can affect both sides.
"""
from __future__ import annotations

import ast
import hashlib
import os

# Core modules shared by both sides (relative to fseval package root).
# Do NOT append method-specific helpers here: that changes the hash of every
# method.  Put method-specific shared modules in _EXTRA_DEPS below.
_SHARED_DEPS = (
    "base.py",
    "highdim.py",
    "methods/_legacy_selectors.py",
    "methods/_legacy_metrics.py",
)

# Method-specific shared dependencies.  A change to one of these files
# invalidates only the methods that actually import it.
_EXTRA_DEPS = {
    "methods/representation_entropy.py": ("entropy_dual.py", "spectral_gram.py"),
    "methods/spectrum.py": ("spectral_gram.py", "entropy_dual.py"),
    "methods/mdcm.py": ("methods/mdcm_fast.py",),
    "methods/mici.py": ("methods/mici_fast.py",),
    "methods/mcfs.py": ("methods/mcfs_fast.py",),
    "methods/laplacian_score.py": ("methods/laplacian_fast.py",),
    "methods/inffs.py": ("methods/inffs_fast.py",),
}
# stats.py is excluded: its deps resolve to component hashes entering only
# the metrics key; including it would invalidate selection/fsacc/ranking
# caches on any stats refactor.

# Selection-side entry points (names vary across methods).
# __init__ enters both sides because it sets fields read by both.
_SELECT_ENTRIES = ("__init__", "fit", "select", "_search", "_compute_scores",
                   "_compute_ranking", "ranking")
# Criterion-side entry points
_CRIT_ENTRIES = ("__init__", "criterion")

# A few criterion implementations have a dedicated batch entry point that is
# not called by ``criterion``.  Include it only for those modules so their
# criterion cache keys cannot go stale after a batch-path change, while other
# methods with a criterion_column keep their existing keys.
_CRIT_EXTRA_BY_MODULE = {
    "methods/spectrum.py": ("criterion_column",),
    "methods/concrete_ae.py": ("criterion_column",),
}


_FSEVAL_ROOT = os.path.dirname(os.path.abspath(__file__))


def _strip_docstrings(tree: ast.AST) -> ast.AST:
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            body = getattr(node, "body", None)
            if body and isinstance(body[0], ast.Expr) \
                    and isinstance(getattr(body[0], "value", None), ast.Constant) \
                    and isinstance(body[0].value.value, str):
                node.body = body[1:] or [ast.Pass()]
    return tree


def _parse(path: str) -> ast.Module:
    with open(path, encoding="utf-8") as f:
        return _strip_docstrings(ast.parse(f.read(), filename=path))


def _module_functions(tree: ast.Module) -> dict[str, ast.AST]:
    """Map module-level function names to defs (incl. "Class.method" aliases)."""
    out: dict[str, ast.AST] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out[node.name] = node
        elif isinstance(node, ast.ClassDef):
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    out["%s.%s" % (node.name, sub.name)] = sub
                    # method-name-only index collides across classes; keep the first
                    out.setdefault(sub.name, sub)
    return out


def _referenced_names(node: ast.AST) -> set[str]:
    names = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name):
            names.add(sub.id)
        elif isinstance(sub, ast.Attribute):
            names.add(sub.attr)
    return names


def _closure_nodes(tree: ast.Module, entries: tuple[str, ...]) -> list[ast.AST]:
    """Collect reachable function defs from entry points (recursive, by name).
    
    `_referenced_names` returns a set; since Python string hashing is randomized
    per process, iterating it directly would yield different hashes across
    processes. Sort names before pushing and sort results for cross-process stability.
    """
    funcs = _module_functions(tree)
    seen: set[str] = set()
    stack = [e for e in entries if e in funcs]
    picked: list[tuple[str, ast.AST]] = []
    while stack:
        name = stack.pop()
        if name in seen:
            continue
        seen.add(name)
        node = funcs[name]
        picked.append((name, node))
        for ref in sorted(_referenced_names(node)):
            if ref in funcs and ref not in seen and ref not in entries:
                stack.append(ref)
    return [n for _name, n in sorted(picked, key=lambda x: x[0])]


def _dump(nodes: list[ast.AST]) -> str:
    return "\n".join(ast.dump(n, annotate_fields=True, include_attributes=False)
                     for n in nodes)


def _file_ast_hash(path: str) -> str:
    tree = _parse(path)
    return hashlib.sha1(ast.dump(tree, annotate_fields=True, include_attributes=False)
                        .encode()).hexdigest()


def _dep_digest(rel_paths: tuple[str, ...]) -> str:
    parts = []
    for rel in rel_paths:
        p = os.path.join(_FSEVAL_ROOT, rel)
        if os.path.isfile(p):
            parts.append(_file_ast_hash(p))
    if not parts:
        return ""
    return hashlib.sha1("|".join(parts).encode()).hexdigest()


def _shared_digest() -> str:
    return _dep_digest(_SHARED_DEPS)


def _module_rel(module_path: str) -> str:
    rel = os.path.relpath(os.path.abspath(module_path), _FSEVAL_ROOT)
    return rel.replace(os.sep, "/")


def _functions_digest(module_path: str, entries: tuple[str, ...]) -> str:
    tree = _parse(module_path)
    nodes = _closure_nodes(tree, entries)
    # Include module-level constants/imports too (e.g. _DEFAULT_DEPTH = 3 affects results)
    consts = [n for n in tree.body
              if isinstance(n, (ast.Assign, ast.AnnAssign, ast.Import, ast.ImportFrom))]
    # Class-level declarations (name/input/mode/uses_org/...) affect behavior but
    # are not inside the function closure.  Include them so changing input="raw"
    # cannot silently reuse selection/criterion caches.
    class_attrs = []
    for n in tree.body:
        if isinstance(n, ast.ClassDef):
            for stmt in n.body:
                if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
                    class_attrs.append(stmt)
    payload = _dump(nodes) + "\n" + _dump(consts) + "\n" + _dump(class_attrs)
    return hashlib.sha1(payload.encode()).hexdigest()


def module_ast_hash(path: str) -> str:
    """Whole-module AST hash (public, for non-method modules like stats.py)."""
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    return _file_ast_hash(path)


_cache: dict[tuple[str, float, str], str] = {}


def method_hashes(module_path: str) -> tuple[str, str]:
    """Return (crit_hash, select_hash), 10 hex chars each.
    
    Both fold in the shared-deps digest; the two sides of one file stay independent.
    """
    if not os.path.isfile(module_path):
        raise FileNotFoundError(module_path)
    mtime = os.path.getmtime(module_path)
    key = (module_path, mtime, "both")
    if key in _cache:
        return _cache[key]  # type: ignore[return-value]
    shared = _shared_digest()
    extra = _dep_digest(_EXTRA_DEPS.get(_module_rel(module_path), ()))
    if extra:
        # Only methods that actually import the auxiliary module get a new
        # shared digest.  Unlisted methods keep their previous keys.
        shared = hashlib.sha1((shared + extra).encode()).hexdigest()
    crit_entries = _CRIT_ENTRIES + _CRIT_EXTRA_BY_MODULE.get(_module_rel(module_path), ())
    crit = hashlib.sha1((_functions_digest(module_path, crit_entries) + shared)
                        .encode()).hexdigest()[:10]
    sel = hashlib.sha1((_functions_digest(module_path, _SELECT_ENTRIES) + shared)
                       .encode()).hexdigest()[:10]
    _cache[key] = (crit, sel)  # type: ignore[assignment]
    return crit, sel
