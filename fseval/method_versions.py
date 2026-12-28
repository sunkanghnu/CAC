"""Version tokens for method cache keys.

The criterion and selection cache keys used to embed a digest of the method
module source, so every edit - a comment, a refactor, a docstring - invalidated
all cached numbers and forced a full recompute.  Keys now compose a version
token instead: a short, human-controlled semantic version per method and side.

Protocol
--------
* Bumping a version is a *semantic* claim: "this method now produces different
  numbers".  Cosmetic or provably equivalent edits (same value up to rounding,
  verified by a spot-check) must NOT bump anything.
* After a bump, previously cached files are either
    - rekeyed (renamed to the new token) when the numbers did not change, or
    - recomputed when the numbers did change,
  via ``python -m fseval.rekey_versions`` (which discovers the hash currently
  embedded in the file names and rewrites it).
* A bump applies to every dataset.  When only a gated subset of datasets
  changes (for instance criteria that switch to an approximation above a
  subset-size threshold), the unchanged datasets are rekeyed and the changed
  ones are recomputed.
"""
from __future__ import annotations

DEFAULT_VERSION = "1"

# criterion-side versions (metrics/ keys)
CRIT_VERSIONS = {
    # Renyi-2 spectral-moment criterion instead of the O(k^4) SVD-entropy of
    # every leading sub-matrix; enabled only above max_k = 1000.
    "rep_entropy": "2",
    # Zero-variance columns dropped + Cholesky/LDL log-determinant instead of
    # the dense positive-spectrum sum; enabled only above max_k = 1000.
    "mdcm": "2",
}

# selection-side versions (ranking/ selection/ fsacc/ fsraw/ keys)
SELECT_VERSIONS: dict = {}


def _token(prefix: str, mid: str, table: dict) -> str:
    return "%s%s" % (prefix, table.get(mid, DEFAULT_VERSION))


def crit_token(mid: str) -> str:
    """Version token entering the criterion (metrics) key of ``mid``."""
    return _token("c", mid, CRIT_VERSIONS)


def select_token(mid: str) -> str:
    """Version token entering the selection-side key of ``mid``."""
    return _token("s", mid, SELECT_VERSIONS)


def crit_version(mid: str) -> str:
    return CRIT_VERSIONS.get(mid, DEFAULT_VERSION)


def select_version(mid: str) -> str:
    return SELECT_VERSIONS.get(mid, DEFAULT_VERSION)
