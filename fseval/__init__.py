"""fseval: feature-selection evaluation framework (refactored).

Modules:
    config        YAML config loading and path resolution
    logging_utils unified logging
    cache         cache management (npy/pkl, skip on hit)
    datasets      unified data loading (mirrors original scripts)
    models        task model construction (YAML registry + dataset overrides)
    evaluation    CI / NA / Kendall W computation and result output
    pipeline      per-dataset flow (random baseline -> metrics -> methods -> evaluation)
    runner        CLI logic (per-dataset, method-level joblib parallelism)
    methods       17 feature-selection functions (one file each, unified interface)
"""
