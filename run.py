"""One-click experiment runner (reqs 2/3/10).

Examples (see README.md):
    python run.py                          # all datasets, all stages
    python run.py --dataset wine_quality --stages all
    python run.py --task classification --jobs 4
    python run.py --methods variance mrmr erfs --force
    python run.py --params '{"rspca": {"sigma": 0.5}}'
"""
from __future__ import annotations

import argparse
import json
import os
import sys

# Windows: loky multiprocessing + OpenBLAS multithreading can segfault (e.g. KMeans),
# so cap per-process threads before any numpy/sklearn import.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from fseval.config import Config
from fseval.logging_utils import setup_logging, get_logger
from fseval.pipeline import DatasetExperiment


def main(argv=None):
    parser = argparse.ArgumentParser(description="SMI feature-selection evaluation experiment (refactored)")
    parser.add_argument("--config-dir", default=None, help="configs directory (default experiment/configs)")
    parser.add_argument("--dataset", nargs="+", default=None, help="dataset names (default: all)")
    parser.add_argument("--task", choices=["classification", "regression", "clustering"],
                        default=None, help="run only datasets of the given task")
    parser.add_argument("--stages", default="all",
                        choices=["all", "baseline", "metrics", "methods", "evaluate"],
                        help="stages to run (default: all)")
    parser.add_argument("--methods", nargs="+", default=None, help="run only the given methods (default: all registered)")
    parser.add_argument("--jobs", type=int, default=None, help="number of parallel jobs (overrides yaml)")
    parser.add_argument("--force", action="store_true", help="ignore cache and recompute")
    parser.add_argument("--fix", action="store_true",
                        help="auto-compute missing evaluate dependencies (baseline/metrics/methods) then aggregate")
    parser.add_argument("--purge-methods", nargs="+", default=None,
                        help="purge only: delete all caches (metrics/ranking/selection/fsacc) for the given methods; "
                             "recompute after implementation changes to avoid silently hitting stale results")
    parser.add_argument("--params", default=None, help='method param override, JSON e.g. {"rspca":{"sigma":0.5}}')
    args = parser.parse_args(argv)

    if args.config_dir:
        cfg = Config(
            experiment_file=os.path.join(args.config_dir, "experiment.yaml"),
            methods_file=os.path.join(args.config_dir, "methods.yaml"),
            models_file=os.path.join(args.config_dir, "models.yaml"),
            datasets_file=os.path.join(args.config_dir, "datasets.yaml"),
        )
    else:
        cfg = Config()
    if args.jobs:
        cfg.experiment["parallel"]["jobs"] = args.jobs
    setup_logging(level=cfg.experiment["logging"]["level"],
                  log_file=cfg.experiment["logging"].get("log_file"),
                  result_dir=cfg.result_dir)
    log = get_logger()

    params_override = json.loads(args.params) if args.params else None
    datasets = args.dataset or cfg.dataset_names
    if args.task:
        datasets = [d for d in datasets if cfg.dataset(d)["task"] == args.task]

    if not datasets:
        log.error("No datasets to run; check --dataset/--task")
        sys.exit(1)

    jobs = args.jobs or int(cfg.experiment["parallel"]["jobs"])
    log.info("=== SMI experiment: datasets=%s, stages=%s, jobs=%d ===", datasets, args.stages, jobs)

    # -- purge only: delete caches of the given methods, then exit --
    if args.purge_methods:
        from fseval.cache import Cache
        for name in datasets:
            cache = Cache(cfg.cache_dir, name)
            n = cache.purge_methods(args.purge_methods)
            log.info("[%s] purged %d cache files for methods=%s",
                     name, n, args.purge_methods)
        return

    failed = []
    for name in datasets:
        log.info("=" * 60)
        log.info("dataset: %s (task=%s)", name, cfg.dataset(name)["task"])
        try:
            exp = DatasetExperiment(cfg, name, force=args.force, params_override=params_override)
            exp.build_models()
            if args.stages in ("all", "baseline"):
                exp.run_baseline(jobs=jobs)
            if args.stages in ("all", "metrics"):
                exp.run_metrics(jobs=jobs)
            if args.stages in ("all", "methods"):
                exp.run_methods(method_ids=args.methods, jobs=jobs, force=args.force)
            if args.stages in ("all", "evaluate"):
                # evaluate always aggregates all methods (long-table upsert; partial reruns keep data of other methods).
                exp.run_evaluate(method_ids=args.methods, fix=args.fix)
            log.info("dataset %s OK", name)
        except Exception:
            log.exception("dataset %s FAILED", name)
            failed.append(name)

    if failed:
        log.error("Done, but some datasets failed: %s", failed)
        sys.exit(1)
    log.info("All done ✔")
    log.info("Summary CSV: %s", cfg.result_dir)


if __name__ == "__main__":
    main()
