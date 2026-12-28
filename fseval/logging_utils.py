"""Unified logging: one line per cache hit / phase change at the configured level, to avoid noise."""
from __future__ import annotations

import logging
import os
import sys

_configured = False


def setup_logging(level: str = "INFO", log_file: str | None = None,
                  result_dir: str | None = None) -> logging.Logger:
    global _configured
    logger = logging.getLogger("fseval")
    if _configured:
        return logger
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    fmt = logging.Formatter("[%(asctime)s %(levelname)s] %(message)s", "%H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    if log_file and result_dir:
        os.makedirs(result_dir, exist_ok=True)
        fh = logging.FileHandler(os.path.join(result_dir, log_file), encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    _configured = True
    return logger


def get_logger() -> logging.Logger:
    return logging.getLogger("fseval")
