"""Unified logging setup using Python's standard logging module.

Writes to both console and a rotating-friendly log file under ``logs/``.
Replaces the per-file ``sys.stdout`` redirection used in Project 2.
"""

import logging
import sys
from pathlib import Path

from config import TRAINING_LOG_FILE, LOG_PATH


_LOGGER_NAME = "medicinal_plant_classifier"


def get_logger(name: str | None = None, log_file: Path | None = None) -> logging.Logger:
    """Return a configured logger that writes to both console and file.

    Calling ``get_logger`` repeatedly returns the same configured logger
    without adding duplicate handlers.
    """
    logger = logging.getLogger(name or _LOGGER_NAME)
    if logger.handlers:
        return logger

    LOG_PATH.mkdir(parents=True, exist_ok=True)
    target = log_file or TRAINING_LOG_FILE

    logger.setLevel(logging.INFO)
    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(target, encoding="utf-8")
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler(stream=sys.stdout)
    stream_handler.setFormatter(fmt)
    logger.addHandler(stream_handler)

    logger.propagate = False
    return logger
