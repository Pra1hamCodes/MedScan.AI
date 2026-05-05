"""Environment verification for the unified medicinal plant classifier.

Checks Python version, required packages, GPU availability, and dataset
folder structure. Run this before training to surface configuration issues.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

from config import (
    DATASET_PATH,
    NUM_CLASSES,
    SUPPORTED_MODELS,
    TEST_DIR,
    TRAIN_DIR,
    VAL_DIR,
    ensure_directories,
)
from logger_setup import get_logger


REQUIRED_PACKAGES = (
    "tensorflow",
    "keras",
    "numpy",
    "pandas",
    "matplotlib",
    "seaborn",
    "sklearn",
    "cv2",
)


def check_python_version(min_major: int = 3, min_minor: int = 9) -> bool:
    """Return True if running on Python >= 3.9."""
    ok = sys.version_info >= (min_major, min_minor)
    return ok


def check_packages() -> dict[str, bool]:
    """Try to import each required package, return a {package: ok} mapping."""
    status: dict[str, bool] = {}
    for pkg in REQUIRED_PACKAGES:
        try:
            importlib.import_module(pkg)
            status[pkg] = True
        except ImportError:
            status[pkg] = False
    return status


def check_gpu() -> int:
    """Return the number of GPUs visible to TensorFlow (0 if none)."""
    try:
        import tensorflow as tf
        return len(tf.config.list_physical_devices("GPU"))
    except Exception:
        return 0


def check_dataset() -> dict[str, object]:
    """Inspect the dataset folder and return summary information."""
    info: dict[str, object] = {"exists": DATASET_PATH.exists()}
    if not info["exists"]:
        return info

    pre_split = TRAIN_DIR.exists() and VAL_DIR.exists() and TEST_DIR.exists()
    info["pre_split"] = pre_split

    sample_dir: Path = TRAIN_DIR if pre_split else DATASET_PATH
    if sample_dir.exists():
        class_dirs = [p for p in sample_dir.iterdir() if p.is_dir()]
        info["num_classes_found"] = len(class_dirs)
        info["class_names"] = sorted(p.name for p in class_dirs)
    return info


def main() -> int:
    """Run all checks and print a status report."""
    logger = get_logger("check_setup")
    ensure_directories()

    logger.info("=" * 70)
    logger.info("ENVIRONMENT CHECK")
    logger.info("=" * 70)

    py_ok = check_python_version()
    logger.info(
        "Python %s.%s.%s -> %s",
        sys.version_info.major, sys.version_info.minor, sys.version_info.micro,
        "OK" if py_ok else "TOO OLD (need >= 3.9)",
    )

    pkg_status = check_packages()
    for pkg, ok in pkg_status.items():
        logger.info("  %-12s %s", pkg, "OK" if ok else "MISSING")

    gpus = check_gpu()
    logger.info("GPUs available: %d", gpus)

    ds_info = check_dataset()
    logger.info("Dataset path: %s", DATASET_PATH)
    logger.info("  exists      : %s", ds_info.get("exists"))
    logger.info("  pre-split   : %s", ds_info.get("pre_split"))
    logger.info("  classes     : %s", ds_info.get("num_classes_found"))

    logger.info("Supported models: %s", ", ".join(SUPPORTED_MODELS))
    logger.info("Configured num_classes: %d", NUM_CLASSES)

    failed = not py_ok or not all(pkg_status.values())
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
