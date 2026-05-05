"""Dataset splitter.

Auto-detects whether the dataset is already split into ``train``,
``validation``, ``test`` subfolders. If not, performs an 80/10/10 split
that preserves the per-class file distribution.

Supports both layouts:

* **Pre-split** (Project 2): ``dataset/{train,validation,test}/<class>/...``
* **Flat** (Project 1):      ``dataset/<class>/...``
"""

from __future__ import annotations

import random
import shutil
from pathlib import Path

from config import (
    DATASET_PATH,
    RANDOM_SEED,
    TEST_DIR,
    TEST_SPLIT,
    TRAIN_DIR,
    TRAIN_SPLIT,
    VAL_DIR,
    VAL_SPLIT,
)
from logger_setup import get_logger


_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def is_pre_split(base: Path = DATASET_PATH) -> bool:
    """Return True if train/validation/test subfolders all exist."""
    return (base / "train").exists() and (base / "validation").exists() and (base / "test").exists()


def _list_image_files(folder: Path) -> list[Path]:
    """Return image files directly inside ``folder`` (non-recursive)."""
    return [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTS]


def _flat_class_dirs(base: Path) -> list[Path]:
    """Class folders in a flat dataset layout (skipping reserved split names)."""
    reserved = {"train", "validation", "test"}
    return [p for p in base.iterdir() if p.is_dir() and p.name not in reserved]


def split_dataset(
    source: Path = DATASET_PATH,
    train_dir: Path = TRAIN_DIR,
    val_dir: Path = VAL_DIR,
    test_dir: Path = TEST_DIR,
    train_ratio: float = TRAIN_SPLIT,
    val_ratio: float = VAL_SPLIT,
    test_ratio: float = TEST_SPLIT,
    seed: int = RANDOM_SEED,
    move: bool = False,
) -> dict[str, int]:
    """Split a flat dataset into 80/10/10 (or configured) train/val/test.

    Files are copied (default) or moved into per-class subfolders under each
    split directory. Returns a summary dict mapping split name to file count.
    """
    logger = get_logger("data.split")

    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0")

    if is_pre_split(source):
        logger.info("Dataset already pre-split at %s; nothing to do.", source)
        counts = {
            "train": sum(len(_list_image_files(d)) for d in train_dir.iterdir() if d.is_dir()),
            "validation": sum(len(_list_image_files(d)) for d in val_dir.iterdir() if d.is_dir()),
            "test": sum(len(_list_image_files(d)) for d in test_dir.iterdir() if d.is_dir()),
        }
        return counts

    class_dirs = _flat_class_dirs(source)
    if not class_dirs:
        raise FileNotFoundError(f"No class folders found under {source}")

    rng = random.Random(seed)
    counts = {"train": 0, "validation": 0, "test": 0}

    for cls_dir in class_dirs:
        files = _list_image_files(cls_dir)
        rng.shuffle(files)

        n = len(files)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        # remainder goes to test so we don't lose any files

        splits = {
            train_dir / cls_dir.name: files[:n_train],
            val_dir / cls_dir.name: files[n_train : n_train + n_val],
            test_dir / cls_dir.name: files[n_train + n_val :],
        }

        for dest_dir, items in splits.items():
            dest_dir.mkdir(parents=True, exist_ok=True)
            for src in items:
                dst = dest_dir / src.name
                if move:
                    shutil.move(str(src), str(dst))
                else:
                    shutil.copy2(str(src), str(dst))

        counts["train"] += len(splits[train_dir / cls_dir.name])
        counts["validation"] += len(splits[val_dir / cls_dir.name])
        counts["test"] += len(splits[test_dir / cls_dir.name])
        logger.info(
            "Class %-20s -> train=%d val=%d test=%d",
            cls_dir.name,
            len(splits[train_dir / cls_dir.name]),
            len(splits[val_dir / cls_dir.name]),
            len(splits[test_dir / cls_dir.name]),
        )

    logger.info("Split complete: %s", counts)
    return counts


if __name__ == "__main__":
    split_dataset()
