"""Unified dataset loading.

Builds three ``DirectoryIterator`` generators (train, validation, test) at a
configurable image size. Supports both Project 1's 128x128 legacy size and
Project 2's 224x224 default. Falls back gracefully if validation or test
folders are missing.
"""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

from tensorflow.keras.preprocessing.image import DirectoryIterator

from config import (
    BATCH_SIZE,
    IMAGE_SIZE,
    TEST_DIR,
    TRAIN_DIR,
    VAL_DIR,
)
from data.augmentation import build_eval_generator, build_train_generator
from logger_setup import get_logger


class DataBundle(NamedTuple):
    """Container for the three dataset splits and metadata."""

    train: DirectoryIterator
    validation: DirectoryIterator | None
    test: DirectoryIterator | None
    num_classes: int
    class_names: list[str]


def load_data(
    train_dir: Path = TRAIN_DIR,
    val_dir: Path = VAL_DIR,
    test_dir: Path = TEST_DIR,
    image_size: int = IMAGE_SIZE,
    batch_size: int = BATCH_SIZE,
) -> DataBundle:
    """Build train/val/test generators from on-disk class folders.

    Returns a :class:`DataBundle` with the generators and class metadata.
    Validation and test are optional: missing folders yield ``None``.
    """
    logger = get_logger("data.load")
    target_size = (image_size, image_size)

    if not train_dir.exists():
        raise FileNotFoundError(f"Training directory not found: {train_dir}")

    train_aug = build_train_generator()
    eval_aug = build_eval_generator()

    logger.info("Loading train data from %s (size=%s)", train_dir, target_size)
    train_gen = train_aug.flow_from_directory(
        str(train_dir),
        target_size=target_size,
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=True,
    )

    val_gen: DirectoryIterator | None = None
    if val_dir.exists():
        logger.info("Loading validation data from %s", val_dir)
        val_gen = eval_aug.flow_from_directory(
            str(val_dir),
            target_size=target_size,
            batch_size=batch_size,
            class_mode="categorical",
            shuffle=False,
        )
    else:
        logger.warning("Validation directory missing: %s", val_dir)

    test_gen: DirectoryIterator | None = None
    if test_dir.exists():
        logger.info("Loading test data from %s", test_dir)
        test_gen = eval_aug.flow_from_directory(
            str(test_dir),
            target_size=target_size,
            batch_size=batch_size,
            class_mode="categorical",
            shuffle=False,
        )
    else:
        logger.warning("Test directory missing: %s", test_dir)

    class_names = list(train_gen.class_indices.keys())
    logger.info(
        "Found %d classes, %d training samples",
        len(class_names),
        train_gen.samples,
    )

    return DataBundle(
        train=train_gen,
        validation=val_gen,
        test=test_gen,
        num_classes=len(class_names),
        class_names=class_names,
    )
