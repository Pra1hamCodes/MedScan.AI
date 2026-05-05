"""Data augmentation factory.

Builds Keras ``ImageDataGenerator`` instances for train, validation, and
test splits. The training generator applies the superset of augmentations
from both Project 1 and Project 2 (rotation 40 degrees, shifts 0.2,
shear 0.2, zoom 0.2, horizontal + vertical flip, brightness 0.8 to 1.2).
Validation and test generators only rescale.
"""

from __future__ import annotations

from tensorflow.keras.preprocessing.image import ImageDataGenerator

from config import AUGMENTATION_CONFIG


def build_train_generator() -> ImageDataGenerator:
    """Return an ``ImageDataGenerator`` configured for training augmentation."""
    cfg = AUGMENTATION_CONFIG
    return ImageDataGenerator(
        rescale=cfg["rescale"],
        rotation_range=cfg["rotation_range"],
        width_shift_range=cfg["width_shift_range"],
        height_shift_range=cfg["height_shift_range"],
        shear_range=cfg["shear_range"],
        zoom_range=cfg["zoom_range"],
        horizontal_flip=cfg["horizontal_flip"],
        vertical_flip=cfg["vertical_flip"],
        brightness_range=list(cfg["brightness_range"]),
        fill_mode=cfg["fill_mode"],
    )


def build_eval_generator() -> ImageDataGenerator:
    """Return an ``ImageDataGenerator`` that only rescales (for val/test)."""
    return ImageDataGenerator(rescale=AUGMENTATION_CONFIG["rescale"])
