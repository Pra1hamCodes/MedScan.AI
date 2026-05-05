"""VGG16 / VGG19 transfer learning models.

Uses ImageNet pre-trained weights with the standard classification head:
GlobalAveragePooling2D -> BatchNorm -> Dense(512) -> Dropout(0.5)
-> Dense(256) -> Dropout(0.3) -> Dense(num_classes, softmax).

The base model is returned alongside the full model so the two-phase
trainer can freeze/unfreeze it.
"""

from __future__ import annotations

from tensorflow.keras import Model, layers, models
from tensorflow.keras.applications import VGG16, VGG19


def _build_with_base(base_model, num_classes: int, name: str) -> Model:
    """Stack the shared classification head on top of ``base_model``."""
    base_model.trainable = False
    return models.Sequential(
        [
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.BatchNormalization(),
            layers.Dense(512, activation="relu"),
            layers.Dropout(0.5),
            layers.Dense(256, activation="relu"),
            layers.Dropout(0.3),
            layers.Dense(num_classes, activation="softmax"),
        ],
        name=name,
    )


def build_vgg16(num_classes: int, image_size: int = 224) -> tuple[Model, Model]:
    """Return a (model, base_model) pair using VGG16 + ImageNet weights."""
    base = VGG16(
        input_shape=(image_size, image_size, 3),
        include_top=False,
        weights="imagenet",
    )
    return _build_with_base(base, num_classes, "vgg16_transfer"), base


def build_vgg19(num_classes: int, image_size: int = 224) -> tuple[Model, Model]:
    """Return a (model, base_model) pair using VGG19 + ImageNet weights."""
    base = VGG19(
        input_shape=(image_size, image_size, 3),
        include_top=False,
        weights="imagenet",
    )
    return _build_with_base(base, num_classes, "vgg19_transfer"), base
