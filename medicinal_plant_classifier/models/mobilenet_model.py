"""MobileNetV2 transfer learning model."""

from __future__ import annotations

from tensorflow.keras import Model, layers, models
from tensorflow.keras.applications import MobileNetV2


def build_mobilenetv2(num_classes: int, image_size: int = 224) -> tuple[Model, Model]:
    """Return a (model, base_model) pair using MobileNetV2 + ImageNet weights."""
    base = MobileNetV2(
        input_shape=(image_size, image_size, 3),
        include_top=False,
        weights="imagenet",
    )
    base.trainable = False

    model = models.Sequential(
        [
            base,
            layers.GlobalAveragePooling2D(),
            layers.BatchNormalization(),
            layers.Dense(512, activation="relu"),
            layers.Dropout(0.5),
            layers.Dense(256, activation="relu"),
            layers.Dropout(0.3),
            layers.Dense(num_classes, activation="softmax"),
        ],
        name="mobilenetv2_transfer",
    )
    return model, base
