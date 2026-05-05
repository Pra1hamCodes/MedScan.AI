"""Project 2's L2-regularized MobileNetV2 variant.

Reproduces the model from ``data_agumentation.py``: MobileNetV2 base +
GlobalAveragePooling -> Dropout(0.5) -> Dense(128, L2=1e-3) -> Dropout(0.5)
-> softmax, trained at 128x128 (not 224). Distinct from
``mobilenet_model.py`` which uses a larger Dense head at 224x224.
"""

from __future__ import annotations

from tensorflow.keras import Model, regularizers
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model as FunctionalModel


def build_project2_mobilenet_l2(
    num_classes: int,
    image_size: int = 128,
    l2_lambda: float = 1e-3,
) -> tuple[Model, Model]:
    """Return a (model, base_model) pair using the L2-regularized variant."""
    base = MobileNetV2(
        input_shape=(image_size, image_size, 3),
        include_top=False,
        weights="imagenet",
    )
    base.trainable = False

    x = base.output
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.5)(x)
    x = Dense(
        128,
        activation="relu",
        kernel_regularizer=regularizers.l2(l2_lambda),
    )(x)
    x = Dropout(0.5)(x)
    out = Dense(num_classes, activation="softmax")(x)

    model = FunctionalModel(inputs=base.input, outputs=out, name="project2_mobilenet_l2")
    return model, base
