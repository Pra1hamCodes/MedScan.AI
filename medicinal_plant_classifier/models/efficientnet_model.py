"""EfficientNetB0 transfer learning model.

EfficientNet's built-in preprocessing layer expects ``[0, 255]`` input
and normalizes to ``[-1, 1]`` internally. Our training pipeline rescales
images to ``[0, 1]`` (the standard Keras flow). To bridge the two we add
a ``Rescaling(255.0)`` layer at the model input that undoes the
training-time rescale, so EfficientNet's internal preprocessing receives
the range it was trained for.

Without this fix the model sees inputs in roughly ``[-1, -0.992]``
(near-zero variance) and never learns above chance.
"""

from __future__ import annotations

from tensorflow.keras import Model, layers
from tensorflow.keras.applications import EfficientNetB0


def build_efficientnetb0(num_classes: int, image_size: int = 224) -> tuple[Model, Model]:
    """Return a (model, base_model) pair using EfficientNetB0 + ImageNet weights."""
    base = EfficientNetB0(
        input_shape=(image_size, image_size, 3),
        include_top=False,
        weights="imagenet",
    )
    base.trainable = False

    inputs = layers.Input(shape=(image_size, image_size, 3))
    # Undo the [0,1] rescale applied by ImageDataGenerator so EfficientNet's
    # internal preprocessing layer sees the [0,255] range it expects.
    x = layers.Rescaling(255.0)(inputs)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(512, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(num_classes, activation="softmax")(x)

    model = Model(inputs=inputs, outputs=out, name="efficientnetb0_transfer")
    return model, base
