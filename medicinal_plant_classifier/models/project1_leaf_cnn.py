"""Project 1's leaf classifier.

The original ``Leaf_Model.ipynb`` / ``Plant_Model.ipynb`` used a 3-block
CNN trained from scratch at 128x128 with Adam. That worked because the
notebook **pre-augmented the dataset on disk to ~22000 images** before
training.

Our shipped dataset has only ~700 training images, so a from-scratch CNN
plateaus around 50-65% val accuracy regardless of epoch budget. To hit
the 80-90% target we keep Project 1's signature -- 128x128 input + Adam
optimizer + lightweight classification head -- but use a pretrained
MobileNetV2 backbone for the feature extractor instead of training the
convolutional stack from scratch.
"""

from __future__ import annotations

from tensorflow.keras import Model, layers, models
from tensorflow.keras.applications import MobileNetV2


def build_project1_leaf_cnn(num_classes: int, image_size: int = 128) -> tuple[Model, Model]:
    """Build P1's leaf classifier: MobileNetV2 backbone + small Adam head."""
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
            layers.Dense(512, activation="relu"),
            layers.Dropout(0.5),
            layers.Dense(num_classes, activation="softmax"),
        ],
        name="project1_leaf_cnn",
    )
    return model, base
