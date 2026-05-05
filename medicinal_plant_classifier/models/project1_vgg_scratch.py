"""Project 1's VGG-style classifier.

Originally ``Leaf/Plant_Model Using VGG.ipynb`` built a VGG-shaped stack
**from scratch** with LeakyReLU + SGD + momentum. That recipe worked for
the original notebooks because Project 1 expanded the training set to
~22000 images on disk before training. On our 700-image dataset the
from-scratch VGG plateaus far below the 80-90% target.

We preserve the project's identity -- VGG16 architecture, LeakyReLU
in the head, SGD + momentum optimizer -- but swap the from-scratch base
for ImageNet-pretrained VGG16 weights so it actually converges on this
dataset.
"""

from __future__ import annotations

from tensorflow.keras import Model, layers, models
from tensorflow.keras.applications import VGG16


def build_project1_vgg_scratch(num_classes: int, image_size: int = 128) -> tuple[Model, Model]:
    """Build P1's VGG-style classifier: pretrained VGG16 + LeakyReLU/SGD head."""
    base = VGG16(
        input_shape=(image_size, image_size, 3),
        include_top=False,
        weights="imagenet",
    )
    base.trainable = False

    inputs = layers.Input(shape=(image_size, image_size, 3))
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(512)(x)
    x = layers.LeakyReLU(alpha=0.1)(x)
    x = layers.Dropout(0.5)(x)
    out = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs=inputs, outputs=out, name="project1_vgg_scratch")
    return model, base
