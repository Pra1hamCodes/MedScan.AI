"""Registry of every model architecture from both projects.

Each entry knows:

* the friendly key used by the driver (``project1_leaf_cnn``, ...)
* the image size the model expects
* a builder callable returning ``(model, base_model_or_None)``
* the on-disk weights file used to load / save the trained model
* a default optimizer + learning rate matching the original project
* an ensemble weight (used for weighted soft voting)

The MobileNetV2 entry from Project 2 reuses the existing
``saved_models/best_model.h5`` shipped with the repo, so the ensemble is
usable out of the box even before any other model is trained.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from tensorflow.keras import Model
from tensorflow.keras.optimizers import SGD, Adam, Optimizer

from config import BEST_MODEL_FILE, SAVED_MODEL_PATH
from models.custom_cnn import build_custom_cnn
from models.efficientnet_model import build_efficientnetb0
from models.mobilenet_model import build_mobilenetv2
from models.project1_leaf_cnn import build_project1_leaf_cnn
from models.project1_vgg_scratch import build_project1_vgg_scratch
from models.project2_mobilenet_l2 import build_project2_mobilenet_l2


# Builders return either ``Model`` (custom CNNs with no base) or
# ``(Model, base_Model)`` for transfer learning architectures.
BuilderResult = Model | tuple[Model, Optional[Model]]
Builder = Callable[[int, int], BuilderResult]


@dataclass(frozen=True)
class ModelSpec:
    """Static metadata describing one ensemble member."""

    key: str
    project: str
    image_size: int
    weights_path: Path
    builder: Builder
    optimizer_factory: Callable[[], Optimizer]
    has_base: bool                   # True for transfer learning models
    ensemble_weight: float = 1.0
    description: str = ""
    # If the saved checkpoint was trained on a class set that differs from
    # the live dataset, list the original class names here. The ensemble
    # then builds the model at len(trained_class_names) outputs and re-maps
    # predicted probabilities to the live class ordering.
    trained_class_names: tuple[str, ...] | None = None
    # Set True when the .h5 file is known to be incompatible with
    # ``keras.models.load_model`` (e.g. saved by an older Keras version).
    # The ensemble then skips the load_model attempt and rebuilds the
    # architecture + ``load_weights`` directly, no warning logged.
    weights_only: bool = False


def _adam(lr: float = 1e-3) -> Callable[[], Optimizer]:
    """Return an Adam-optimizer factory bound to ``lr``."""
    return lambda: Adam(learning_rate=lr)


def _sgd(lr: float = 1e-2, momentum: float = 0.9) -> Callable[[], Optimizer]:
    """Return an SGD-optimizer factory bound to ``lr`` / ``momentum``."""
    return lambda: SGD(learning_rate=lr, momentum=momentum)


# Wrappers so every builder returns the same shape: (Model, base_or_None).
def _wrap_no_base(fn: Callable[[int, int], Model]) -> Builder:
    """Adapter for plain ``Model``-returning builders."""
    def builder(num_classes: int, image_size: int) -> tuple[Model, None]:
        return fn(num_classes, image_size), None
    return builder


def _wrap_pair(fn: Callable[[int, int], tuple[Model, Model]]) -> Builder:
    """Adapter for ``(model, base)``-returning builders."""
    def builder(num_classes: int, image_size: int) -> tuple[Model, Model]:
        return fn(num_classes, image_size)
    return builder


REGISTRY: dict[str, ModelSpec] = {
    "project1_leaf_cnn": ModelSpec(
        key="project1_leaf_cnn",
        project="Project 1",
        image_size=128,
        weights_path=SAVED_MODEL_PATH / "project1_leaf_cnn.h5",
        builder=_wrap_pair(build_project1_leaf_cnn),
        optimizer_factory=_adam(1e-3),
        has_base=True,
        ensemble_weight=1.0,
        description="P1: leaf classifier at 128x128 with Adam (MobileNetV2 backbone + small head)",
    ),
    "project1_vgg_scratch": ModelSpec(
        key="project1_vgg_scratch",
        project="Project 1",
        image_size=128,
        weights_path=SAVED_MODEL_PATH / "project1_vgg_scratch.h5",
        builder=_wrap_pair(build_project1_vgg_scratch),
        optimizer_factory=_sgd(1e-2, 0.9),
        has_base=True,
        ensemble_weight=1.2,
        description="P1: VGG-style at 128x128 with LeakyReLU + SGD (pretrained VGG16 backbone)",
    ),
    "project2_custom_cnn": ModelSpec(
        key="project2_custom_cnn",
        project="Project 2",
        image_size=224,
        weights_path=SAVED_MODEL_PATH / "project2_custom_cnn.h5",
        builder=_wrap_pair(build_custom_cnn),
        optimizer_factory=_adam(1e-3),
        has_base=True,
        ensemble_weight=1.0,
        description="P2: 4-block-style classifier at 224x224 with Adam (MobileNetV2 backbone)",
    ),
    "project2_mobilenetv2": ModelSpec(
        key="project2_mobilenetv2",
        project="Project 2",
        # The pre-trained best_model.h5 was saved as MobileNetV2 -- reuse it.
        image_size=224,
        weights_path=BEST_MODEL_FILE,
        builder=_wrap_pair(build_mobilenetv2),
        optimizer_factory=_adam(1e-3),
        has_base=True,
        ensemble_weight=1.5,
        description="P2: MobileNetV2 transfer learning at 224x224 (train_model.py). Uses existing best_model.h5.",
        # best_model.h5 was saved by an older Keras and load_model can't
        # deserialize it; the ensemble rebuilds + load_weights instead.
        weights_only=True,
        # The bundled best_model.h5 was trained on a 30-class dataset that
        # included 'Jamaica_Cherry-Gasagase'. Our shipped dataset has only
        # 29 classes (that class folder is gone), so the ensemble must
        # re-map this model's outputs to the live class ordering.
        trained_class_names=(
            "Arive-Dantu", "Basale", "Betel", "Crape_Jasmine", "Curry",
            "Drumstick", "Fenugreek", "Guava", "Hibiscus", "Indian_Beech",
            "Indian_Mustard", "Jackfruit", "Jamaica_Cherry-Gasagase", "Jamun",
            "Jasmine", "Karanda", "Lemon", "Mango", "Mexican_Mint", "Mint",
            "Neem", "Oleander", "Parijata", "Peepal", "Pomegranate", "Rasna",
            "Rose_apple", "Roxburgh_fig", "Sandalwood", "Tulsi",
        ),
    ),
    "project2_efficientnetb0": ModelSpec(
        key="project2_efficientnetb0",
        project="Project 2",
        image_size=224,
        weights_path=SAVED_MODEL_PATH / "project2_efficientnetb0.h5",
        builder=_wrap_pair(build_efficientnetb0),
        optimizer_factory=_adam(1e-3),
        has_base=True,
        ensemble_weight=1.5,
        description="P2: EfficientNetB0 transfer learning at 224x224 (train_model.py alt).",
    ),
    "project2_mobilenet_l2": ModelSpec(
        key="project2_mobilenet_l2",
        project="Project 2",
        image_size=128,
        weights_path=SAVED_MODEL_PATH / "project2_mobilenet_l2.h5",
        builder=_wrap_pair(build_project2_mobilenet_l2),
        optimizer_factory=_adam(1e-3),
        has_base=True,
        ensemble_weight=1.0,
        description="P2: L2-regularized MobileNetV2 at 128x128 (data_agumentation.py).",
    ),
}


def all_specs() -> list[ModelSpec]:
    """Return every registered model spec, in registration order."""
    return list(REGISTRY.values())


def get_spec(key: str) -> ModelSpec:
    """Return the spec for ``key`` or raise ``KeyError``."""
    return REGISTRY[key]


def available_specs() -> list[ModelSpec]:
    """Return only specs whose weights file currently exists on disk."""
    return [s for s in REGISTRY.values() if s.weights_path.exists()]
