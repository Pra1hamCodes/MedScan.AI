"""Central configuration for the unified medicinal plant classifier.

Single source of truth for paths, image sizes, hyperparameters, augmentation
settings, and callback parameters used across data loading, model building,
training, and evaluation.
"""

from pathlib import Path


# ---------------------------------------------------------------------------
# Paths -- everything is local to this single folder
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_PATH = PROJECT_ROOT / "dataset"
TRAIN_DIR = DATASET_PATH / "train"
VAL_DIR = DATASET_PATH / "validation"
TEST_DIR = DATASET_PATH / "test"

SAVED_MODEL_PATH = PROJECT_ROOT / "saved_models"
LOG_PATH = PROJECT_ROOT / "logs"
OUTPUT_PATH = PROJECT_ROOT / "outputs"

# best_model.h5 is the pre-trained MobileNetV2 model from Project 2 --
# the ensemble registers it as the mobilenetv2_p2 entry.
BEST_MODEL_FILE = SAVED_MODEL_PATH / "best_model.h5"
TRAINING_HISTORY_FILE = SAVED_MODEL_PATH / "training_history.pkl"
TRAINING_LOG_FILE = LOG_PATH / "training.log"


# ---------------------------------------------------------------------------
# Image / data
# ---------------------------------------------------------------------------
IMAGE_SIZE = 224                # default; legacy CNN may use 128
LEGACY_IMAGE_SIZE = 128
BATCH_SIZE = 32
NUM_CLASSES = 29  # bundled dataset has 29 classes; runtime derives count from data anyway
RANDOM_SEED = 42

TRAIN_SPLIT = 0.80
VAL_SPLIT = 0.10
TEST_SPLIT = 0.10


# ---------------------------------------------------------------------------
# Model selection
# ---------------------------------------------------------------------------
SUPPORTED_MODELS = (
    "custom_cnn",
    "vgg16",
    "vgg19",
    "mobilenetv2",
    "efficientnetb0",
)
MODEL_CHOICE = "mobilenetv2"

TRANSFER_LEARNING_MODELS = ("vgg16", "vgg19", "mobilenetv2", "efficientnetb0")


# ---------------------------------------------------------------------------
# Training hyperparameters
# ---------------------------------------------------------------------------
PHASE1_EPOCHS = 30
PHASE2_EPOCHS = 100
PHASE1_LR = 1e-3
PHASE2_LR = 1e-4
FINE_TUNE_LAYERS = 30           # unfreeze last N layers in phase 2

EARLY_STOPPING_PATIENCE = 15
REDUCE_LR_FACTOR = 0.5
REDUCE_LR_PATIENCE = 5
MIN_LR = 1e-7


# ---------------------------------------------------------------------------
# Augmentation (superset of both projects)
# ---------------------------------------------------------------------------
AUGMENTATION_CONFIG = {
    "rescale": 1.0 / 255,
    "rotation_range": 40,
    "width_shift_range": 0.2,
    "height_shift_range": 0.2,
    "shear_range": 0.2,
    "zoom_range": 0.2,
    "horizontal_flip": True,
    "vertical_flip": True,
    "brightness_range": (0.8, 1.2),
    "fill_mode": "nearest",
}


def ensure_directories() -> None:
    """Create all output directories if they don't yet exist."""
    for path in (SAVED_MODEL_PATH, LOG_PATH, OUTPUT_PATH, DATASET_PATH):
        path.mkdir(parents=True, exist_ok=True)
