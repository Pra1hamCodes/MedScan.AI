"""Single-image inference with the pre-trained model.

Loads ``saved_models/best_model.h5`` (the model copied from Project 2),
infers the class names from the existing dataset's training folder, and
predicts the species of a single image.

Usage::

    python inference/predict.py path/to/leaf.jpg
    python inference/predict.py leaf.jpg --top-k 3
    python inference/predict.py leaf.jpg --model saved_models/best_model.h5
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Make subpackages importable when run as a script
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array, load_img

from config import (
    BEST_MODEL_FILE,
    IMAGE_SIZE,
    TRAIN_DIR,
)
from logger_setup import get_logger


def get_class_names(train_dir: Path) -> list[str]:
    """Return sorted class names from the training-folder layout.

    Keras's ``flow_from_directory`` assigns class indices in alphabetical
    order, so we reproduce that here without instantiating a generator.
    """
    if not train_dir.exists():
        raise FileNotFoundError(f"Training directory not found: {train_dir}")
    return sorted(p.name for p in train_dir.iterdir() if p.is_dir())


def preprocess(image_path: Path, image_size: int) -> np.ndarray:
    """Load an image, resize it, and return a batched float32 tensor."""
    img = load_img(str(image_path), target_size=(image_size, image_size))
    arr = img_to_array(img) / 255.0
    return np.expand_dims(arr, axis=0)


def predict_image(
    image_path: Path,
    model_path: Path = BEST_MODEL_FILE,
    image_size: int = IMAGE_SIZE,
    top_k: int = 1,
    train_dir: Path = TRAIN_DIR,
) -> list[tuple[str, float]]:
    """Predict the top-k classes for ``image_path``.

    Returns a list of ``(class_name, probability)`` tuples sorted by
    descending probability.
    """
    logger = get_logger("inference.predict")

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    class_names = get_class_names(train_dir)
    logger.info("Loaded %d class names from %s", len(class_names), train_dir)

    model = load_model(str(model_path))
    batch = preprocess(image_path, image_size)
    probs = model.predict(batch, verbose=0)[0]

    if top_k > len(class_names):
        top_k = len(class_names)
    top_idx = np.argsort(probs)[::-1][:top_k]
    return [(class_names[i], float(probs[i])) for i in top_idx]


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for single-image inference."""
    parser = argparse.ArgumentParser(description="Predict species for a single leaf image.")
    parser.add_argument("image", type=Path, help="Path to the input image.")
    parser.add_argument(
        "--model",
        type=Path,
        default=BEST_MODEL_FILE,
        help="Path to .h5 model (default: pre-trained best_model.h5).",
    )
    parser.add_argument("--image-size", type=int, default=IMAGE_SIZE)
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument(
        "--train-dir",
        type=Path,
        default=TRAIN_DIR,
        help="Directory used to derive class names (default: configured TRAIN_DIR).",
    )
    return parser.parse_args()


def main() -> int:
    """CLI entrypoint: print top-k predictions for the given image."""
    args = parse_args()
    logger = get_logger("inference.predict")

    try:
        predictions = predict_image(
            image_path=args.image,
            model_path=args.model,
            image_size=args.image_size,
            top_k=args.top_k,
            train_dir=args.train_dir,
        )
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        return 1

    logger.info("Predictions for %s:", args.image)
    for name, prob in predictions:
        logger.info("  %-30s  %.4f", name, prob)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
