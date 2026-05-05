"""Train every registered model individually.

Iterates the model registry and trains each architecture in turn, saving
the best checkpoint to its registered ``weights_path`` so the ensemble
can pick it up automatically.

* Custom CNNs (Project 1 simple CNN, P1 VGG-scratch, P2 4-block CNN) are
  trained in a single phase with their original optimizer (Adam or SGD).
* Transfer-learning models (MobileNetV2, EfficientNetB0, MobileNetV2-L2)
  use the two-phase strategy: frozen base then fine-tune the last 30
  layers at a 10x lower learning rate.

Usage::

    python -m training.train_all
    python -m training.train_all --only project1_leaf_cnn project2_custom_cnn
    python -m training.train_all --skip project2_efficientnetb0
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Make the project root importable when run as a script.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
)

from config import (
    BATCH_SIZE,
    EARLY_STOPPING_PATIENCE,
    FINE_TUNE_LAYERS,
    MIN_LR,
    PHASE1_EPOCHS,
    PHASE1_LR,
    PHASE2_EPOCHS,
    PHASE2_LR,
    REDUCE_LR_FACTOR,
    REDUCE_LR_PATIENCE,
    SAVED_MODEL_PATH,
    TEST_DIR,
    TRAIN_DIR,
    VAL_DIR,
    ensure_directories,
)
from data.augmentation import build_eval_generator, build_train_generator
from logger_setup import get_logger
from models.registry import REGISTRY, ModelSpec, all_specs


def _generators_for(image_size: int, batch_size: int):
    """Build train/val generators sized for ``image_size`` from the splits."""
    train = build_train_generator().flow_from_directory(
        str(TRAIN_DIR),
        target_size=(image_size, image_size),
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=True,
    )
    val = build_eval_generator().flow_from_directory(
        str(VAL_DIR),
        target_size=(image_size, image_size),
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=False,
    )
    return train, val


def _callbacks_for(spec: ModelSpec) -> list:
    """Standard callback set, with checkpoint pointed at this spec's path."""
    return [
        ModelCheckpoint(
            filepath=str(spec.weights_path),
            monitor="val_accuracy",
            save_best_only=True,
            mode="max",
            verbose=1,
        ),
        EarlyStopping(
            monitor="val_accuracy",
            patience=EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=REDUCE_LR_FACTOR,
            patience=REDUCE_LR_PATIENCE,
            min_lr=MIN_LR,
            verbose=1,
        ),
    ]


def _class_weights(generator) -> dict[int, float]:
    """Per-class weights for handling imbalanced training data."""
    weights = compute_class_weight(
        class_weight="balanced",
        classes=np.unique(generator.classes),
        y=generator.classes,
    )
    return dict(enumerate(weights))


def train_spec(
    spec: ModelSpec,
    *,
    phase1_epochs: int = PHASE1_EPOCHS,
    phase2_epochs: int = PHASE2_EPOCHS,
    batch_size: int = BATCH_SIZE,
    use_class_weights: bool = True,
) -> None:
    """Train a single registered model and save its best checkpoint."""
    logger = get_logger(f"train.{spec.key}")
    logger.info("=" * 70)
    logger.info("TRAINING %s  (%s)", spec.key, spec.description)
    logger.info("=" * 70)

    train_gen, val_gen = _generators_for(spec.image_size, batch_size)
    num_classes = len(train_gen.class_indices)

    built = spec.builder(num_classes, spec.image_size)
    if isinstance(built, tuple):
        model, base_model = built
    else:
        model, base_model = built, None

    callbacks = _callbacks_for(spec)
    cls_w = _class_weights(train_gen) if use_class_weights else None

    # Phase 1 -- always run.
    logger.info("Phase 1: optimizer=%s", spec.optimizer_factory().__class__.__name__)
    model.compile(
        optimizer=spec.optimizer_factory(),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    h1 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=phase1_epochs,
        callbacks=callbacks,
        class_weight=cls_w,
        verbose=1,
    )

    # Phase 2 -- only for transfer learning.
    if base_model is not None and phase2_epochs > 0:
        logger.info("Phase 2: unfreezing last %d layers, lr=%g", FINE_TUNE_LAYERS, PHASE2_LR)
        base_model.trainable = True
        for layer in base_model.layers[:-FINE_TUNE_LAYERS]:
            layer.trainable = False

        from tensorflow.keras.optimizers import Adam
        model.compile(
            optimizer=Adam(learning_rate=PHASE2_LR),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )

        initial_epoch = len(h1.history["accuracy"])
        model.fit(
            train_gen,
            validation_data=val_gen,
            epochs=initial_epoch + phase2_epochs,
            initial_epoch=initial_epoch,
            callbacks=callbacks,
            class_weight=cls_w,
            verbose=1,
        )

    logger.info("Saved best checkpoint to %s", spec.weights_path)


def parse_args() -> argparse.Namespace:
    """CLI for training one, several, or all registered models."""
    parser = argparse.ArgumentParser(description="Train every registered model individually.")
    parser.add_argument(
        "--only",
        nargs="*",
        choices=list(REGISTRY.keys()),
        help="Train only these model keys (default: all).",
    )
    parser.add_argument(
        "--skip",
        nargs="*",
        choices=list(REGISTRY.keys()),
        default=[],
        help="Skip these model keys.",
    )
    parser.add_argument("--phase1-epochs", type=int, default=PHASE1_EPOCHS)
    parser.add_argument("--phase2-epochs", type=int, default=PHASE2_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--no-class-weights", action="store_true")
    parser.add_argument(
        "--keep-existing",
        action="store_true",
        help="Skip models whose weights file already exists.",
    )
    return parser.parse_args()


def main() -> int:
    """Train every selected model and report progress."""
    args = parse_args()
    ensure_directories()
    SAVED_MODEL_PATH.mkdir(parents=True, exist_ok=True)
    logger = get_logger("train_all")

    specs = all_specs()
    if args.only:
        specs = [s for s in specs if s.key in args.only]
    if args.skip:
        specs = [s for s in specs if s.key not in args.skip]

    logger.info("Will train %d model(s):", len(specs))
    for s in specs:
        logger.info("  - %s (%s, size=%d)", s.key, s.project, s.image_size)

    for spec in specs:
        if args.keep_existing and spec.weights_path.exists():
            logger.info("Skipping %s -- weights already exist at %s", spec.key, spec.weights_path)
            continue
        train_spec(
            spec,
            phase1_epochs=args.phase1_epochs,
            phase2_epochs=args.phase2_epochs,
            batch_size=args.batch_size,
            use_class_weights=not args.no_class_weights,
        )

    logger.info("All requested models trained.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
