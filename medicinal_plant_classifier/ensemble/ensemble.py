"""Ensemble: combine verdicts from every available trained model.

Each ensemble member runs **independently** on the input image at its own
expected resolution (128 or 224). Predictions are then combined using one
of three strategies:

* ``soft``     -- average of predicted probability vectors (default)
* ``weighted`` -- weighted average using each member's ``ensemble_weight``
* ``hard``     -- majority vote over each member's argmax class

Only models whose weights file is present on disk participate. The
shipped ``saved_models/best_model.h5`` (Project 2's MobileNetV2) is
always available, so the ensemble works out of the box even if no other
model has been trained yet.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Literal

import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array, load_img

from logger_setup import get_logger
from models.registry import ModelSpec, available_specs


CombineStrategy = Literal["soft", "weighted", "hard"]


@dataclass(frozen=True)
class MemberPrediction:
    """The verdict from one ensemble member."""

    model_key: str
    project: str
    image_size: int
    predicted_class: str
    confidence: float
    probabilities: np.ndarray


@dataclass(frozen=True)
class EnsemblePrediction:
    """Combined verdict plus the per-member predictions that produced it."""

    predicted_class: str
    confidence: float
    strategy: CombineStrategy
    members: list[MemberPrediction]
    probabilities: np.ndarray  # combined probability vector


def _preprocess(image_path: Path, image_size: int) -> np.ndarray:
    """Load + resize + scale a single image to the model's expected input."""
    img = load_img(str(image_path), target_size=(image_size, image_size))
    arr = img_to_array(img) / 255.0
    return np.expand_dims(arr, axis=0)


def _output_dim_for(spec: ModelSpec, live_num_classes: int) -> int:
    """Return the number of output classes the saved model was built with."""
    return len(spec.trained_class_names) if spec.trained_class_names else live_num_classes


def _rebuild_and_load(spec: ModelSpec, output_dim: int):
    """Rebuild ``spec``'s architecture and load weights from the .h5 file."""
    built = spec.builder(output_dim, spec.image_size)
    model = built[0] if isinstance(built, tuple) else built
    model.load_weights(str(spec.weights_path))
    return model


def load_member(spec: ModelSpec, live_num_classes: int):
    """Load a member's model, falling back to architecture-rebuild if needed.

    The first attempt is a plain ``load_model`` from the .h5 file. If that
    raises (e.g. a saved model serialized by a different Keras version that
    the installed Keras can't deserialize), we rebuild the architecture from
    the registry and load weights by layer name. Specs flagged
    ``weights_only=True`` skip the load_model attempt entirely, since their
    .h5 is known to be incompatible.

    If ``spec.trained_class_names`` is set, the rebuild uses *that* count
    so the loaded weights line up with the saved model's final layer.
    """
    output_dim = _output_dim_for(spec, live_num_classes)
    if spec.weights_only:
        return _rebuild_and_load(spec, output_dim)
    try:
        return load_model(str(spec.weights_path), compile=False)
    except Exception as exc:
        logger = get_logger("ensemble")
        logger.warning(
            "load_model failed for %s (%s). Rebuilding at %d outputs and loading weights only.",
            spec.key, exc.__class__.__name__, output_dim,
        )
        return _rebuild_and_load(spec, output_dim)


def _align_probs(spec: ModelSpec, raw_probs: np.ndarray, live_class_names: list[str]) -> np.ndarray:
    """Re-map ``raw_probs`` from ``spec.trained_class_names`` ordering to live ordering.

    For each live class, look up its index in the trained class list and
    pull that probability. Classes the model wasn't trained on get 0.
    The result is renormalized to sum to 1.0 so it remains a valid
    probability vector.
    """
    if spec.trained_class_names is None:
        return raw_probs

    name_to_idx = {n: i for i, n in enumerate(spec.trained_class_names)}
    aligned = np.zeros(len(live_class_names), dtype=raw_probs.dtype)
    for i, name in enumerate(live_class_names):
        if name in name_to_idx:
            aligned[i] = raw_probs[name_to_idx[name]]
    total = aligned.sum()
    if total > 1e-12:
        aligned /= total
    return aligned


def _run_member(spec: ModelSpec, image_path: Path, class_names: list[str]) -> MemberPrediction:
    """Load ``spec``'s weights, predict ``image_path``, return the verdict."""
    logger = get_logger("ensemble")
    logger.info("Running %-28s (project=%s, size=%d)", spec.key, spec.project, spec.image_size)

    model = load_member(spec, len(class_names))
    batch = _preprocess(image_path, spec.image_size)
    raw_probs = model.predict(batch, verbose=0)[0]
    probs = _align_probs(spec, raw_probs, class_names)

    if probs.shape[0] != len(class_names):
        raise ValueError(
            f"{spec.key}: aligned output dim {probs.shape[0]} != "
            f"len(class_names) {len(class_names)}"
        )

    idx = int(np.argmax(probs))
    return MemberPrediction(
        model_key=spec.key,
        project=spec.project,
        image_size=spec.image_size,
        predicted_class=class_names[idx],
        confidence=float(probs[idx]),
        probabilities=probs,
    )


def _combine(
    members: list[MemberPrediction],
    weights_by_key: dict[str, float],
    class_names: list[str],
    strategy: CombineStrategy,
) -> tuple[str, float, np.ndarray]:
    """Apply ``strategy`` to ``members``; return (class, confidence, vector)."""
    num_classes = len(class_names)
    if not members:
        return "", 0.0, np.zeros(num_classes)

    if strategy == "hard":
        votes = np.zeros(num_classes, dtype=int)
        for m in members:
            votes[class_names.index(m.predicted_class)] += 1
        idx = int(np.argmax(votes))
        confidence = float(votes[idx]) / float(len(members))
        # Build a normalized "vote distribution" vector for transparency.
        vec = votes.astype(float) / float(len(members))
        return class_names[idx], confidence, vec

    if strategy == "weighted":
        accum = np.zeros(num_classes, dtype=float)
        total_weight = 0.0
        for m in members:
            w = weights_by_key.get(m.model_key, 1.0)
            accum += w * m.probabilities
            total_weight += w
        accum /= max(total_weight, 1e-12)
    else:  # "soft"
        accum = np.mean([m.probabilities for m in members], axis=0)

    idx = int(np.argmax(accum))
    return class_names[idx], float(accum[idx]), accum


def ensemble_predict(
    image_path: Path,
    class_names: list[str],
    specs: Iterable[ModelSpec] | None = None,
    strategy: CombineStrategy = "soft",
) -> EnsemblePrediction:
    """Run every available model on ``image_path`` and combine the verdicts.

    Parameters
    ----------
    image_path:
        Path to the input image.
    class_names:
        Class names in the same order Keras's ``flow_from_directory`` uses
        (alphabetical -- see ``inference.predict.get_class_names``).
    specs:
        Iterable of specs to use. Defaults to ``available_specs()``
        (every registered model whose weights file currently exists).
    strategy:
        How to combine member predictions.
    """
    logger = get_logger("ensemble")

    specs_list = list(specs) if specs is not None else available_specs()
    if not specs_list:
        raise RuntimeError(
            "No ensemble members available. Train at least one model "
            "(see main.py train) or place a weights file in saved_models/."
        )

    members: list[MemberPrediction] = []
    for spec in specs_list:
        try:
            members.append(_run_member(spec, image_path, class_names))
        except Exception as exc:  # log + skip, don't kill the whole ensemble
            logger.error("Skipping %s: %s", spec.key, exc)

    if not members:
        raise RuntimeError("All ensemble members failed; see logs above.")

    weights = {s.key: s.ensemble_weight for s in specs_list}
    klass, conf, vec = _combine(members, weights, class_names, strategy)

    return EnsemblePrediction(
        predicted_class=klass,
        confidence=conf,
        strategy=strategy,
        members=members,
        probabilities=vec,
    )


def ensemble_predict_batch(
    generator,
    class_names: list[str],
    specs: Iterable[ModelSpec] | None = None,
    strategy: CombineStrategy = "soft",
    return_member_predictions: bool = False,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Run the ensemble across a Keras DirectoryIterator.

    Returns ``(true_labels, predicted_labels)`` as 1-D int arrays. When
    ``return_member_predictions`` is True, also returns a third element:
    a ``{spec.key: predicted_label_indices}`` dict so callers can compute
    per-member metrics without re-running inference.

    Each model resizes the original PIL images itself (Keras handles
    target_size per generator), so for a batch evaluation we open one
    generator per spec and align predictions by file index. The generator
    passed in is used only for ground-truth labels and the file ordering;
    every member is evaluated against its own resized version of the
    same files.
    """
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    logger = get_logger("ensemble.batch")
    specs_list = list(specs) if specs is not None else available_specs()
    if not specs_list:
        raise RuntimeError("No ensemble members available.")

    true_labels = generator.classes
    file_paths = [Path(p) for p in generator.filepaths]

    # Build per-spec predictions, indexed by sample.
    member_probs: list[tuple[ModelSpec, np.ndarray]] = []
    for spec in specs_list:
        logger.info("Predicting %d samples with %s", len(file_paths), spec.key)
        model = load_member(spec, len(class_names))
        gen = ImageDataGenerator(rescale=1.0 / 255).flow_from_directory(
            str(Path(generator.directory)),
            target_size=(spec.image_size, spec.image_size),
            batch_size=generator.batch_size,
            class_mode="categorical",
            shuffle=False,
            classes=class_names,
        )
        raw = model.predict(gen, verbose=0)
        if spec.trained_class_names is None:
            probs = raw
        else:
            probs = np.stack([_align_probs(spec, row, class_names) for row in raw])
        member_probs.append((spec, probs))

    # Combine
    if strategy == "hard":
        votes = np.zeros((len(file_paths), len(class_names)), dtype=int)
        for _spec, probs in member_probs:
            picks = np.argmax(probs, axis=1)
            for i, cls in enumerate(picks):
                votes[i, cls] += 1
        predicted = np.argmax(votes, axis=1)
    elif strategy == "weighted":
        accum = np.zeros((len(file_paths), len(class_names)), dtype=float)
        total = 0.0
        for spec, probs in member_probs:
            accum += spec.ensemble_weight * probs
            total += spec.ensemble_weight
        accum /= max(total, 1e-12)
        predicted = np.argmax(accum, axis=1)
    else:  # soft
        accum = np.mean([probs for _spec, probs in member_probs], axis=0)
        predicted = np.argmax(accum, axis=1)

    if return_member_predictions:
        per_member = {
            spec.key: np.argmax(probs, axis=1).astype(int)
            for spec, probs in member_probs
        }
        return np.asarray(true_labels), predicted.astype(int), per_member
    return np.asarray(true_labels), predicted.astype(int)
