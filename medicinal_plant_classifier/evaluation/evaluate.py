"""Test-set evaluation utilities.

Computes loss, accuracy, macro precision/recall/F1, the per-class
classification report, and the confusion matrix. Saves the confusion
matrix heatmap to ``outputs/confusion_matrix.png``.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from tensorflow.keras import Model

from config import OUTPUT_PATH
from logger_setup import get_logger


def evaluate_model(
    model: Model,
    test_gen,
    class_names: Iterable[str],
) -> dict[str, float | np.ndarray | str]:
    """Evaluate ``model`` on ``test_gen`` and return a metrics dict.

    Side effects: writes ``confusion_matrix.png`` to the outputs dir and
    logs the classification report.
    """
    logger = get_logger("evaluation.evaluate")

    if test_gen is None:
        logger.warning("No test generator provided; skipping evaluation.")
        return {"test_accuracy": float("nan"), "test_loss": float("nan")}

    test_loss, test_accuracy = model.evaluate(test_gen, verbose=1)

    predictions = model.predict(test_gen, verbose=1)
    predicted = np.argmax(predictions, axis=1)
    true = test_gen.classes
    labels = list(class_names)

    precision, recall, f1, _ = precision_recall_fscore_support(
        true, predicted, average="macro", zero_division=0
    )

    report = classification_report(
        true, predicted, target_names=labels, zero_division=0
    )
    logger.info("Classification report:\n%s", report)

    cm = confusion_matrix(true, predicted)
    _save_confusion_matrix(cm, labels)

    return {
        "test_loss": float(test_loss),
        "test_accuracy": float(test_accuracy),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
        "confusion_matrix": cm,
        "classification_report": report,
    }


def _save_confusion_matrix(cm: np.ndarray, labels: list[str]) -> None:
    """Render the confusion matrix as a seaborn heatmap and save to disk."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(12, 10))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
    )
    plt.title("Confusion Matrix")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(OUTPUT_PATH / "confusion_matrix.png", dpi=300, bbox_inches="tight")
    plt.close()
