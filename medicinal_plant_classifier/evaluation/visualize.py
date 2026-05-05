"""Training-history visualizations.

Produces:

* ``phase_<n>.png`` - per-phase accuracy curve
* ``training_history.png`` - combined accuracy + loss curves
* ``phase_comparison.png`` - phase 1 vs phase 2 best accuracies
* ``final_accuracy_comparison.png`` - train vs validation vs test bars
"""

from __future__ import annotations

from typing import Optional

import matplotlib.pyplot as plt
from tensorflow.keras.callbacks import History

from config import OUTPUT_PATH


def _ensure_outputs() -> None:
    """Make sure the outputs directory exists."""
    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)


def plot_phase_accuracy(history: History, name: str) -> None:
    """Plot training/validation accuracy for a single phase."""
    _ensure_outputs()
    train_acc = history.history.get("accuracy", [])
    val_acc = history.history.get("val_accuracy", [])
    if not train_acc:
        return

    epochs = range(1, len(train_acc) + 1)
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_acc, "b-", label="Training Accuracy", linewidth=2)
    if val_acc:
        plt.plot(epochs, val_acc, "r-", label="Validation Accuracy", linewidth=2)
    plt.title(f"Accuracy - {name}")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_PATH / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close()


def plot_combined_history(
    history1: History,
    history2: Optional[History],
) -> None:
    """Combined accuracy + loss curves with a phase-2 separator line."""
    _ensure_outputs()

    h1 = history1.history
    acc = list(h1.get("accuracy", []))
    val_acc = list(h1.get("val_accuracy", []))
    loss = list(h1.get("loss", []))
    val_loss = list(h1.get("val_loss", []))
    phase_split = len(acc)

    if history2 is not None:
        h2 = history2.history
        acc += list(h2.get("accuracy", []))
        val_acc += list(h2.get("val_accuracy", []))
        loss += list(h2.get("loss", []))
        val_loss += list(h2.get("val_loss", []))

    epochs = range(1, len(acc) + 1)

    plt.figure(figsize=(14, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, acc, label="Training Accuracy")
    if val_acc:
        plt.plot(epochs, val_acc, label="Validation Accuracy")
    if history2 is not None:
        plt.axvline(x=phase_split, color="g", linestyle="--", label="Fine-tuning starts")
    plt.title("Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.plot(epochs, loss, label="Training Loss")
    if val_loss:
        plt.plot(epochs, val_loss, label="Validation Loss")
    if history2 is not None:
        plt.axvline(x=phase_split, color="g", linestyle="--", label="Fine-tuning starts")
    plt.title("Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend(loc="upper right")
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUTPUT_PATH / "training_history.png", dpi=300, bbox_inches="tight")
    plt.close()

    _plot_phase_comparison(history1, history2)


def _plot_phase_comparison(history1: History, history2: Optional[History]) -> None:
    """Bar chart comparing best validation accuracy per phase."""
    if history2 is None:
        return

    best1 = max(history1.history.get("val_accuracy", [0.0]) or [0.0])
    best2 = max(history2.history.get("val_accuracy", [0.0]) or [0.0])

    plt.figure(figsize=(7, 5))
    bars = plt.bar(
        ["Phase 1\n(Frozen)", "Phase 2\n(Fine-tune)"],
        [best1, best2],
        color=["steelblue", "indianred"],
        edgecolor="black",
        alpha=0.8,
    )
    for bar, value in zip(bars, [best1, best2]):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.005,
            f"{value:.4f}",
            ha="center",
            fontweight="bold",
        )
    plt.ylim(0, 1.0)
    plt.title("Best Validation Accuracy by Phase")
    plt.ylabel("Validation Accuracy")
    plt.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(OUTPUT_PATH / "phase_comparison.png", dpi=300, bbox_inches="tight")
    plt.close()


def plot_final_accuracy_bar(
    history1: History,
    history2: Optional[History],
    test_accuracy: float,
) -> None:
    """Bar chart: best train accuracy vs best val accuracy vs test accuracy."""
    _ensure_outputs()

    train_acc = list(history1.history.get("accuracy", []))
    val_acc = list(history1.history.get("val_accuracy", []))
    if history2 is not None:
        train_acc += list(history2.history.get("accuracy", []))
        val_acc += list(history2.history.get("val_accuracy", []))

    values = [
        max(train_acc) if train_acc else 0.0,
        max(val_acc) if val_acc else 0.0,
        test_accuracy,
    ]
    labels = ["Training", "Validation", "Test"]

    plt.figure(figsize=(8, 6))
    bars = plt.bar(labels, values, color=["steelblue", "darkorange", "seagreen"], alpha=0.85, edgecolor="black")
    for bar, value in zip(bars, values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01,
            f"{value:.4f}",
            ha="center",
            fontweight="bold",
        )
    plt.title("Final Model Accuracy Comparison")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1.0)
    plt.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(OUTPUT_PATH / "final_accuracy_comparison.png", dpi=300, bbox_inches="tight")
    plt.close()
