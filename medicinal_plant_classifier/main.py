"""Driver for the unified medicinal plant classifier.

A single CLI that runs everything: training, ensemble inference,
ensemble evaluation, and registry inspection.

Subcommands
-----------

* ``info`` -- list every registered model and whether its weights exist.
* ``train`` -- train every model individually (or a subset via ``--only``).
* ``predict <image>`` -- run **all available models individually** on an
  image and combine their verdicts into a single ensemble prediction.
* ``evaluate`` -- run all available models on the test set and report
  the ensemble accuracy + classification report + confusion matrix.

Examples
--------

::

    python main.py info
    python main.py predict dataset/test/Tulsi/T-S-001.jpg --top-k 3
    python main.py predict leaf.jpg --strategy weighted
    python main.py evaluate
    python main.py train --only project1_leaf_cnn project1_vgg_scratch
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Make the project importable when run as a script.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import TRAIN_DIR, ensure_directories
from logger_setup import get_logger


# --------------------------------------------------------------------------
# info
# --------------------------------------------------------------------------
def cmd_info(_args: argparse.Namespace) -> int:
    """Print every registered model's status (weights present or not)."""
    from models.registry import all_specs

    logger = get_logger("main.info")
    specs = all_specs()

    logger.info("=" * 80)
    logger.info("REGISTERED MODELS  (%d total)", len(specs))
    logger.info("=" * 80)
    logger.info(
        "%-26s %-12s %-6s %-10s %s",
        "key", "project", "size", "weights?", "description",
    )
    logger.info("-" * 80)
    available = 0
    for s in specs:
        present = s.weights_path.exists()
        if present:
            available += 1
        logger.info(
            "%-26s %-12s %-6d %-10s %s",
            s.key, s.project, s.image_size,
            "YES" if present else "no",
            s.description,
        )
    logger.info("-" * 80)
    logger.info("Available ensemble members: %d / %d", available, len(specs))
    return 0


# --------------------------------------------------------------------------
# train
# --------------------------------------------------------------------------
def cmd_train(args: argparse.Namespace) -> int:
    """Forward to ``training.train_all`` so we don't duplicate training code."""
    sys.argv = ["train_all"]
    if args.only:
        sys.argv += ["--only", *args.only]
    if args.skip:
        sys.argv += ["--skip", *args.skip]
    if args.keep_existing:
        sys.argv += ["--keep-existing"]
    sys.argv += ["--phase1-epochs", str(args.phase1_epochs)]
    sys.argv += ["--phase2-epochs", str(args.phase2_epochs)]

    from training.train_all import main as train_main
    return train_main()


# --------------------------------------------------------------------------
# predict
# --------------------------------------------------------------------------
def _class_names() -> list[str]:
    """Class names from the on-disk train folder, alphabetical."""
    if not TRAIN_DIR.exists():
        raise FileNotFoundError(f"TRAIN_DIR not found: {TRAIN_DIR}")
    return sorted(p.name for p in TRAIN_DIR.iterdir() if p.is_dir())


def cmd_predict(args: argparse.Namespace) -> int:
    """Run all available models on one image and combine their verdicts."""
    import numpy as np

    from ensemble.ensemble import ensemble_predict
    from models.registry import available_specs

    logger = get_logger("main.predict")
    if not args.image.exists():
        logger.error("Image not found: %s", args.image)
        return 1

    specs = available_specs()
    if not specs:
        logger.error(
            "No trained models found in saved_models/. Run `python main.py train` first, "
            "or place a Keras .h5 weights file at one of the registered weights paths."
        )
        return 1

    class_names = _class_names()
    result = ensemble_predict(
        image_path=args.image,
        class_names=class_names,
        specs=specs,
        strategy=args.strategy,
    )

    logger.info("=" * 70)
    logger.info("INDIVIDUAL MODEL VERDICTS  (image: %s)", args.image)
    logger.info("=" * 70)
    for m in result.members:
        logger.info(
            "  %-26s [%s, %dx%d]  -> %-22s  conf=%.4f",
            m.model_key, m.project, m.image_size, m.image_size,
            m.predicted_class, m.confidence,
        )

    logger.info("=" * 70)
    logger.info("COMBINED ENSEMBLE VERDICT  (strategy=%s)", result.strategy)
    logger.info("=" * 70)

    top_idx = np.argsort(result.probabilities)[::-1][: args.top_k]
    for rank, idx in enumerate(top_idx, start=1):
        marker = "*" if rank == 1 else " "
        logger.info(
            " %s rank %d: %-22s  score=%.4f",
            marker, rank, class_names[idx], result.probabilities[idx],
        )

    logger.info(
        "Final answer: %s  (confidence=%.4f, %d models voted)",
        result.predicted_class, result.confidence, len(result.members),
    )
    return 0


# --------------------------------------------------------------------------
# evaluate
# --------------------------------------------------------------------------
def cmd_evaluate(args: argparse.Namespace) -> int:
    """Run the ensemble across the test set and report metrics."""
    from sklearn.metrics import (
        accuracy_score,
        classification_report,
        confusion_matrix,
    )

    from config import BATCH_SIZE, OUTPUT_PATH, TEST_DIR
    from data.augmentation import build_eval_generator
    from ensemble.ensemble import ensemble_predict_batch
    from models.registry import available_specs

    logger = get_logger("main.evaluate")

    specs = available_specs()
    if not specs:
        logger.error("No trained models found in saved_models/.")
        return 1

    class_names = _class_names()

    # The reference generator gives us ground-truth labels and file order.
    # ``ensemble_predict_batch`` reopens it per-spec at the right resolution.
    ref_size = specs[0].image_size
    ref_gen = build_eval_generator().flow_from_directory(
        str(TEST_DIR),
        target_size=(ref_size, ref_size),
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        shuffle=False,
        classes=class_names,
    )

    true, predicted, per_member = ensemble_predict_batch(
        ref_gen,
        class_names=class_names,
        specs=specs,
        strategy=args.strategy,
        return_member_predictions=True,
    )

    logger.info("=" * 70)
    logger.info("PER-MODEL TEST ACCURACY")
    logger.info("=" * 70)
    logger.info("%-28s %-12s %-6s %s", "key", "project", "size", "accuracy")
    logger.info("-" * 70)
    for spec in specs:
        member_pred = per_member.get(spec.key)
        if member_pred is None:
            continue
        member_acc = accuracy_score(true, member_pred)
        logger.info(
            "%-28s %-12s %-6d %.4f",
            spec.key, spec.project, spec.image_size, member_acc,
        )

    acc = accuracy_score(true, predicted)
    logger.info("=" * 70)
    logger.info("ENSEMBLE EVALUATION  (strategy=%s, members=%d)", args.strategy, len(specs))
    logger.info("=" * 70)
    logger.info("Test accuracy: %.4f", acc)
    logger.info(
        "\n%s",
        classification_report(true, predicted, target_names=class_names, zero_division=0),
    )

    # Save confusion matrix.
    import matplotlib.pyplot as plt
    import seaborn as sns

    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(true, predicted)
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names)
    plt.title(f"Ensemble Confusion Matrix ({args.strategy})")
    plt.ylabel("True")
    plt.xlabel("Predicted")
    plt.tight_layout()
    out = OUTPUT_PATH / f"ensemble_confusion_matrix_{args.strategy}.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info("Confusion matrix saved to %s", out)
    return 0


# --------------------------------------------------------------------------
# gradcam
# --------------------------------------------------------------------------
def cmd_gradcam(args: argparse.Namespace) -> int:
    """Run Grad-CAM on one image for every available ensemble member.

    Saves a side-by-side comparison plot (one row per member: original |
    heatmap | overlay) to ``outputs/gradcam_<image_stem>.png``.
    """
    import matplotlib.pyplot as plt
    import numpy as np

    from config import OUTPUT_PATH
    from inference.gradcam import gradcam_for_spec, overlay_heatmap
    from models.registry import available_specs

    logger = get_logger("main.gradcam")
    if not args.image.exists():
        logger.error("Image not found: %s", args.image)
        return 1

    specs = available_specs()
    if not specs:
        logger.error("No trained models found in saved_models/.")
        return 1

    class_names = _class_names()

    results: list[tuple] = []
    for spec in specs:
        try:
            result, original_rgb = gradcam_for_spec(
                spec, args.image, class_names, target_class=args.target_class,
            )
        except Exception as exc:  # noqa: BLE001
            logger.error("Skipping %s: %s", spec.key, exc)
            continue
        results.append((result, original_rgb))

    if not results:
        logger.error("All Grad-CAM runs failed; see logs above.")
        return 1

    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_PATH / f"gradcam_{args.image.stem}.png"

    n_rows = len(results)
    fig, axes = plt.subplots(n_rows, 3, figsize=(10, 3.2 * n_rows))
    if n_rows == 1:
        axes = axes[np.newaxis, :]

    for row, (result, original_rgb) in enumerate(results):
        heatmap = result.heatmap
        overlay = overlay_heatmap(original_rgb, heatmap)

        axes[row, 0].imshow(original_rgb)
        axes[row, 0].set_title(
            f"{result.spec_key}\n[{result.image_size}x{result.image_size}]",
            fontsize=9,
        )
        axes[row, 0].axis("off")

        axes[row, 1].imshow(heatmap, cmap="jet")
        axes[row, 1].set_title(
            f"heatmap ({result.conv_layer_name})\ntarget={result.target_class}",
            fontsize=9,
        )
        axes[row, 1].axis("off")

        axes[row, 2].imshow(overlay)
        axes[row, 2].set_title(
            f"pred={result.predicted_class}  conf={result.confidence:.3f}",
            fontsize=9,
        )
        axes[row, 2].axis("off")

        logger.info(
            "  %-28s pred=%-22s conf=%.3f  target=%-22s layer=%s",
            result.spec_key, result.predicted_class, result.confidence,
            result.target_class, result.conv_layer_name,
        )

    fig.suptitle(f"Grad-CAM comparison -- {args.image.name}", fontsize=12, y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved comparison grid to %s", out_path)
    return 0


# --------------------------------------------------------------------------
# argparse wiring
# --------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level argparse parser with subcommands."""
    parser = argparse.ArgumentParser(
        description="Unified medicinal plant classifier driver."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("info", help="List registered models and their availability.")

    p_train = sub.add_parser("train", help="Train every registered model individually.")
    p_train.add_argument("--only", nargs="*")
    p_train.add_argument("--skip", nargs="*", default=[])
    p_train.add_argument("--keep-existing", action="store_true")
    p_train.add_argument("--phase1-epochs", type=int, default=30)
    p_train.add_argument("--phase2-epochs", type=int, default=70)

    p_pred = sub.add_parser("predict", help="Ensemble prediction on a single image.")
    p_pred.add_argument("image", type=Path)
    p_pred.add_argument("--strategy", choices=["soft", "weighted", "hard"], default="soft")
    p_pred.add_argument("--top-k", type=int, default=3)

    p_eval = sub.add_parser("evaluate", help="Ensemble accuracy on the test set.")
    p_eval.add_argument("--strategy", choices=["soft", "weighted", "hard"], default="soft")

    p_cam = sub.add_parser(
        "gradcam",
        help="Per-model Grad-CAM heatmaps showing which leaf regions each model used.",
    )
    p_cam.add_argument("image", type=Path)
    p_cam.add_argument(
        "--target-class",
        default=None,
        help="Class to visualize (default: each model's argmax). Useful for "
             "comparing why members disagree.",
    )

    return parser


def main() -> int:
    """Dispatch to the chosen subcommand."""
    ensure_directories()
    parser = build_parser()
    args = parser.parse_args()
    handlers = {
        "info": cmd_info,
        "train": cmd_train,
        "predict": cmd_predict,
        "evaluate": cmd_evaluate,
        "gradcam": cmd_gradcam,
    }
    return handlers[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
