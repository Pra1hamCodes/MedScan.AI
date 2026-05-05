# MedScan.AI — Medicinal Plant Classifier

This repository implements an ensemble-based image classifier for
medicinal-plant leaves. It combines multiple CNN architectures (both
from-scratch heads and transfer-learning backbones) into a robust
ensemble and provides training, evaluation, Grad-CAM explainability,
and a lightweight web UI.

> All source code lives under [medicinal_plant_classifier/](medicinal_plant_classifier/). See [medicinal_plant_classifier/README.md](medicinal_plant_classifier/README.md) for the in-tree version of these notes.

## Latest evaluation (2026-05-04)

- Ensemble test accuracy (strategy=soft): **0.9822**
- Per-member test accuracies (soft eval): `project2_mobilenetv2` 0.9751, `project2_efficientnetb0` 0.9644, `project2_custom_cnn` 0.9537, `project1_leaf_cnn` 0.9004, `project1_vgg_scratch` 0.8932, `project2_mobilenet_l2` 0.8648

![Confusion matrix (soft)](medicinal_plant_classifier/outputs/ensemble_confusion_matrix_soft.png)

**Key outcomes:** ensemble strategies yield strong test accuracy and
more stable per-class performance than any single member.

**Quick links:** [main.py](medicinal_plant_classifier/main.py) • [server.py](medicinal_plant_classifier/server.py) • [models/registry.py](medicinal_plant_classifier/models/registry.py)

**What this README covers:** components, models, techniques & approach,
dataset, training, evaluation, inference, artifacts, and usage.

## Components
- **Code:** [main.py](medicinal_plant_classifier/main.py) (CLI driver), [server.py](medicinal_plant_classifier/server.py) (web UI), subpackages in [models/](medicinal_plant_classifier/models/), [training/](medicinal_plant_classifier/training/), [evaluation/](medicinal_plant_classifier/evaluation/), [inference/](medicinal_plant_classifier/inference/), [ensemble/](medicinal_plant_classifier/ensemble/).
- **Dataset:** pre-split dataset under `medicinal_plant_classifier/dataset/{train,validation,test}/<class>/...`.
- **Saved artifacts:** trained checkpoints in [medicinal_plant_classifier/saved_models/](medicinal_plant_classifier/saved_models/) (tracked via Git LFS), runtime plots in [medicinal_plant_classifier/outputs/](medicinal_plant_classifier/outputs/), logs in `medicinal_plant_classifier/logs/` (gitignored).
- **Registry:** [models/registry.py](medicinal_plant_classifier/models/registry.py) centralizes model specs and ensemble weights.

## Models (ensemble members)
- **project1_leaf_cnn** — 128 px input, MobileNetV2 backbone with P1 head.
- **project1_vgg_scratch** — 128 px input, VGG-style head (SGD momentum).
- **project2_custom_cnn** — 224 px, MobileNetV2 backbone with custom dense head.
- **project2_mobilenetv2** — 224 px MobileNetV2 transfer learning (strongest member).
- **project2_efficientnetb0** — 224 px EfficientNetB0 transfer learning.
- **project2_mobilenet_l2** — 128 px MobileNetV2 with L2-regularized head (adds diversity).

See [medicinal_plant_classifier/models/](medicinal_plant_classifier/models/) for builders and hyperparameters; the registry maps each spec to its weight file and ensemble weight.

## Techniques & Approach
- **Transfer learning (two-phase):** phase 1 trains the head with the
  backbone frozen; phase 2 unfreezes the last N layers (default 30)
  and fine-tunes at a lower LR.
- **Augmentation:** combined recipe (rotation, shifts, shear, zoom,
  flips, brightness) applied to training; validation/test are rescaled.
- **Class balancing:** inverse-frequency class weights passed to
  `model.fit` to mitigate imbalance.
- **Checkpoint robustness:** weights-only fallbacks and lazy model
  loading protect inference from serialization mismatches.

## Dataset
- **Structure:** `medicinal_plant_classifier/dataset/{train,validation,test}/`.
- **Classes:** 29 medicinal-plant classes (class names derived at
  runtime from folder names). Add a folder to include a new class.
- **Splits:** pre-split in the repository; use [data/split_dataset.py](medicinal_plant_classifier/data/split_dataset.py) to re-split or generate new train/val/test sets.

## Training
- **Driver:** [training/train_all.py](medicinal_plant_classifier/training/train_all.py) trains each registered model independently using its `ModelSpec`.
- **Hyperparameters:** defaults in [config.py](medicinal_plant_classifier/config.py) (phase epochs, learning rates, batch size). CLI flags override defaults.
- **Callbacks:** `EarlyStopping`, `ReduceLROnPlateau`, and model checkpointing per-spec.

Example (train everything):

```bash
cd medicinal_plant_classifier
pip install -r requirements.txt
python check_setup.py
python main.py train
```

## Evaluation & Metrics
- **Driver:** `python main.py evaluate` computes per-model accuracy,
  ensemble accuracy under multiple strategies, and writes confusion
  matrices to `outputs/ensemble_confusion_matrix_<strategy>.png`.
- **Metrics produced:** accuracy, precision, recall, F1 (per-class and
  macro averages). Classification reports are logged to `logs/`.

## Ensemble & Inference
- **Per-member preprocessing:** each member resizes inputs to its
  expected size (128 or 224) and rescales to `[0, 1]` (or applies the
  model-specific adapter when required).
- **Combination strategies:**
  - **soft** (default): mean of probability vectors
  - **weighted**: weighted mean by `ensemble_weight` (registry-driven)
  - **hard**: majority vote on argmax outputs
- **Robustness:** missing or failing members are skipped with a logged
  warning; inference continues with remaining members.

CLI example (single image):

```bash
cd medicinal_plant_classifier
python main.py predict dataset/test/Tulsi/OT-S-002.jpg --strategy soft
```

## Explainability — Grad-CAM
- **Tool:** `python main.py gradcam <image>` produces a comparison grid
  (original, heatmap, overlay) per-model and saves it under `outputs/`.
- **Implementation:** deepest `Conv2D` is auto-detected and a small
  gradient-based model is built for visualization.

## Web UI
- **Run:** `python server.py` starts a Flask UI with upload, strategy
  selector, and optional Grad-CAM. JSON endpoints available for
  programmatic access.

## API examples
- `GET /api/info` — registry and model-status JSON

```bash
curl -s "http://localhost:5000/api/info" | jq .
```

- `GET /api/predict` — predict a shipped test image (query params: `sample`, `strategy`, `gradcam`)

```bash
curl -s "http://localhost:5000/api/predict?sample=Tulsi/OT-S-002.jpg&strategy=soft" | jq .
```

- `GET /api/predict` with Grad-CAM (returns JSON plus links to generated overlays)

```bash
curl -s "http://localhost:5000/api/predict?sample=Tulsi/OT-S-002.jpg&strategy=soft&gradcam=on" | jq .
```

- Python `requests` example

```python
import requests

base = 'http://localhost:5000'
resp = requests.get(f"{base}/api/predict", params={'sample': 'Tulsi/OT-S-002.jpg', 'strategy': 'soft'})
print(resp.json())
```

Typical JSON response fields:
- `predicted_class`: string name
- `probabilities`: dict mapping class -> probability
- `strategy`: chosen ensemble strategy
- `gradcam_urls`: (optional) list of URLs to per-model Grad-CAM overlays

## Saved artifacts & reproducibility
- **Trained weights:** `medicinal_plant_classifier/saved_models/` contains shipped checkpoints (Git LFS).
- **Plots & outputs:** `medicinal_plant_classifier/outputs/` (confusion matrices, Grad-CAM images, history plots).
- **Logs:** `medicinal_plant_classifier/logs/` contains evaluation and training traces (gitignored).

## Developer notes & files of interest
- **Registry:** [models/registry.py](medicinal_plant_classifier/models/registry.py) (model specs).
- **Training:** [training/train_all.py](medicinal_plant_classifier/training/train_all.py).
- **Evaluation:** [evaluation/evaluate.py](medicinal_plant_classifier/evaluation/evaluate.py).
- **Inference helpers:** [inference/predict.py](medicinal_plant_classifier/inference/predict.py), [inference/gradcam.py](medicinal_plant_classifier/inference/gradcam.py).
- **Ensemble combiner:** [ensemble/ensemble.py](medicinal_plant_classifier/ensemble/ensemble.py).

## Requirements & environment
- Install via `pip install -r medicinal_plant_classifier/requirements.txt`.
- [check_setup.py](medicinal_plant_classifier/check_setup.py) verifies Python, TensorFlow, GPU, and dataset layout.
- GPU is optional but recommended for training — inference and Grad-CAM run comfortably on CPU.

## Repository notes
- **Git LFS:** model weights (`*.h5`, `*.pkl`) and videos (`*.mp4`) are tracked via Git LFS. Make sure `git lfs install` has been run before cloning to fetch the binary artifacts.

## How to contribute / extend
- To add a new member: add a builder under `medicinal_plant_classifier/models/`, register a `ModelSpec` entry in [models/registry.py](medicinal_plant_classifier/models/registry.py), train and add weights to `saved_models/` (or point the spec to your new weights path).
- To add a class: create `dataset/train/<new_class>/...` (and matching val/test) and re-run training or fine-tuning of members.
