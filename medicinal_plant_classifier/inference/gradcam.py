"""Grad-CAM visualization for every ensemble member.

Grad-CAM (Selvaraju et al., 2017) localizes which spatial regions of an
input image most influenced a CNN's prediction. For each ensemble member
we compute a heatmap over its target conv feature map, upsample it to the
input resolution, and overlay it on the original image -- so the user can
visually compare what each model is paying attention to (veins, edges,
silhouette, texture, etc.).

The public entry point is :func:`gradcam_for_spec`. The driver
(``main.py gradcam <image>``) calls it for every available member and
saves a side-by-side grid to ``outputs/``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import tensorflow as tf
from tensorflow.keras import Model
from tensorflow.keras.layers import Conv2D
from tensorflow.keras.preprocessing.image import img_to_array, load_img

from ensemble.ensemble import _align_probs, load_member
from logger_setup import get_logger
from models.registry import ModelSpec


@dataclass(frozen=True)
class GradCAMResult:
    """Per-spec Grad-CAM output."""

    spec_key: str
    project: str
    image_size: int
    predicted_class: str
    confidence: float
    target_class: str          # the class the heatmap was computed for
    conv_layer_name: str       # which conv layer was used
    heatmap: np.ndarray        # (H_img, W_img) float in [0, 1]


# ---------------------------------------------------------------------------
# Layer discovery
# ---------------------------------------------------------------------------
def _iter_layers_recursive(model):
    """Yield every layer in ``model``, descending into nested ``Model``s."""
    for layer in model.layers:
        yield layer
        if isinstance(layer, Model):
            yield from _iter_layers_recursive(layer)


def find_last_conv_layer(model: Model) -> tf.keras.layers.Layer:
    """Return the deepest ``Conv2D`` layer in ``model`` (recursing into nested models).

    Walks the model in registration order and returns the **last** Conv2D
    layer encountered. This is the standard target layer for Grad-CAM.
    """
    last: Optional[tf.keras.layers.Layer] = None
    for layer in _iter_layers_recursive(model):
        if isinstance(layer, Conv2D):
            last = layer
    if last is None:
        raise ValueError(f"No Conv2D layer found in model {model.name!r}")
    return last


# ---------------------------------------------------------------------------
# Grad-CAM
# ---------------------------------------------------------------------------
def _find_container(model: Model, conv_layer: tf.keras.layers.Layer) -> Model | None:
    """Return the top-level layer that *is* a sub-Model containing ``conv_layer``.

    Returns ``None`` if ``conv_layer`` lives directly inside ``model`` (no
    nesting). Raises ``ValueError`` if the layer cannot be located at all.
    """
    for layer in model.layers:
        if layer is conv_layer:
            return None
        if isinstance(layer, Model):
            try:
                if layer.get_layer(conv_layer.name) is conv_layer:
                    return layer
            except (ValueError, KeyError):
                continue
    # Top-level scan didn't find it. Verify it's at least somewhere in the model.
    for layer in _iter_layers_recursive(model):
        if layer is conv_layer:
            # Found it deeper than one level -- our rebuild only handles
            # one level of nesting (which is what every model in this repo uses).
            raise ValueError(
                f"Conv layer {conv_layer.name!r} is nested more than one level deep; "
                "Grad-CAM rebuild logic only supports single-level nesting."
            )
    raise ValueError(f"Conv layer {conv_layer.name!r} not found in model {model.name!r}")


def _build_grad_model(model: Model, conv_layer: tf.keras.layers.Layer) -> Model:
    """Build a model returning ``(conv_layer.output, model.output)``.

    Two paths:

    1. **Flat path** -- if ``conv_layer`` is at the top level of ``model``,
       just construct ``Model(inputs, [conv.output, model.output])``.
    2. **Rebuild path** -- if ``conv_layer`` lives inside a sub-Model
       (Sequential wrapping a backbone, or functional ``base(x)``), the
       inner ``conv.output`` tensor is connected to the *sub-model's*
       input, not the parent's. We build a fresh graph that reuses the
       same layer instances but exposes both outputs end-to-end.

    The rebuild assumes the parent's topology is a linear chain of layers
    (which all models in this repo are). Multi-branch or multi-input
    parents would need a more general traversal.
    """
    container = _find_container(model, conv_layer)
    if container is None:
        return Model(inputs=model.inputs, outputs=[conv_layer.output, model.output])

    # Sub-extractor on the nested submodel: same input, two outputs.
    extractor = Model(
        inputs=container.input,
        outputs=[conv_layer.output, container.output],
        name=f"{container.name}_with_conv",
    )

    # Replicate the parent's forward pass on a fresh Input.
    input_shape = model.input_shape
    if isinstance(input_shape, list):
        raise NotImplementedError("Multi-input models not supported by Grad-CAM rebuild.")
    fresh_input = tf.keras.Input(shape=input_shape[1:])
    conv_out = None
    x = fresh_input
    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.InputLayer):
            continue
        if layer is container:
            conv_out, x = extractor(x)
        else:
            x = layer(x)
    if conv_out is None:
        raise RuntimeError(
            f"Rebuild traversal never encountered container {container.name!r} "
            f"in model {model.name!r}."
        )
    return Model(inputs=fresh_input, outputs=[conv_out, x])


def compute_gradcam(
    model: Model,
    image_array: np.ndarray,
    class_idx: int,
    conv_layer: tf.keras.layers.Layer | None = None,
) -> tuple[np.ndarray, str]:
    """Compute the Grad-CAM heatmap for ``class_idx`` on ``image_array``.

    Parameters
    ----------
    model:
        The Keras model.
    image_array:
        Preprocessed batch of shape ``(1, H, W, 3)``.
    class_idx:
        Index of the class to explain (typically ``argmax`` of the model's
        prediction).
    conv_layer:
        Conv layer to use as Grad-CAM target. If ``None``, the deepest
        Conv2D layer is auto-selected.

    Returns
    -------
    heatmap:
        2D float array in ``[0, 1]``, shape matches the conv feature map's
        spatial dims (typically ~7x7 for a 224x224 input). Caller is
        responsible for upsampling to image resolution.
    layer_name:
        Name of the conv layer used (helpful for logging).
    """
    if conv_layer is None:
        conv_layer = find_last_conv_layer(model)

    grad_model = _build_grad_model(model, conv_layer)

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(image_array, training=False)
        loss = predictions[:, class_idx]

    grads = tape.gradient(loss, conv_outputs)
    if grads is None:
        raise RuntimeError(
            f"GradientTape returned None gradients for layer {conv_layer.name!r}. "
            "Confirm the layer is actually on the path from inputs to outputs."
        )

    # Spatial pooling of gradients gives one weight per channel.
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]  # drop batch dim

    # Weighted combination across channels, then ReLU + normalize.
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0.0)
    max_val = tf.reduce_max(heatmap)
    if max_val > 0:
        heatmap = heatmap / max_val
    return heatmap.numpy(), conv_layer.name


# ---------------------------------------------------------------------------
# High-level wrapper for one spec + image
# ---------------------------------------------------------------------------
def _preprocess_image(image_path: Path, image_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(batch, original_rgb)`` arrays for ``image_path``.

    ``batch`` is the model input -- shape ``(1, image_size, image_size, 3)``
    rescaled to ``[0, 1]``. ``original_rgb`` is the same image as a
    ``(image_size, image_size, 3)`` ``uint8`` array, retained for overlay.
    """
    img = load_img(str(image_path), target_size=(image_size, image_size))
    arr = img_to_array(img)
    original_rgb = arr.astype(np.uint8)
    batch = np.expand_dims(arr / 255.0, axis=0)
    return batch, original_rgb


def _upsample_heatmap(heatmap: np.ndarray, target_size: int) -> np.ndarray:
    """Resize a small Grad-CAM heatmap up to ``(target_size, target_size)``."""
    # tf.image.resize expects (H, W, 1) and gives bilinear interpolation.
    h = heatmap[..., np.newaxis]
    upsampled = tf.image.resize(h, (target_size, target_size), method="bilinear")
    out = tf.squeeze(upsampled).numpy()
    # Renormalize after resampling so the heatmap stays in [0, 1].
    max_val = out.max()
    return out / max_val if max_val > 0 else out


def gradcam_for_spec(
    spec: ModelSpec,
    image_path: Path,
    class_names: list[str],
    target_class: str | None = None,
) -> tuple[GradCAMResult, np.ndarray]:
    """Run Grad-CAM for ``spec`` on ``image_path``.

    Returns ``(result, original_rgb)`` where ``original_rgb`` is the
    resized input image as a ``uint8`` array (so plot code can overlay
    the heatmap without re-loading the file).

    If ``target_class`` is given, the heatmap is computed for that class
    instead of the model's argmax. Useful for "why didn't this model pick
    Tulsi?" comparisons across members.
    """
    logger = get_logger("gradcam")
    logger.info("Grad-CAM: %s on %s", spec.key, image_path.name)

    model = load_member(spec, len(class_names))
    batch, original_rgb = _preprocess_image(image_path, spec.image_size)

    raw_probs = model.predict(batch, verbose=0)[0]
    aligned = _align_probs(spec, raw_probs, class_names)
    pred_idx = int(np.argmax(aligned))

    # Grad-CAM operates on the model's *raw* output ordering, not the
    # aligned one -- so map target_class back to the raw index when the
    # spec was trained on a different class set.
    if target_class is not None:
        if target_class not in class_names:
            raise ValueError(f"target_class {target_class!r} not in live class names")
        live_idx = class_names.index(target_class)
        target_name = target_class
    else:
        live_idx = pred_idx
        target_name = class_names[pred_idx]

    raw_idx = _live_idx_to_raw_idx(spec, target_name, class_names)
    if raw_idx is None:
        # Model wasn't trained on this class; fall back to its own argmax.
        logger.warning(
            "%s wasn't trained on %r; using its argmax (%s) for Grad-CAM instead.",
            spec.key, target_name, class_names[pred_idx],
        )
        raw_idx = int(np.argmax(raw_probs))
        target_name = class_names[pred_idx]

    heatmap_small, conv_name = compute_gradcam(model, batch, raw_idx)
    heatmap = _upsample_heatmap(heatmap_small, spec.image_size)

    result = GradCAMResult(
        spec_key=spec.key,
        project=spec.project,
        image_size=spec.image_size,
        predicted_class=class_names[pred_idx],
        confidence=float(aligned[pred_idx]),
        target_class=target_name,
        conv_layer_name=conv_name,
        heatmap=heatmap,
    )
    return result, original_rgb


def overlay_heatmap(image_rgb: np.ndarray, heatmap: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """Blend a Grad-CAM heatmap (jet-colormapped) onto an RGB image."""
    import matplotlib.cm as cm

    colored = cm.jet(heatmap)[..., :3]
    colored = (colored * 255).astype(np.uint8)
    img = image_rgb.astype(np.float32)
    blended = (1 - alpha) * img + alpha * colored.astype(np.float32)
    return np.clip(blended, 0, 255).astype(np.uint8)


def _live_idx_to_raw_idx(
    spec: ModelSpec, live_class_name: str, live_class_names: list[str]
) -> int | None:
    """Return the index into the model's *raw* output that corresponds to ``live_class_name``.

    For specs without ``trained_class_names`` the live and raw orderings
    are the same. For mismatched class sets (e.g. the bundled MobileNetV2
    that was trained on 30 classes incl. Jamaica_Cherry-Gasagase) we look
    up the class name in the original training set; returns ``None`` if
    the model was never trained on that class.
    """
    if spec.trained_class_names is None:
        return live_class_names.index(live_class_name)
    if live_class_name not in spec.trained_class_names:
        return None
    return spec.trained_class_names.index(live_class_name)
