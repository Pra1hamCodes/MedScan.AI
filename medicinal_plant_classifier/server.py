"""Local web server for the medicinal plant ensemble classifier.

Run::

    python server.py

then open http://localhost:5000 in your browser.

The server preloads every available ensemble member at startup (so each
request is fast), exposes:

* ``GET /`` -- HTML upload form with quick-pick test images
* ``POST /predict`` -- accepts an uploaded image, returns the HTML result page
* ``GET /api/predict`` -- same as POST but returns JSON
* ``GET /api/info`` -- registry status as JSON
* ``GET /sample/<class>/<filename>`` -- serve a test image inline

Each response shows every individual model verdict and the combined
ensemble verdict, so you can analyze how each model voted.
"""

from __future__ import annotations

import base64
import io
import sys
import threading
import time
import uuid
from pathlib import Path

# Make subpackages importable.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import tensorflow as tf
from flask import Flask, abort, jsonify, render_template_string, request, send_from_directory, url_for
from PIL import Image
from tensorflow.keras.preprocessing.image import img_to_array, load_img

from config import TEST_DIR, TRAIN_DIR, ensure_directories
from ensemble.ensemble import (
    EnsemblePrediction,
    _align_probs,
    _preprocess,
    load_member,
)
from inference.gradcam import (
    _build_grad_model,
    _live_idx_to_raw_idx,
    _upsample_heatmap,
    find_last_conv_layer,
    overlay_heatmap,
)
from logger_setup import get_logger
from models.registry import ModelSpec, available_specs


app = Flask(__name__)
logger = get_logger("server")


# ---------------------------------------------------------------------------
# CORS — permissive on /api/* so the Next.js dev server (port 3000) can call
# the Flask backend without needing a proxy. Adjust ALLOWED_ORIGIN in prod.
# ---------------------------------------------------------------------------
@app.after_request
def _cors(resp):
    if request.path.startswith("/api/") or request.path.startswith("/uploads/"):
        resp.headers["Access-Control-Allow-Origin"] = "*"
        resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
        resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
    return resp


@app.route("/api/<path:_any>", methods=["OPTIONS"])
def _cors_preflight(_any):
    return ("", 204)

# Lazy-loaded model cache. Models are loaded on the first request that
# needs them (not at startup) so a memory-constrained host can still boot
# the server even when the combined model set wouldn't fit in RAM.
_MODEL_CACHE: dict[str, "tensorflow.keras.Model"] = {}  # noqa: F821
# Grad-CAM helper cache: per spec, the rebuilt grad model and the conv
# layer name it targets. Built lazily on first /predict?gradcam=on request.
_GRAD_MODEL_CACHE: dict[str, tuple["tensorflow.keras.Model", str]] = {}  # noqa: F821
_AVAILABLE_SPECS: list[ModelSpec] = []
_CLASS_NAMES: list[str] = []
_FAILED_KEYS: set[str] = set()
UPLOAD_DIR = Path(__file__).parent / "uploads"
VIDEO_DIR = Path(__file__).parent / "public" / "videos"
VIDEO_NAME = "5382493-uhd_3840_2160_24fps.mp4"
FAST_MEMBER_KEYS = ("project2_mobilenetv2",)


# ---------------------------------------------------------------------------
# Startup helpers
# ---------------------------------------------------------------------------
def _read_class_names() -> list[str]:
    """Alphabetical class names from the train folder (matches Keras ordering)."""
    return sorted(p.name for p in TRAIN_DIR.iterdir() if p.is_dir())


def _initialize() -> None:
    """Read class names and inventory the available specs (no model loads)."""
    global _CLASS_NAMES, _AVAILABLE_SPECS
    _CLASS_NAMES = _read_class_names()
    _AVAILABLE_SPECS = available_specs()
    logger.info(
        "Found %d class(es), %d ensemble member(s) with weights on disk:",
        len(_CLASS_NAMES), len(_AVAILABLE_SPECS),
    )
    for spec in _AVAILABLE_SPECS:
        logger.info("  - %s (%s, %dx%d)", spec.key, spec.project, spec.image_size, spec.image_size)


def _get_model(spec: ModelSpec):
    """Return ``spec``'s Keras model, loading lazily on first use.

    On out-of-memory (or any other load failure) the spec is added to
    ``_FAILED_KEYS`` and ``None`` is returned -- the ensemble then skips
    it for the rest of the process lifetime.
    """
    if spec.key in _FAILED_KEYS:
        return None
    if spec.key in _MODEL_CACHE:
        return _MODEL_CACHE[spec.key]
    t0 = time.perf_counter()
    try:
        model = load_member(spec, len(_CLASS_NAMES))
    except Exception as exc:
        logger.error("Failed to load %s (%s); skipping for the rest of the run.", spec.key, exc)
        _FAILED_KEYS.add(spec.key)
        return None
    dt = time.perf_counter() - t0
    logger.info("  lazy-loaded %-26s in %.1fs", spec.key, dt)
    _MODEL_CACHE[spec.key] = model
    return model


def _get_grad_model(spec: ModelSpec, model):
    """Return ``(grad_model, conv_layer_name)`` for ``spec``, building lazily."""
    if spec.key in _GRAD_MODEL_CACHE:
        return _GRAD_MODEL_CACHE[spec.key]
    conv_layer = find_last_conv_layer(model)
    grad_model = _build_grad_model(model, conv_layer)
    _GRAD_MODEL_CACHE[spec.key] = (grad_model, conv_layer.name)
    logger.info("  built grad-model for %s targeting layer %s", spec.key, conv_layer.name)
    return grad_model, conv_layer.name


def _selected_specs(mode: str = "full") -> list[ModelSpec]:
    """Return model specs for a prediction mode.

    ``fast`` runs the strongest bundled member only so the UI can return a
    verdict quickly. ``full`` keeps the original six-member ensemble path.
    """
    if mode != "fast":
        return _AVAILABLE_SPECS
    fast_specs = [s for s in _AVAILABLE_SPECS if s.key in FAST_MEMBER_KEYS]
    return fast_specs or _AVAILABLE_SPECS[:1]


def _warm_fast_model() -> None:
    """Load the fast prediction model shortly after startup."""
    for spec in _selected_specs("fast"):
        _get_model(spec)


def _heatmap_to_data_uri(image_rgb: np.ndarray, heatmap: np.ndarray) -> str:
    """Overlay ``heatmap`` on ``image_rgb`` and return a base64 PNG data URI."""
    overlay = overlay_heatmap(image_rgb, heatmap)
    pil = Image.fromarray(overlay)
    buf = io.BytesIO()
    pil.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _gradcam_for_member(spec: ModelSpec, model, image_path: Path, batch, raw_probs):
    """Compute Grad-CAM for ``spec`` on ``image_path``; return a data-URI overlay.

    Returns ``None`` if the heatmap can't be computed (e.g. spec wasn't
    trained on the predicted class). Failures are logged and swallowed so
    one bad member doesn't sink the whole prediction.
    """
    try:
        grad_model, conv_name = _get_grad_model(spec, model)
        # Use the model's argmax in *its own* output space, regardless of
        # whether the spec was trained on a different class set.
        raw_idx = int(np.argmax(raw_probs))
        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(batch, training=False)
            loss = predictions[:, raw_idx]
        grads = tape.gradient(loss, conv_outputs)
        if grads is None:
            return None
        pooled = tf.reduce_mean(grads, axis=(0, 1, 2))
        heatmap = conv_outputs[0] @ pooled[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        heatmap = tf.maximum(heatmap, 0.0)
        max_val = tf.reduce_max(heatmap)
        if max_val > 0:
            heatmap = heatmap / max_val
        heatmap_small = heatmap.numpy()
        heatmap_full = _upsample_heatmap(heatmap_small, spec.image_size)

        # Re-load the original at the spec's input size for clean overlay.
        rgb = img_to_array(
            load_img(str(image_path), target_size=(spec.image_size, spec.image_size))
        ).astype(np.uint8)
        return {
            "data_uri": _heatmap_to_data_uri(rgb, heatmap_full),
            "conv_layer": conv_name,
        }
    except Exception as exc:  # noqa: BLE001
        logger.warning("Grad-CAM failed for %s: %s", spec.key, exc)
        return None


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------
def _run_ensemble(
    image_path: Path,
    strategy: str = "soft",
    include_gradcam: bool = False,
    mode: str = "full",
) -> dict:
    """Run every available model on ``image_path`` and combine verdicts.

    Each member is loaded lazily on first call; subsequent calls reuse
    the cached instance. Members whose load fails are silently skipped
    via ``_FAILED_KEYS``. When ``include_gradcam`` is True, also computes
    a Grad-CAM heatmap per member and attaches a base64 data-URI overlay
    to the member dict (~1-2s per member; opt-in via the UI).
    """
    members_out = []
    raw_vectors = []  # aligned probability vectors per spec

    selected_specs = _selected_specs(mode)

    for spec in selected_specs:
        model = _get_model(spec)
        if model is None:
            continue
        batch = _preprocess(image_path, spec.image_size)
        raw = model.predict(batch, verbose=0)[0]
        probs = _align_probs(spec, raw, _CLASS_NAMES)
        idx = int(np.argmax(probs))
        member = {
            "key": spec.key,
            "project": spec.project,
            "image_size": spec.image_size,
            "predicted_class": _CLASS_NAMES[idx],
            "confidence": float(probs[idx]),
            "weight": spec.ensemble_weight,
        }
        if include_gradcam:
            cam = _gradcam_for_member(spec, model, image_path, batch, raw)
            if cam is not None:
                member["gradcam"] = cam
        members_out.append(member)
        raw_vectors.append((spec, probs))

    if not raw_vectors:
        raise RuntimeError("No ensemble members could be loaded for prediction.")

    # Combine
    if strategy == "hard":
        votes = np.zeros(len(_CLASS_NAMES), dtype=int)
        for _, probs in raw_vectors:
            votes[int(np.argmax(probs))] += 1
        combined = votes.astype(float) / max(len(raw_vectors), 1)
    elif strategy == "weighted":
        combined = np.zeros(len(_CLASS_NAMES), dtype=float)
        total_w = 0.0
        for spec, probs in raw_vectors:
            combined += spec.ensemble_weight * probs
            total_w += spec.ensemble_weight
        combined /= max(total_w, 1e-12)
    else:  # soft
        combined = np.mean([p for _, p in raw_vectors], axis=0)

    top_idx = np.argsort(combined)[::-1][:5]
    top_k = [
        {"class": _CLASS_NAMES[i], "score": float(combined[i])}
        for i in top_idx
    ]
    final_idx = int(np.argmax(combined))
    return {
        "strategy": strategy,
        "mode": mode,
        "members": members_out,
        "top_k": top_k,
        "final_class": _CLASS_NAMES[final_idx],
        "final_confidence": float(combined[final_idx]),
        "num_classes": len(_CLASS_NAMES),
    }


# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------
INDEX_HTML = """<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>LeafScan AI</title>
<style>
 :root {
     --forest-950: #030b06;
     --forest-900: #07140c;
     --forest-800: #0d2214;
     --forest-700: #14311b;
     --forest-600: #1f4a2a;
     --forest-500: #2c7a43;
     --forest-400: #5eb97d;
     --surface: rgba(5, 16, 9, 0.68);
     --surface-strong: rgba(4, 13, 8, 0.82);
     --text: #e8f5ea;
     --muted: #9eb9a6;
 }
 * { box-sizing: border-box; }
 body {
     margin: 0;
     font-family: Inter, system-ui, sans-serif;
     color: var(--text);
     background: var(--forest-950);
     min-height: 100vh;
     overflow-x: hidden;
 }
 a { color: inherit; text-decoration: none; }
 .bg-video {
     position: fixed;
     inset: 0;
     width: 100%;
     height: 100%;
     object-fit: cover;
     z-index: 0;
     opacity: 0.55;
     filter: saturate(0.85) contrast(1.02);
 }
 .bg-fallback {
     position: fixed;
     inset: 0;
     z-index: -1;
     background: radial-gradient(circle at top, #18351f 0%, var(--forest-950) 55%, #020604 100%);
 }
 .overlay {
     position: fixed;
     inset: 0;
     z-index: 1;
     background: linear-gradient(
         to bottom,
         rgba(7, 20, 12, 0.42),
         rgba(7, 20, 12, 0.30),
         rgba(7, 20, 12, 0.46)
     );
 }
 .shell { position: relative; z-index: 2; }
 .container { width: min(1200px, calc(100% - 32px)); margin: 0 auto; }
 .nav {
     position: sticky;
     top: 0;
     z-index: 20;
     backdrop-filter: blur(14px);
     background: rgba(3, 11, 6, 0.58);
     border-bottom: 1px solid rgba(94, 185, 125, 0.14);
 }
 .nav-inner { display: flex; align-items: center; justify-content: space-between; gap: 20px; padding: 16px 0; }
 .brand { display: flex; align-items: center; gap: 10px; font-weight: 700; letter-spacing: -0.03em; }
 .brand-mark {
     width: 34px; height: 34px; border-radius: 12px;
     background: linear-gradient(145deg, rgba(94,185,125,0.22), rgba(31,74,42,0.5));
     border: 1px solid rgba(94,185,125,0.2);
     display: grid; place-items: center;
 }
 .brand-mark svg { width: 18px; height: 18px; fill: #c6f0d3; }
 .brand-name { font-size: 1.05rem; }
 .brand-name span { color: var(--forest-400); }
 .nav-links { display: flex; gap: 18px; flex-wrap: wrap; color: #c7d8cb; font-size: 0.94rem; }
 .nav-links a:hover { color: white; }
 .nav-actions { display: flex; gap: 10px; flex-wrap: wrap; }
 .btn {
     display: inline-flex; align-items: center; justify-content: center; gap: 8px;
     border-radius: 999px; padding: 10px 16px; border: 1px solid transparent;
     font-weight: 600; transition: transform 0.2s ease, background 0.2s ease, border-color 0.2s ease;
 }
 .btn:hover { transform: translateY(-1px); }
 .btn-ghost { background: rgba(255,255,255,0.03); border-color: rgba(94,185,125,0.18); color: #d8eadf; }
 .btn-solid { background: linear-gradient(135deg, #2c7a43, #1f5f34); color: white; }
 .hero { padding: 76px 0 34px; }
 .hero-grid { display: grid; grid-template-columns: 1.2fr 0.8fr; gap: 28px; align-items: start; }
 .eyebrow { text-transform: uppercase; letter-spacing: 0.22em; font-size: 0.75rem; color: var(--forest-400); margin-bottom: 18px; }
 h1 { margin: 0; font-size: clamp(2.8rem, 7vw, 5.8rem); line-height: 0.95; letter-spacing: -0.06em; max-width: 10ch; }
 .lead { margin: 20px 0 0; max-width: 62ch; color: #d2e2d6; font-size: 1.04rem; line-height: 1.75; }
 .cta-row { display: flex; gap: 12px; flex-wrap: wrap; margin-top: 28px; }
 .badge {
     display: inline-flex; align-items: center; gap: 10px; padding: 12px 16px;
     border-radius: 18px; border: 1px solid rgba(94,185,125,0.18);
     background: rgba(5, 16, 9, 0.62); backdrop-filter: blur(12px);
 }
 .badge strong { font-size: 1.15rem; letter-spacing: -0.04em; }
 .hero-card {
     background: var(--surface); border: 1px solid rgba(94,185,125,0.18); border-radius: 24px;
     padding: 22px; box-shadow: 0 18px 52px rgba(0,0,0,0.42);
 }
 .hero-card h2, .section h2 { margin: 0 0 10px; font-size: 1.55rem; letter-spacing: -0.03em; }
 .hero-card p, .section p { margin: 0; color: #d7e7db; line-height: 1.7; }
 .stats { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin-top: 16px; }
 .stat { background: rgba(8,20,12,0.56); border: 1px solid rgba(94,185,125,0.14); border-radius: 18px; padding: 14px; }
 .stat .label { display: block; font-size: 0.76rem; text-transform: uppercase; letter-spacing: 0.18em; color: var(--forest-400); margin-bottom: 8px; }
 .stat .value { font-weight: 700; font-size: 1.02rem; }
 .section { padding: 18px 0 44px; }
 .panel {
     background: var(--surface-strong); border: 1px solid rgba(94,185,125,0.16); border-radius: 26px;
     padding: 24px; box-shadow: 0 18px 52px rgba(0,0,0,0.35);
 }
 .section-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; }
 .step { padding: 18px; border-radius: 20px; background: rgba(255,255,255,0.025); border: 1px solid rgba(94,185,125,0.12); }
 .step .kicker { text-transform: uppercase; letter-spacing: 0.2em; font-size: 0.73rem; color: var(--forest-400); margin-bottom: 8px; }
 .step h3 { margin: 0 0 10px; font-size: 1.1rem; }
 .step ul { margin: 12px 0 0; padding-left: 18px; color: #d1e3d5; line-height: 1.65; }
 .approach-list { display: grid; grid-template-columns: repeat(2, 1fr); gap: 16px; margin-top: 16px; }
 .approach-item { padding: 18px; border-radius: 20px; background: rgba(255,255,255,0.02); border: 1px solid rgba(94,185,125,0.12); }
 .approach-item strong { display: block; margin-bottom: 8px; font-size: 1rem; }
 .samples { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 16px; }
 .samples a { padding: 8px 12px; border-radius: 999px; background: rgba(94,185,125,0.1); border: 1px solid rgba(94,185,125,0.18); color: #d6eadb; }
 .samples a:hover { background: rgba(94,185,125,0.18); }
 .meta { color: #9db5a4; font-size: 0.92rem; }
 .predict-box { margin-top: 18px; display: grid; gap: 12px; }
 .predict-form { background: rgba(255,255,255,0.03); border: 1px solid rgba(94,185,125,0.12); border-radius: 20px; padding: 16px; }
 .row { display: flex; gap: 12px; align-items: center; flex-wrap: wrap; }
 select, input[type=file] {
     padding: 10px 12px; border-radius: 12px; border: 1px solid rgba(94,185,125,0.18);
     background: rgba(4, 13, 8, 0.7); color: white;
 }
 .submit { background: linear-gradient(135deg, #2c7a43, #1f5f34); color: white; border: 0; padding: 11px 18px; border-radius: 12px; font-weight: 700; cursor: pointer; }
 .submit:disabled { opacity: 0.75; cursor: wait; }
 .preview { max-width: 240px; display: none; border-radius: 16px; border: 1px solid rgba(94,185,125,0.18); }
 .footer { margin-top: 46px; padding: 22px 0 34px; color: #bed0c4; border-top: 1px solid rgba(94,185,125,0.12); }
 @media (max-width: 900px) {
     .hero-grid, .section-grid, .approach-list { grid-template-columns: 1fr; }
     .nav-inner { align-items: flex-start; flex-direction: column; }
 }
 @media (max-width: 640px) {
     h1 { max-width: 12ch; }
     .container { width: min(100% - 20px, 1200px); }
     .stats { grid-template-columns: 1fr; }
 }
</style>
</head><body>
<video class="bg-video" autoplay muted loop playsinline poster="/images/forest-poster.jpg">
    <source src="{{ url_for('video_file', name=video_name) }}" type="video/mp4">
</video>
<div class="bg-fallback" aria-hidden="true"></div>
<div class="overlay" aria-hidden="true"></div>

<div class="shell">
    <header class="nav">
        <div class="container nav-inner">
            <a class="brand" href="/">
                <span class="brand-mark" aria-hidden="true">
                    <svg viewBox="0 0 24 24"><path d="M12 2c3.8 1.7 7 5.8 7 10.2 0 4.7-3.6 9-7 9-3.3 0-7-4.1-7-8.8C5 8 8.1 3.8 12 2zm1.6 4.3c-2.4 1.2-4.3 3.8-5 6.6 2.5-.9 5.1-2.7 6.7-5-.4 1.8-1.2 3.7-2.5 5.4 2.2-.6 4.1-2.1 5.1-4.1-.6-1.9-2.1-3.6-4.3-4.9z"/></svg>
                </span>
                <span class="brand-name">LeafScan<span>.AI</span></span>
            </a>
            <nav class="nav-links">
                <a href="/">Scan</a>
                <a href="/approach">Approach</a>
                <a href="/evaluation">Evaluation</a>
                <a href="/">Dataset</a>
            </nav>
            <div class="nav-actions">
                <a class="btn btn-ghost" href="/evaluation">View Evaluation</a>
                <a class="btn btn-solid" href="#scan">Start Scanning</a>
            </div>
        </div>
    </header>

    <main class="container">
        <section class="hero">
            <div class="hero-grid">
                <div>
                    <div class="eyebrow">Medicinal Leaf Identification</div>
                    <h1>Identify plant leaves with an ensemble workflow.</h1>
                    <p class="lead">
                        This frontend pairs a multi-model classifier with a clear visual pipeline:
                        specimen upload, preprocessing, model inference, probability alignment,
                        and ensemble voting. The design keeps the background video visible by using
                        a lighter overlay instead of a heavy mask.
                    </p>
                    <div class="cta-row">
                        <a class="btn btn-solid" href="#scan">Start Scanning</a>
                        <a class="btn btn-ghost" href="/evaluation">Open Evaluation</a>
                    </div>
                    <div class="badge" style="margin-top: 22px;">
                        <strong>Ensemble-first</strong>
                        <span class="meta">Multiple backbones vote on the same 29-class label space.</span>
                    </div>
                </div>

                <aside class="hero-card">
                    <h2>How the system classifies</h2>
                    <p>
                        Each leaf image is normalized, resized to the input size expected by each
                        member, and analyzed by models that specialize in shape, venation, texture,
                        and color cues. Their outputs are aligned and merged through soft, weighted,
                        or hard voting.
                    </p>
                    <div class="stats">
                        <div class="stat"><span class="label">Input</span><span class="value">Upload or sample image</span></div>
                        <div class="stat"><span class="label">Inference</span><span class="value">6-model ensemble</span></div>
                        <div class="stat"><span class="label">Output</span><span class="value">Final plant label</span></div>
                    </div>
                </aside>
            </div>
        </section>

        <section class="section" id="approach">
            <div class="panel">
                <h2>Approach</h2>
                <p>
                    The classifier is built to recognize medicinal plants from noisy real-world
                    leaf photos rather than ideal lab images. The pipeline combines transfer learning,
                    custom CNN diversity, and ensemble voting so the final decision is based on
                    multiple complementary views of the same specimen.
                </p>
                <div class="approach-list">
                    <div class="approach-item">
                        <strong>1. Specimen preprocessing</strong>
                        Resize, normalize, and adapt the uploaded image to each model's input format
                        before prediction.
                    </div>
                    <div class="approach-item">
                        <strong>2. Feature extraction</strong>
                        Backbones read the broader structure of the leaf, including silhouette,
                        venation, border shape, and texture patterns.
                    </div>
                    <div class="approach-item">
                        <strong>3. Decision fusion</strong>
                        Member probabilities are aligned to the shared label order and combined with
                        ensemble voting to produce one final class.
                    </div>
                    <div class="approach-item">
                        <strong>4. Robust fallback</strong>
                        If one model is missing or fails to load, the remaining models still vote so
                        the prediction flow keeps working.
                    </div>
                </div>
            </div>
        </section>

        <section class="section">
            <div class="panel">
                <h2>Components</h2>
                <div class="section-grid">
                    <div class="step">
                        <div class="kicker">Modeling</div>
                        <h3>Transfer learning and custom heads</h3>
                        <p>Phase one trains the head with a frozen backbone, then phase two fine-tunes the deepest layers for better specialization.</p>
                    </div>
                    <div class="step">
                        <div class="kicker">Ensemble</div>
                        <h3>Soft, weighted, and hard voting</h3>
                        <p>Multiple aggregation strategies let the system balance consensus and diversity across the member models.</p>
                    </div>
                    <div class="step">
                        <div class="kicker">Explainability</div>
                        <h3>Grad-CAM overlays</h3>
                        <p>Heatmaps show which leaf regions influenced the decision, making the model easier to inspect and trust.</p>
                    </div>
                </div>
            </div>
        </section>

        <section class="section" id="scan">
            <div class="panel">
                <h2>Prediction</h2>
                <p>Upload a leaf image or try one of the sample specimens below.</p>
                <form class="predict-form" id="predict-form" method="post" action="/predict" enctype="multipart/form-data">
                    <div class="row">
                        <input id="file-input" type="file" name="image" accept="image/*" required>
                        <label>Strategy:
                            <select name="strategy">
                                <option value="soft" selected>soft</option>
                                <option value="weighted">weighted</option>
                                <option value="hard">hard</option>
                            </select>
                        </label>
                        <button id="submit-btn" class="submit" type="submit">Predict</button>
                    </div>
                    <div class="row" style="margin-top: 10px;">
                        <input type="checkbox" id="gradcam" name="gradcam">
                        <label for="gradcam">Show Grad-CAM heatmaps</label>
                    </div>
                    <div style="margin-top: 12px;"><img id="preview" class="preview" alt=""></div>
                </form>

                <div class="predict-box">
                    <div class="meta">Quick test images</div>
                    <div class="samples">
                    {% for cls, fname in samples %}
                        <a href="/predict?sample={{ cls }}/{{ fname }}">{{ cls }}</a>
                    {% endfor %}
                    </div>
                </div>

                <div style="margin-top: 20px;">
                    <div class="meta">Registered ensemble members</div>
                    <table>
                        <tr><th>Key</th><th>Project</th><th>Input</th><th>Weight</th><th>Status</th></tr>
                        {% for m in members %}
                        <tr>
                            <td>{{ m.key }}</td>
                            <td>{{ m.project }}</td>
                            <td>{{ m.image_size }}x{{ m.image_size }}</td>
                            <td>{{ m.weight }}</td>
                            <td>{% if m.loaded %}loaded{% else %}lazy{% endif %}</td>
                        </tr>
                        {% endfor %}
                    </table>
                </div>
            </div>
        </section>

        <footer class="footer">
            <div>LeafScan AI - ensemble deep learning for medicinal plant identification.</div>
        </footer>
    </main>
</div>

<script>
 const fileInput = document.getElementById('file-input');
 const preview = document.getElementById('preview');
 fileInput.addEventListener('change', () => {
     const f = fileInput.files[0];
     if (!f) { preview.style.display = 'none'; return; }
     preview.src = URL.createObjectURL(f);
     preview.style.display = 'block';
 });

 const form = document.getElementById('predict-form');
 const btn = document.getElementById('submit-btn');
 form.addEventListener('submit', () => {
     btn.disabled = true;
     btn.textContent = 'Predicting...';
 });
</script>

</body></html>
"""

EVALUATION_HTML = """<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Evaluation - LeafScan AI</title>
<style>
 body { margin: 0; font-family: Inter, system-ui, sans-serif; background: #030b06; color: #e8f5ea; }
 .wrap { width: min(1160px, calc(100% - 32px)); margin: 0 auto; padding: 32px 0 56px; }
 .card { background: rgba(5, 16, 9, 0.82); border: 1px solid rgba(94, 185, 125, 0.16); border-radius: 24px; padding: 22px; margin-top: 18px; }
 h1, h2 { margin: 0 0 10px; letter-spacing: -0.04em; }
 h1 { font-size: clamp(2.2rem, 4vw, 3.8rem); }
 .meta { color: #9db5a4; line-height: 1.65; }
 table { width: 100%; border-collapse: collapse; margin-top: 14px; }
 th, td { padding: 10px 12px; border-bottom: 1px solid rgba(94,185,125,0.12); text-align: left; }
 th { color: #aee0bf; font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.16em; }
 .score { font-family: "JetBrains Mono", monospace; }
 .hero { display: flex; justify-content: space-between; gap: 16px; align-items: flex-start; flex-wrap: wrap; }
 .badge { padding: 10px 14px; border-radius: 999px; background: rgba(94,185,125,0.1); border: 1px solid rgba(94,185,125,0.16); color: #d2f0db; }
 img { width: 100%; display: block; border-radius: 18px; border: 1px solid rgba(94,185,125,0.16); }
 a { color: #9fe2b5; text-decoration: none; }
</style>
</head><body>
<main class="wrap">
    <div class="hero">
        <div>
            <h1>Model Evaluation</h1>
            <p class="meta">This page is the only place where model accuracy is shown. It summarizes the current held-out test snapshot for the ensemble and each member.</p>
        </div>
        <div class="badge">Accuracy shown here only</div>
    </div>

    <section class="card">
        <h2>Current test snapshot</h2>
        <p class="meta">Per-model soft-eval accuracy on the test split.</p>
        <table>
            <tr><th>Model</th><th>Accuracy</th></tr>
            {% for row in accuracy_rows %}
            <tr>
                <td>{{ row.name }}</td>
                <td class="score">{{ row.score }}</td>
            </tr>
            {% endfor %}
        </table>
    </section>

    <section class="card">
        <h2>Confusion matrix</h2>
        <p class="meta">Soft ensemble strategy across 29 medicinal plant classes.</p>
        <img src="{{ url_for('output_file', name='ensemble_confusion_matrix_soft.png') }}" alt="Confusion matrix soft ensemble">
    </section>

    <section class="card">
        <h2>Evaluation notes</h2>
        <p class="meta">The ensemble compares every member on the same test set, then combines their probability vectors using the chosen strategy. For a broader explanation of the classification pipeline, return to the <a href="/">home page</a>.</p>
    </section>
</main>
</body></html>
"""


RESULT_HTML = """<!doctype html>
<html><head>
<meta charset="utf-8"><title>Result -- {{ result.final_class }}</title>
<style>
 body { font-family: system-ui, sans-serif; max-width: 960px; margin: 30px auto; padding: 0 20px; color: #222; }
 .final { background: #e7f5ee; padding: 14px; border-left: 4px solid #18a558; border-radius: 4px; margin: 14px 0; }
 .final .cls { font-size: 22px; font-weight: 600; color: #18a558; }
 table { border-collapse: collapse; width: 100%; margin: 10px 0; font-size: 14px; }
 th, td { border-bottom: 1px solid #e6ebf1; padding: 6px 8px; text-align: left; vertical-align: middle; }
 .row { display: flex; gap: 18px; }
 .col { flex: 1; }
 img.thumb { max-width: 280px; border-radius: 6px; border: 1px solid #ccc; }
 .bar { height: 14px; background: #2c7be5; border-radius: 3px; }
 .bar-bg { background: #eef2f7; border-radius: 3px; height: 14px; width: 100%; }
 a { color: #2c7be5; }
 img.cam { width: 80px; height: 80px; border-radius: 4px; border: 1px solid #ddd; display: block; }
 .cam-cell { width: 90px; }
 .cam-meta { font-size: 11px; color: #888; }
 .cam-legend { background: #f4f6f8; padding: 10px 14px; border-radius: 6px; font-size: 13px; color: #555; margin: 10px 0; border-left: 3px solid #2c7be5; }
</style>
</head><body>

<p><a href="/">&larr; Back</a></p>
<h1>Prediction</h1>

<div class="row">
 <div class="col">
  {% if image_url %}<img src="{{ image_url }}" class="thumb">{% endif %}
 </div>
 <div class="col">
  <div class="final">
   Final ensemble verdict (strategy: <b>{{ result.strategy }}</b>):
   <div class="cls">{{ result.final_class }}</div>
   confidence {{ "%.4f"|format(result.final_confidence) }}
  </div>
 </div>
</div>

<h3>Individual model verdicts</h3>
{% set has_cam = result.members|selectattr('gradcam')|list|length > 0 %}
{% if has_cam %}
<div class="cam-legend">
 Grad-CAM overlay shows where each model "looked" -- red regions had the
 strongest influence on its predicted class. Compare across models to see
 whether they agree on the salient leaf features.
</div>
{% endif %}
<table>
 <tr>
  <th>Model</th><th>Project</th><th>Input</th>
  <th>Predicted</th><th>Confidence</th>
  {% if has_cam %}<th class="cam-cell">Grad-CAM</th>{% endif %}
 </tr>
 {% for m in result.members %}
 <tr>
  <td>{{ m.key }}</td>
  <td>{{ m.project }}</td>
  <td>{{ m.image_size }}x{{ m.image_size }}</td>
  <td>{{ m.predicted_class }}</td>
  <td>{{ "%.4f"|format(m.confidence) }}</td>
  {% if has_cam %}
  <td class="cam-cell">
   {% if m.gradcam %}
    <img class="cam" src="{{ m.gradcam.data_uri }}" alt="grad-cam {{ m.key }}">
    <span class="cam-meta">{{ m.gradcam.conv_layer }}</span>
   {% else %}
    <span class="cam-meta">--</span>
   {% endif %}
  </td>
  {% endif %}
 </tr>
 {% endfor %}
</table>

<h3>Top-5 combined classes</h3>
<table>
 <tr><th>Rank</th><th>Class</th><th>Score</th><th></th></tr>
 {% for t in result.top_k %}
 <tr>
  <td>{{ loop.index }}</td>
  <td><b>{{ t.class }}</b></td>
  <td>{{ "%.4f"|format(t.score) }}</td>
  <td><div class="bar-bg"><div class="bar" style="width:{{ (t.score * 100)|round(1) }}%"></div></div></td>
 </tr>
 {% endfor %}
</table>

</body></html>
"""


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
def _sample_links(n_per_class: int = 1) -> list[tuple[str, str]]:
    """Pick one test image per class for the quick-pick links."""
    out: list[tuple[str, str]] = []
    for cls_dir in sorted(p for p in TEST_DIR.iterdir() if p.is_dir()):
        files = sorted(p.name for p in cls_dir.iterdir() if p.is_file())
        for f in files[:n_per_class]:
            out.append((cls_dir.name, f))
    return out


def _pick_upload_file():
    """Return the uploaded file from common multipart field names.

    Frontend clients often use either ``image`` or ``file`` as the
    multipart key. We accept both to keep API integration tolerant.
    """
    return request.files.get("image") or request.files.get("file")


@app.get("/")
def home():
    """Render the upload form + sample links + member table."""
    members = [
        {
            "key": s.key, "project": s.project,
            "image_size": s.image_size, "weight": s.ensemble_weight,
            "loaded": s.key in _MODEL_CACHE,
        }
        for s in _AVAILABLE_SPECS
        if s.key not in _FAILED_KEYS
    ]
    return render_template_string(
        INDEX_HTML,
        members=members,
        num_members=len(members),
        num_classes=len(_CLASS_NAMES),
        samples=_sample_links(),
        video_name=VIDEO_NAME,
    )


@app.get("/evaluation")
def evaluation():
    """Render the model evaluation page with accuracy only."""
    accuracy_rows = [
        {"name": "Ensemble (soft)", "score": "0.9822"},
        {"name": "project2_mobilenetv2", "score": "0.9751"},
        {"name": "project2_efficientnetb0", "score": "0.9644"},
        {"name": "project2_custom_cnn", "score": "0.9537"},
        {"name": "project1_leaf_cnn", "score": "0.9004"},
        {"name": "project1_vgg_scratch", "score": "0.8932"},
        {"name": "project2_mobilenet_l2", "score": "0.8648"},
    ]
    return render_template_string(EVALUATION_HTML, accuracy_rows=accuracy_rows)


@app.route("/predict", methods=["GET", "POST"])
def predict():
    """Handle a file upload (POST) or a sample link (GET ?sample=...)."""
    strategy = request.values.get("strategy", "soft")
    mode = request.values.get("mode", "full")
    # Accept "on" (HTML checkbox), "1", "true" (API/curl).
    include_gradcam = request.values.get("gradcam", "").lower() in ("on", "1", "true")

    upload = _pick_upload_file()
    if request.method == "POST" and upload is not None:
        if upload.filename == "":
            return "No file selected", 400
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        suffix = Path(upload.filename).suffix or ".jpg"
        save_path = UPLOAD_DIR / f"upload_{uuid.uuid4().hex}{suffix}"
        upload.save(save_path)
        image_url = url_for("upload_file", name=save_path.name)
    elif "sample" in request.values:
        sample = request.values["sample"]
        cls, fname = sample.split("/", 1)
        save_path = TEST_DIR / cls / fname
        if not save_path.exists():
            abort(404)
        image_url = url_for("sample_file", cls=cls, name=fname)
    else:
        return "No image provided", 400

    result = _run_ensemble(
        save_path,
        strategy=strategy,
        include_gradcam=include_gradcam,
        mode=mode,
    )
    return render_template_string(RESULT_HTML, result=result, image_url=image_url)


@app.route("/api/predict", methods=["GET", "POST"])
def api_predict():
    """JSON-only prediction endpoint.

    GET ``?sample=class/filename`` runs against a test-set image.
    POST multipart form ``image=<file>`` or ``file=<file>`` runs against
    an uploaded leaf.
    Both accept ``?strategy=`` and ``?gradcam=on|1|true``.
    """
    strategy = request.values.get("strategy", "soft")
    mode = request.values.get("mode", "fast")
    include_gradcam = request.values.get("gradcam", "").lower() in ("on", "1", "true")
    logger.info(
        "api_predict start method=%s mode=%s gradcam=%s",
        request.method,
        mode,
        include_gradcam,
    )

    upload = _pick_upload_file()
    if request.method == "POST" and upload is not None:
        if upload.filename == "":
            return jsonify({"error": "empty filename"}), 400
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        suffix = Path(upload.filename).suffix or ".jpg"
        save_path = UPLOAD_DIR / f"upload_{uuid.uuid4().hex}{suffix}"
        upload.save(save_path)
        return jsonify(_run_ensemble(
            save_path,
            strategy=strategy,
            include_gradcam=include_gradcam,
            mode=mode,
        ))

    sample = request.values.get("sample")
    if not sample:
        return jsonify({
            "error": "missing ?sample=<class>/<filename> or POST multipart file (image/file)"
        }), 400
    cls, fname = sample.split("/", 1)
    p = TEST_DIR / cls / fname
    if not p.exists():
        return jsonify({"error": f"not found: {p}"}), 404
    return jsonify(_run_ensemble(
        p,
        strategy=strategy,
        include_gradcam=include_gradcam,
        mode=mode,
    ))


@app.get("/api/info")
def api_info():
    """Return registry + load status as JSON."""
    return jsonify({
        "num_classes": len(_CLASS_NAMES),
        "class_names": _CLASS_NAMES,
        "available_members": [
            {
                "key": s.key, "project": s.project, "image_size": s.image_size,
                "weight": s.ensemble_weight,
                "loaded": s.key in _MODEL_CACHE,
                "failed": s.key in _FAILED_KEYS,
            }
            for s in _AVAILABLE_SPECS
        ],
    })


@app.get("/sample/<cls>/<name>")
def sample_file(cls, name):
    """Serve a test-set image inline."""
    return send_from_directory(TEST_DIR / cls, name)


@app.get("/videos/<name>")
def video_file(name):
    """Serve the background video used by the landing page."""
    return send_from_directory(VIDEO_DIR, name)


@app.get("/outputs/<name>")
def output_file(name):
    """Serve generated evaluation and explainability images."""
    return send_from_directory(Path(__file__).parent / "outputs", name)


@app.get("/uploads/<name>")
def upload_file(name):
    """Serve a freshly-uploaded image inline."""
    return send_from_directory(UPLOAD_DIR, name)


# ---------------------------------------------------------------------------
def main() -> int:
    """Boot the server -- inventory models then start Flask (lazy load)."""
    ensure_directories()
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    _initialize()
    if not _AVAILABLE_SPECS:
        logger.error("No model weights found in saved_models/.")
        return 1
    threading.Thread(target=_warm_fast_model, daemon=True).start()
    logger.info("Serving on http://localhost:5000  (models lazy-load on first prediction)")
    app.run(host="127.0.0.1", port=5000, debug=False, use_reloader=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
