"""Locate MediaPipe model files, downloading them on first use."""

from __future__ import annotations

import urllib.request
from pathlib import Path

from facefx.paths import APP_DIR, BUNDLE_DIR

# Shipped models are read from the bundle; missing ones are downloaded next to the app.
MODELS_DIR = APP_DIR / "models"
BUNDLED_MODELS_DIR = BUNDLE_DIR / "models"

# Both models are published by Google under Apache 2.0.
MODEL_URLS = {
    "face_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
        "face_landmarker/float16/latest/face_landmarker.task"
    ),
    "hair_segmenter.tflite": (
        "https://storage.googleapis.com/mediapipe-models/image_segmenter/"
        "hair_segmenter/float32/latest/hair_segmenter.tflite"
    ),
}

FACE_LANDMARKER = "face_landmarker.task"
HAIR_SEGMENTER = "hair_segmenter.tflite"

# Face swap models, prepared by scripts/get_swap_models.py. They are large and
# licensed for non-commercial research only, so they are never fetched silently.
SWAP_MODEL = "inswapper_128_mixed.onnx"
SWAP_EMAP = "inswapper_emap.npy"
FACE_EMBEDDER = "w600k_r50.onnx"
SWAP_STUDENT = "swap_student.onnx"  # made by `python -m facefx learn`
SWAP_FILES = (SWAP_MODEL, SWAP_EMAP, FACE_EMBEDDER)


def find_model(name: str) -> Path | None:
    """Local path of a model, or None. Never downloads."""
    for folder in (BUNDLED_MODELS_DIR, MODELS_DIR):
        path = folder / name
        if path.exists() and path.stat().st_size > 0:
            return path
    return None


def model_path(name: str) -> str:
    """Return the local path of a model, downloading it if it is missing."""
    found = find_model(name)
    if found is not None:
        return str(found)
    path = MODELS_DIR / name
    if name not in MODEL_URLS:
        raise KeyError(f"unknown model {name!r}")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    print(f"Downloading {name} ...")
    urllib.request.urlretrieve(MODEL_URLS[name], tmp)
    tmp.replace(path)
    return str(path)
