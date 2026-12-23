"""Turn a sharp photo into a frame like a cheap laptop webcam gives.

640x360, face about 250 px wide, soft focus, sensor noise and JPEG
artifacts. Used to tune effects for real call conditions.

    python scripts/make_webcam_like.py [photo] [out.jpg]
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from facefx.imaging import imread, imwrite  # noqa: E402


def webcam_like(photo: np.ndarray, width: int = 640, height: int = 360, face_frac: float = 0.36) -> np.ndarray:
    # In Original.jpg the face is about 0.4 of the photo width.
    scale = width * face_frac / (0.4 * photo.shape[1])
    small = cv2.resize(photo, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    frame = np.full((height, width, 3), np.median(photo.reshape(-1, 3), axis=0), np.uint8)
    y0 = max(0, (height - small.shape[0]) // 2 + 40)
    x0 = (width - small.shape[1]) // 2
    h = min(small.shape[0], height - y0)
    frame[y0:y0 + h, x0:x0 + small.shape[1]] = small[:h]
    frame = cv2.GaussianBlur(frame, (0, 0), 0.9)
    noise = np.random.default_rng(0).normal(0, 4, frame.shape)
    frame = np.clip(frame + noise, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 55])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


if __name__ == "__main__":
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "Original.jpg"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "outputs" / "webcam_like.jpg"
    imwrite(out, webcam_like(imread(src)))
    print(f"Wrote {out}")
