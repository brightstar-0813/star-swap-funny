"""Skin tone sampling, used to carry colors over between different lighting.

A color copied from the reference photo as-is can look wrong under the live
lighting: a gray-green iris next to warm skin reads as blue. Expressing the
color relative to the skin around it and re-applying that offset to the live
skin keeps its appearance.
"""

from __future__ import annotations

import numpy as np

from facefx import regions as R
from facefx.imaging import to_lab


def sample_skin_lab(img_bgr: np.ndarray, landmarks: np.ndarray) -> np.ndarray | None:
    """Median LAB of two cheek discs, between the nose tip and each face edge."""
    fw = R.face_width(landmarks)
    radius = max(2.0, 0.06 * fw)
    h, w = img_bgr.shape[:2]
    samples = []
    for edge in (R.FACE_LEFT_EDGE, R.FACE_RIGHT_EDGE):
        c = 0.55 * landmarks[R.NOSE_TIP, :2] + 0.45 * landmarks[edge, :2]
        x0, y0 = int(max(c[0] - radius, 0)), int(max(c[1] - radius, 0))
        x1, y1 = int(min(c[0] + radius + 1, w)), int(min(c[1] + radius + 1, h))
        if x1 - x0 < 2 or y1 - y0 < 2:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        inside = (xx - c[0]) ** 2 + (yy - c[1]) ** 2 <= radius ** 2
        samples.append(to_lab(img_bgr[y0:y1, x0:x1])[inside])
    if not samples:
        return None
    return np.median(np.concatenate(samples), axis=0).astype(np.float32)


def adapt_color(color_lab: np.ndarray, ref_skin: np.ndarray | None, live_skin: np.ndarray | None,
                chroma: float = 0.8) -> np.ndarray:
    """Re-express a reference LAB color for the live lighting.

    L scales with the skin lightness ratio; a and b shift by `chroma` times the
    skin color difference.
    """
    color = np.asarray(color_lab, np.float32).copy()
    if ref_skin is None or live_skin is None:
        return color
    color[0] *= float(np.clip(live_skin[0] / max(ref_skin[0], 1.0), 0.5, 2.0))
    color[1:] += chroma * (live_skin[1:] - ref_skin[1:])
    return color


class SkinTracker:
    """Exponential moving average of the live skin color."""

    def __init__(self, smoothing: float = 0.9):
        self.smoothing = smoothing
        self.value: np.ndarray | None = None

    def update(self, img_bgr: np.ndarray, landmarks: np.ndarray) -> np.ndarray | None:
        s = sample_skin_lab(img_bgr, landmarks)
        if s is not None:
            k = self.smoothing
            self.value = s if self.value is None else k * self.value + (1 - k) * s
        return self.value
