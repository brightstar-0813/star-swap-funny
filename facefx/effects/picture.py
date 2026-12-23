"""Whole-picture adjustments: brightness, contrast, warmth, saturation, skin detail.

These run after the face effects. Every setting at 0 costs nothing per frame.
"""

from __future__ import annotations

import cv2
import numpy as np

from facefx import regions as R
from facefx.config import PICTURE_KEYS, PictureConfig
from facefx.effects.skin_tone import _face_interior


class PictureAdjust:
    name = "picture"

    def __init__(self, cfg: PictureConfig | None = None):
        cfg = cfg or PictureConfig()
        for key in PICTURE_KEYS:
            setattr(self, key, float(getattr(cfg, key)))
        self._lut_key: tuple | None = None
        self._lut: np.ndarray | None = None

    def values(self) -> dict[str, float]:
        return {key: float(getattr(self, key)) for key in PICTURE_KEYS}

    def apply(self, frame: np.ndarray, landmarks: np.ndarray | None) -> None:
        """Adjust `frame` in place."""
        if self.skin_detail and landmarks is not None:
            self._skin_detail(frame, landmarks)
        lut = self._tone_lut()
        if lut is not None:
            cv2.LUT(frame, lut, dst=frame)
        if self.saturation:
            gray = cv2.cvtColor(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
            s = 1.0 + float(np.clip(self.saturation, -1.0, 1.0))
            cv2.addWeighted(frame, s, gray, 1.0 - s, 0.0, dst=frame)

    def _tone_lut(self) -> np.ndarray | None:
        key = (round(self.brightness, 3), round(self.contrast, 3), round(self.warmth, 3))
        if key == (0.0, 0.0, 0.0):
            return None
        if key != self._lut_key:
            b, c, w = key
            x = np.arange(256, dtype=np.float32) / 255.0
            # Brightness as a gamma curve keeps black black and white white.
            v = x ** float(2.0 ** (-1.2 * b))
            # Contrast as an S-curve around the middle gray.
            v = 0.5 + (v - 0.5) * (1.0 + c) if c >= 0 else 0.5 + (v - 0.5) * (1.0 + 0.7 * c)
            gains = np.array([1.0 - 0.12 * w, 1.0 + 0.02 * w, 1.0 + 0.10 * w], np.float32)  # B, G, R
            lut = np.clip(v[:, None] * gains[None, :] * 255.0, 0, 255).astype(np.uint8)
            self._lut = lut.reshape(256, 1, 3)
            self._lut_key = key
        return self._lut

    def _skin_detail(self, frame: np.ndarray, landmarks: np.ndarray) -> None:
        """Sharpen (above 0) or smooth (below 0) the skin inside the face outline.

        Eyes, brows and lips are left out of the mask, so smoothing does not
        blur them and sharpening does not add halos around them.
        """
        fw = R.face_width(landmarks)
        pts = landmarks[R.FACE_OVAL, :2]
        h, w = frame.shape[:2]
        pad = 0.04 * fw
        x0, y0 = int(max(pts[:, 0].min() - pad, 0)), int(max(pts[:, 1].min() - pad, 0))
        x1, y1 = int(min(pts[:, 0].max() + pad, w)), int(min(pts[:, 1].max() + pad, h))
        if x1 - x0 < 8 or y1 - y0 < 8:
            return
        crop = frame[y0:y1, x0:x1]
        mask = _face_interior(landmarks, x0, y0, crop.shape[:2], fw)
        k = float(np.clip(self.skin_detail, -1.0, 1.0))
        if k > 0:
            blur = cv2.GaussianBlur(crop, (0, 0), max(0.8, 0.004 * fw))
            detail = crop.astype(np.float32) - blur
            amount = mask * (1.5 * k)
            out = crop + detail * amount[..., None]
        else:
            # Edge-preserving smoothing: evens out skin, keeps the face outline.
            r = max(2, int(round(0.012 * fw)))
            smooth = cv2.ximgproc.guidedFilter(crop, crop, r, (0.05 * 255) ** 2)
            amount = mask * (-k)
            out = crop + (smooth.astype(np.float32) - crop) * amount[..., None]
        frame[y0:y1, x0:x1] = np.clip(out, 0, 255).astype(np.uint8)
