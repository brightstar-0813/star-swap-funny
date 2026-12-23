"""Lip color: move the lips toward the reference's lip color, or a chosen one."""

from __future__ import annotations

import cv2
import numpy as np

from facefx import regions as R
from facefx.imaging import feather, from_lab, split_strength, to_lab, weighted_stats
from facefx.skin import adapt_color


def lip_mask(shape: tuple[int, int], lm: np.ndarray, offset=(0, 0)) -> np.ndarray:
    """The lips without the mouth opening, feathered. `offset` is the crop's top-left corner."""
    fw = R.face_width(lm)
    off = np.asarray(offset, np.float32)
    outer = np.zeros(shape, np.uint8)
    cv2.fillPoly(outer, [np.round(lm[R.LIPS_OUTER, :2] - off).astype(np.int32)], 255)
    inner = np.zeros(shape, np.uint8)
    cv2.fillPoly(inner, [np.round(lm[R.LIPS_INNER, :2] - off).astype(np.int32)], 255)
    k = max(3, int(0.01 * fw) | 1)
    inner = cv2.dilate(inner, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    m = (outer > 0) & (inner == 0)
    return feather(m.astype(np.float32), max(0.8, 0.005 * fw))


def sample_lip_lab(img_bgr: np.ndarray, lm: np.ndarray) -> np.ndarray | None:
    m = lip_mask(img_bgr.shape[:2], lm)
    stats = weighted_stats(to_lab(img_bgr), (m > 0.8).astype(np.float32))
    return None if stats is None else stats[0].astype(np.float32)


class LipColor:
    """Shift the lips' color (a and b fully, lightness partly) toward a target.

    The shift is the same for every lip pixel, so lip lines and the light on
    the lips stay as they are.
    """

    name = "lip_color"

    def __init__(self, target_lab: np.ndarray | None, ref_skin: np.ndarray | None, strength: float = 0.6,
                 enabled: bool = True):
        self.target_lab = None if target_lab is None else np.asarray(target_lab, np.float32)
        self.ref_skin = ref_skin  # None: the target color is used as given
        self.strength = strength
        self.enabled = enabled

    def apply(self, frame: np.ndarray, landmarks: np.ndarray, live_skin: np.ndarray | None) -> None:
        if self.target_lab is None:
            return
        fw = R.face_width(landmarks)
        pts = landmarks[R.LIPS_OUTER, :2]
        pad = 0.03 * fw
        h, w = frame.shape[:2]
        x0, y0 = int(max(pts[:, 0].min() - pad, 0)), int(max(pts[:, 1].min() - pad, 0))
        x1, y1 = int(min(pts[:, 0].max() + pad, w)), int(min(pts[:, 1].max() + pad, h))
        if x1 - x0 < 4 or y1 - y0 < 4:
            return
        crop = frame[y0:y1, x0:x1]
        m = lip_mask(crop.shape[:2], landmarks, (x0, y0))
        lab = to_lab(crop)
        stats = weighted_stats(lab, (m > 0.8).astype(np.float32))
        if stats is None:
            return
        live = stats[0]
        target = self.target_lab
        if self.ref_skin is not None:
            target = adapt_color(target, self.ref_skin, live_skin, chroma=0.5)
        blend, boost = split_strength(self.strength)
        shift = (target - live) * boost * np.array([0.5, 1.0, 1.0], np.float32)
        shift = np.clip(shift, [-15, -25, -25], [15, 25, 25]).astype(np.float32)
        a = (m * blend)[..., None]
        new = from_lab(lab + shift)
        frame[y0:y1, x0:x1] = np.clip(crop * (1.0 - a) + new * a, 0, 255).astype(np.uint8)
