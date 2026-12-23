"""Sculpt: soft shading that adds depth a flat warp cannot.

A 2D warp can move features but cannot make the eyes sit deeper or the nose
bridge stand higher. Those read from shading: an upper eyelid crease, shadow
in the inner eye socket, a light ridge down the nose with darker sides, and
a hollow under the cheekbone. Each is drawn as a soft line or patch through
the live landmarks, so it follows the face, and applied as a brightness
factor that keeps the skin's own color and texture.
"""

from __future__ import annotations

import cv2
import numpy as np

from facefx import regions as R
from facefx.imaging import apply_gain

# Each eye: upper lid from the outer to the inner corner, lower edge of the
# brow from the inner end outward, inner brow end, inner eye corner.
_EYES = (
    ([33, 246, 161, 160, 159, 158, 157, 173, 133], [55, 65, 52, 53, 46], 133, -1.0),
    ([263, 466, 388, 387, 386, 385, 384, 398, 362], [285, 295, 282, 283, 276], 362, 1.0),
)
_RIDGE = [168, 6, 197, 195, 5, 4]
FEATURES = ("crease", "socket", "bridge", "cheeks")


class Sculpt:
    name = "sculpt"

    def __init__(self, strength: float = 1.0, enabled: bool = True, crease: float = 0.0, socket: float = 0.0,
                 bridge: float = 0.0, cheeks: float = 0.0):
        self.strength = strength
        self.enabled = enabled
        self.crease = crease
        self.socket = socket
        self.bridge = bridge
        self.cheeks = cheeks

    def values(self) -> dict[str, float]:
        return {k: float(getattr(self, k)) for k in FEATURES}

    def apply(self, frame: np.ndarray, landmarks: np.ndarray) -> None:
        if not any(getattr(self, k) for k in FEATURES) or self.strength <= 0:
            return
        fw = R.face_width(landmarks)
        pts = landmarks[R.FACE_OVAL, :2]
        h, w = frame.shape[:2]
        x0, y0 = int(max(pts[:, 0].min(), 0)), int(max(pts[:, 1].min(), 0))
        x1, y1 = int(min(pts[:, 0].max() + 1, w)), int(min(pts[:, 1].max() + 1, h))
        if x1 - x0 < 8 or y1 - y0 < 8:
            return
        # Drawn at half size: every part is blurred far more than that anyway.
        f = 2
        sw, sh = (x1 - x0 + f - 1) // f, (y1 - y0 + f - 1) // f
        p = (landmarks[:, :2] - [x0, y0]) / f
        sfw = fw / f
        shade = self._shade((sh, sw), p, sfw) * float(self.strength)
        if np.abs(shade).max() < 1e-3:
            return
        gain = np.clip(1.0 + shade, 0.3, 1.9).astype(np.float32)
        crop = frame[y0:y1, x0:x1]
        frame[y0:y1, x0:x1] = apply_gain(crop, cv2.merge([gain, gain, gain]), max_gain=2.0)

    def _shade(self, shape, p: np.ndarray, fw: float) -> np.ndarray:
        """Signed brightness change (h, w): negative darkens, positive lightens."""
        shade = np.zeros(shape, np.float32)
        ux = p[263] - p[33]
        ux = ux / max(float(np.linalg.norm(ux)), 1e-3)
        uy = np.array([-ux[1], ux[0]])

        # Parts that share a blur are drawn on one layer, with their shade value
        # as the fill, and blurred together: one blur per group, not per part.
        layers: dict[str, tuple[np.ndarray, float]] = {}

        def layer(group: str, blur: float) -> np.ndarray:
            if group not in layers:
                layers[group] = (np.zeros(shape, np.float32), max(0.6, blur))
            return layers[group][0]

        def stroke(group, points, value, width, blur):
            q = np.round(np.asarray(points) * 16).astype(np.int32)
            cv2.polylines(layer(group, blur), [q], False, float(value), thickness=max(1, int(round(width))),
                          lineType=cv2.LINE_AA, shift=4)

        def blob(group, center, axes, angle, value, blur):
            c = tuple(int(round(v * 16)) for v in center)
            a = tuple(max(1, int(round(v * 16))) for v in axes)
            cv2.ellipse(layer(group, blur), c, a, angle, 0, 360, float(value), -1, lineType=cv2.LINE_AA, shift=4)

        angle = float(np.degrees(np.arctan2(ux[1], ux[0])))
        eyes_mask = np.zeros(shape, np.float32)
        for lid, brow, inner, outward in _EYES:
            lid_pts = p[lid]
            eye_h = max(float(np.linalg.norm(p[lid[4]] - p[145 if inner == 133 else 374])), 1.0)
            cv2.fillPoly(eyes_mask, [np.round(p[R.RIGHT_EYE if inner == 133 else R.LEFT_EYE] * 16).astype(np.int32)],
                         1.0, lineType=cv2.LINE_AA, shift=4)
            if self.crease:
                # The crease follows the lid, higher in the middle, meeting it at the corners.
                t = np.linspace(0.0, 1.0, len(lid))
                lift = (0.25 + 0.75 * np.sin(np.pi * t)) * 0.55 * eye_h
                crease = lid_pts - np.outer(lift, uy)
                stroke("crease", crease[1:-1], -0.22 * self.crease, 0.006 * fw, 0.006 * fw)
            if self.socket:
                # Shadow between the inner eye corner, the inner brow end and the nose.
                c = 0.45 * p[inner] + 0.35 * p[brow[0]] + 0.2 * p[168]
                blob("socket", c, (0.07 * fw, 0.045 * fw), angle, -0.16 * self.socket, 0.03 * fw)
                # And a softer one along the whole upper socket, under the brow.
                band = 0.5 * (p[brow[1:4]].mean(0) + p[lid[3:6]].mean(0))
                blob("band", band, (0.09 * fw, 0.03 * fw), angle, -0.07 * self.socket, 0.03 * fw)
        if self.bridge:
            ridge = p[_RIDGE]
            stroke("ridge", ridge, 0.10 * self.bridge, 0.012 * fw, 0.012 * fw)
            nose_w = float(np.linalg.norm(p[R.NOSE_BASE_LEFT] - p[R.NOSE_BASE_RIGHT]))
            for inner, base in ((133, R.NOSE_BASE_RIGHT), (362, R.NOSE_BASE_LEFT)):
                side = np.sign(float((p[base] - p[168]) @ ux))
                top = 0.55 * p[168] + 0.45 * p[inner]
                bottom = 0.35 * p[base] + 0.65 * p[4] + side * ux * 0.12 * nose_w
                line = [top, 0.5 * (top + bottom) + side * ux * 0.03 * fw, bottom]
                stroke("sides", line, -0.13 * self.bridge, 0.02 * fw, 0.018 * fw)
        if self.cheeks:
            mouth = {R.FACE_LEFT_EDGE: 61, R.FACE_RIGHT_EDGE: 291}
            for edge, corner in mouth.items():
                # From in front of the ear toward the mouth corner, stopping half way.
                start = p[edge] + 0.3 * (p[R.NOSE_TIP] - p[edge]) * np.array([0.25, 1.0]) + uy * 0.08 * fw
                end = start + 0.45 * (p[corner] - start)
                stroke("cheeks", [start, end], -0.12 * self.cheeks, 0.05 * fw, 0.035 * fw)
                # Light on the cheekbone just above it.
                stroke("cheeks", [start - uy * 0.08 * fw, end - uy * 0.08 * fw], 0.05 * self.cheeks,
                       0.04 * fw, 0.035 * fw)
        for img, blur in layers.values():
            shade += cv2.GaussianBlur(img, (0, 0), blur)
        # Never on the eyes themselves.
        eyes_mask = cv2.GaussianBlur(eyes_mask, (0, 0), max(0.6, 0.004 * fw))
        return shade * (1.0 - eyes_mask)
