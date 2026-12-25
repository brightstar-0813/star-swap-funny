"""Skin tone: shift the live skin's LAB color toward the reference skin.

Only pixels close in color to the live skin change, so hair, eyes, lips,
clothes and the background are left alone. The area covers the face and the
neck, so no line appears at the jaw. Inside the face outline the color test
is looser, so spots and redness are shifted along with the skin around them
instead of standing out against lighter skin.
"""

from __future__ import annotations

import cv2
import numpy as np

from facefx import regions as R
from facefx.imaging import apply_gain, from_lab, shrink, smoothstep, split_strength, to_lab

NEAR_COLOR = 7.0  # a, b distance that still counts as the skin's color
MAX_SHIFT = np.array([15.0, 10.0, 12.0], np.float32)  # largest L, a, b change
# A chosen color can be far from the live skin. Its lift is limited to this share of
# the live lightness: more looks chalky, and in a dim room the face would glow.
CHOSEN_LIFT = 0.36
CHOSEN_TINT = 0.7  # share of the way to a chosen color's hue; the rest stays the room's light


def skin_weight(lab: np.ndarray, skin: np.ndarray) -> np.ndarray:
    """How skin-like each pixel is (0..1), by LAB distance to the skin color."""
    d = lab - skin
    return np.exp(-0.5 * ((d[..., 0] / 22.0) ** 2 + (d[..., 1] / 7.0) ** 2 + (d[..., 2] / 8.0) ** 2))


def skin_hue_weight(lab: np.ndarray, skin: np.ndarray) -> np.ndarray:
    """How skin-like each pixel is by hue, whatever its lightness.

    Skin in shadow (the neck under the jaw) has the same hue as lit skin but
    more chroma per unit of lightness, so only the hue is tested, plus a floor
    on saturation that keeps out grays (walls, gray clothes). A test on
    absolute lightness leaves shaded skin out; the face then changes while
    the neck does not, which looks like a mask.
    """
    a, b = lab[..., 1], lab[..., 2]
    chroma = np.sqrt(a * a + b * b)
    sat = chroma / np.maximum(lab[..., 0], 1.0)
    skin_chroma = float(np.hypot(skin[1], skin[2]))
    skin_sat = skin_chroma / max(float(skin[0]), 1.0)
    # Gaussian in the hue angle difference, from its cosine (1 - cos(d) is
    # about d^2 / 2), which avoids per-pixel trigonometry.
    cos = (a * float(skin[1]) + b * float(skin[2])) / (chroma * max(skin_chroma, 1e-3) + 1e-3)
    w = np.exp((cos - 1.0) / (0.26 ** 2))
    # In cool light skin has little color, so a small difference is a large angle.
    # Ears and neck would drop out there; also accept colors that are simply close.
    near = np.exp(-0.5 * ((a - float(skin[1])) ** 2 + (b - float(skin[2])) ** 2) / NEAR_COLOR ** 2)
    w = np.maximum(w, near) * smoothstep(0.35 * skin_sat, 0.6 * skin_sat, sat)
    return w.astype(np.float32)


def _below_jaw(landmarks: np.ndarray, shape, fw: float) -> np.ndarray:
    """1 under the jaw line (neck, chest), 0 above it, feathered. Crop coordinates."""
    h, w = shape
    oval = landmarks[R.FACE_OVAL, :2]
    ear_y = 0.5 * (landmarks[R.FACE_LEFT_EDGE, 1] + landmarks[R.FACE_RIGHT_EDGE, 1])
    jaw = oval[oval[:, 1] >= ear_y]
    jaw = jaw[np.argsort(jaw[:, 0])]
    if len(jaw) < 3:
        return np.zeros(shape, np.float32)
    bottom = max(float(h) + 2.0, float(jaw[:, 1].max()) + 1.0)
    pts = np.vstack([jaw, [[jaw[-1, 0] + 0.3 * fw, bottom], [jaw[0, 0] - 0.3 * fw, bottom]]])
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 255)
    k = int(0.03 * fw) | 1
    return cv2.GaussianBlur(m, (k, k), 0).astype(np.float32) / 255.0


def _loose_skin_weight(lab: np.ndarray, skin: np.ndarray) -> np.ndarray:
    d = lab - skin
    return np.exp(-0.5 * ((d[..., 0] / 30.0) ** 2 + (d[..., 1] / 18.0) ** 2 + (d[..., 2] / 18.0) ** 2))


def _face_interior(landmarks: np.ndarray, x0: int, y0: int, shape, fw: float) -> np.ndarray:
    """Face outline minus eyes, brows and lips, feathered, in crop coordinates."""
    m = np.zeros(shape, np.uint8)
    off = np.array([x0, y0], np.float32)
    poly = lambda idx: np.round(landmarks[idx, :2] - off).astype(np.int32)
    cv2.fillPoly(m, [poly(R.FACE_OVAL)], 255)
    holes = np.zeros(shape, np.uint8)
    for idx in (R.RIGHT_EYE, R.LEFT_EYE, R.RIGHT_BROW, R.LEFT_BROW, R.LIPS_OUTER):
        cv2.fillPoly(holes, [cv2.convexHull(poly(idx))], 255)
    k = int(0.03 * fw) | 1
    holes = cv2.dilate(holes, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    m[holes > 0] = 0
    kb = int(0.04 * fw) | 1
    return cv2.GaussianBlur(m, (kb, kb), 0).astype(np.float32) / 255.0


def _forehead(landmarks: np.ndarray, shape, fw: float, lit: np.ndarray) -> np.ndarray:
    """The forehead from the brows up past the end of the face mesh, feathered.

    The mesh stops below the hairline; ending the new tone there draws a line.
    `lit` is 0 on hair. Going up, the area ends at the first hair, so the wall
    behind the head, which can be close to skin in color, stays as it is.
    """
    up = landmarks[R.FOREHEAD_TOP, :2] - landmarks[R.CHIN, :2]
    up = up / max(float(np.hypot(*up)), 1e-3)
    oval = landmarks[R.FACE_OVAL, :2]
    mid = 0.5 * (landmarks[R.FACE_LEFT_EDGE, :2] + landmarks[R.FACE_RIGHT_EDGE, :2])
    top = oval[(oval - mid) @ up > 0.1 * fw]
    m = np.zeros(shape, np.uint8)
    if len(top) >= 3:
        hull = cv2.convexHull(np.vstack([top, top + 0.4 * fw * up]).astype(np.float32))
        cv2.fillPoly(m, [np.round(hull).astype(np.int32)], 255)
    k = int(0.06 * fw) | 1
    area = cv2.GaussianBlur(m, (k, k), 0).astype(np.float32) / 255.0
    rows = np.flatnonzero(area.max(axis=1) > 0)
    if len(rows) == 0:
        return area
    y0, y1 = int(rows[0]), int(rows[-1]) + 1
    face = np.zeros(shape, np.uint8)  # brows are dark too, but do not end the forehead
    cv2.fillPoly(face, [np.round(oval).astype(np.int32)], 1)
    clear = np.where((face[y0:y1] > 0) | (m[y0:y1] == 0), np.float32(1.0), lit[y0:y1])
    clear = np.minimum.accumulate(clear[::-1], axis=0)[::-1]
    area[y0:y1] *= cv2.GaussianBlur(np.ascontiguousarray(clear), (0, 0), max(0.8, 0.008 * fw)) * lit[y0:y1]
    return area


class SkinTone:
    name = "skin"

    def __init__(self, ref_skin: np.ndarray, strength: float = 0.6, enabled: bool = True):
        self.ref_skin = np.asarray(ref_skin, np.float32)
        self.strength = strength
        self.enabled = enabled
        self.color_lab: np.ndarray | None = None  # a chosen skin color; None uses the reference's

    def _shift(self, live_skin: np.ndarray) -> np.ndarray:
        """LAB change for the live skin at the current strength."""
        blend, boost = split_strength(self.strength)
        if self.color_lab is None:
            return np.clip((self.ref_skin - live_skin) * boost, -MAX_SHIFT, MAX_SHIFT) * blend
        shift = (self.color_lab - live_skin) * boost
        # Eases into the limit, so "fair" and "very fair" still differ in a dim room.
        limit = CHOSEN_LIFT * max(float(live_skin[0]), 1.0)
        shift[0] = limit * np.tanh(shift[0] / (1.5 * limit))
        shift[1:] = np.clip(CHOSEN_TINT * shift[1:], -MAX_SHIFT[1:], MAX_SHIFT[1:])
        return (shift * blend).astype(np.float32)

    def apply(self, frame: np.ndarray, landmarks: np.ndarray, live_skin: np.ndarray | None) -> None:
        if live_skin is None:
            return
        shift = self._shift(live_skin)
        if np.abs(shift).max() < 0.5:
            return
        fw = R.face_width(landmarks)
        pts = landmarks[:468, :2]
        h, w = frame.shape[:2]
        x0 = int(max(pts[:, 0].min() - 0.35 * fw, 0))
        x1 = int(min(pts[:, 0].max() + 0.35 * fw, w))
        y0 = int(max(pts[:, 1].min() - 0.55 * fw, 0))
        y1 = h  # neck, chest and anything else below the face, so no line shows
        if x1 - x0 < 4 or y1 - y0 < 4:
            return
        crop = frame[y0:y1, x0:x1]
        # Which pixels are skin is worked out on a small copy, with the face
        # 80 to 120 px wide (never finer than half size); the color change
        # itself is a per-channel gain, which keeps pores and shading intact.
        f = max(2, int(fw // 80))
        small = shrink(crop, f)
        sh, sw = small.shape[:2]
        lab = to_lab(small)
        half = landmarks.copy()
        half[:, :2] = ((landmarks[:, :2] - [x0, y0]) + 0.5) / f - 0.5
        hfw = fw / f
        # Three zones, so shaded skin changes with the face and hair does not:
        # inside the face outline a loose color test; under the jaw (no hair
        # there) hue alone; elsewhere (ears, temples) hue, but only for pixels
        # at least half as light as the cheek, which leaves hair out.
        L = lab[..., 0]
        hue_w = skin_hue_weight(lab, live_skin)
        lit = smoothstep(0.45 * float(live_skin[0]), 0.6 * float(live_skin[0]), L)
        # Under the jaw even deep shadow counts; only near-black has no usable hue.
        below = _below_jaw(half, (sh, sw), hfw) * smoothstep(3.0, 8.0, L)
        wgt = hue_w * np.maximum(below, lit)
        # The forehead between the face mesh and the hair; `lit` leaves the hair out.
        np.maximum(wgt, _forehead(half, (sh, sw), hfw, lit) * _loose_skin_weight(lab, live_skin), out=wgt)
        # Pixel noise in the weight shows up as blotches in the lightened skin.
        wgt = cv2.GaussianBlur(wgt, (0, 0), max(0.8, 0.006 * hfw))
        # The loose color test only matters inside the face outline, so it
        # runs on the face's own box.
        oval = half[R.FACE_OVAL, :2]
        fx0, fy0 = np.maximum(np.floor(oval.min(0)).astype(int), 0)
        fx1, fy1 = np.minimum(np.ceil(oval.max(0)).astype(int) + 1, [sw, sh])
        if fx1 - fx0 > 2 and fy1 - fy0 > 2:
            inside = _face_interior(half, fx0, fy0, (fy1 - fy0, fx1 - fx0), hfw)
            sub = wgt[fy0:fy1, fx0:fx1]
            np.maximum(sub, inside * _loose_skin_weight(lab[fy0:fy1, fx0:fx1], live_skin), out=sub)
        if self.color_lab is not None and shift[0] > 0:
            # Shine on the skin is near white already; the full lift would burn it out.
            wgt *= 1.0 - 0.6 * smoothstep(float(live_skin[0]) + 6.0, float(live_skin[0]) + 32.0, L)
        # Fade toward the box edges so its outline never shows.
        yy = np.arange(sh, dtype=np.float32)[:, None]
        xx = np.arange(sw, dtype=np.float32)[None, :]
        ramp = 0.15 * hfw
        # No fade along a side that is the picture's own edge.
        inf = np.float32(1e6)
        left = xx if x0 > 0 else inf
        right = (sw - 1 - xx) if x1 < w else inf
        top = yy if y0 > 0 else inf
        bottom = (sh - 1 - yy) if y1 < h else inf
        edge = np.minimum(np.minimum(left, right), np.minimum(top, bottom))
        wgt *= smoothstep(0.0, ramp, edge)
        skin_bgr = from_lab(live_skin[None, None, :])[0, 0]
        new_bgr = from_lab((live_skin + shift)[None, None, :])[0, 0]
        gain = (new_bgr / np.maximum(skin_bgr, 1.0) - 1.0).astype(np.float32)
        # Gain per channel as uint8 steps of 1/unit (the apply_gain format),
        # made straight from the weight map: unit * (1 + wgt * gain).
        unit = 255 // 2
        g8 = cv2.merge([cv2.convertScaleAbs(wgt, alpha=unit * float(g), beta=unit) for g in gain])
        frame[y0:y1, x0:x1] = apply_gain(crop, g8, max_gain=2.0, ready=True)
