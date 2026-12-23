"""Shading transfer: give the live face the reference's eye-socket and nose shading.

Much of how a face reads in 3D (eyelid crease, how deep the eyes sit, the
nose bridge) is soft shading, not outline. For both faces we take the
lightness band between fine texture and overall lighting:

    shading = blur(L, small) / blur(L, large)

and multiply the live face by reference_shading / live_shading inside the eye
and nose area. Fine texture and the live light direction stay the live ones.
"""

from __future__ import annotations

import cv2
import numpy as np

from facefx import regions as R
from facefx.imaging import feather, fill_poly_mask, split_strength
from facefx.mesh import WarpMaps, build_pyramid, remap_pyramid, triangles_covering

SMALL, LARGE = 0.012, 0.07  # blur sigmas as fractions of face width
LIMITS = (0.6, 1.5)


def shading(gray: np.ndarray, face_w: float) -> np.ndarray:
    g = gray.astype(np.float32) + 1.0
    fine = cv2.GaussianBlur(g, (0, 0), max(0.6, SMALL * face_w))
    coarse = cv2.GaussianBlur(g, (0, 0), max(2.0, LARGE * face_w))
    return np.clip(fine / coarse, *LIMITS)


def contour_mask(shape: tuple[int, int], lm: np.ndarray) -> np.ndarray:
    """Eye sockets (lids up to the brows) and the nose, without the eyes themselves."""
    fw = R.face_width(lm)
    eyes = fill_poly_mask(shape, [lm[R.RIGHT_EYE, :2], lm[R.LEFT_EYE, :2]])

    def dilate(m, px):
        k = max(3, int(round(px)) * 2 + 1)
        return cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))

    sockets = dilate(eyes, 0.085 * fw)
    nose = fill_poly_mask(shape, [cv2.convexHull(lm[R.NOSE, :2].astype(np.float32)).reshape(-1, 2)])
    nose = dilate(nose, 0.02 * fw)
    brows = fill_poly_mask(shape, [lm[R.RIGHT_BROW, :2], lm[R.LEFT_BROW, :2]])
    m = np.maximum(sockets, nose) * (1 - dilate(eyes, 0.004 * fw)) * (1 - dilate(brows, 0.01 * fw))
    return feather(m, 0.02 * fw)


class ContourEffect:
    name = "contour"

    def __init__(self, ref_bgr: np.ndarray, ref_lm: np.ndarray, strength: float = 0.7, enabled: bool = True):
        fw = R.face_width(ref_lm)
        gray = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY)
        alpha = contour_mask(gray.shape, ref_lm)
        tex = np.dstack([shading(gray, fw), alpha]).astype(np.float32)
        self.pyramid = build_pyramid(tex)
        self.tri_ids = triangles_covering(alpha, ref_lm)
        self.strength = strength
        self.enabled = enabled

    def factor(self, maps: WarpMaps, crop_bgr: np.ndarray, face_w: float) -> np.ndarray:
        """Multiplicative factor (h, w), the same for all three channels, for the warp box."""
        tex = remap_pyramid(self.pyramid, maps)
        ref_shade = np.where(tex[..., 0] > 0, tex[..., 0], 1.0)
        live_shade = shading(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY), face_w)
        blend, boost = split_strength(self.strength)
        f = np.clip(ref_shade / live_shade, *LIMITS) ** boost
        a = tex[..., 1] * blend
        return (1.0 - a + a * f).astype(np.float32)
