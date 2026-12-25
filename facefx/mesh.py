"""Warp textures from the reference face onto the live face along the face mesh.

Per frame: rasterize triangle IDs over the destination box, compute one
dst-to-src affine per triangle in a single batched solve, expand that into
cv2.remap maps, and remap each texture once.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from facefx.regions import TRIANGLES, face_width


@dataclass
class WarpMaps:
    map_x: np.ndarray  # float32 (h, w), source x at pyramid level 0
    map_y: np.ndarray
    box: tuple[int, int, int, int]  # x0, y0, x1, y1 in the destination frame
    scale: float  # live face width / reference face width


def build_pyramid(texture: np.ndarray, levels: int = 4) -> list[np.ndarray]:
    """Halve the texture repeatedly so a small live face samples a smooth copy."""
    pyr = [np.ascontiguousarray(texture, dtype=np.float32)]
    for _ in range(levels - 1):
        if min(pyr[-1].shape[:2]) < 16:
            break
        pyr.append(cv2.pyrDown(pyr[-1]))
    return pyr


def triangles_covering(alpha: np.ndarray, src_pts: np.ndarray, threshold: float = 1e-3) -> np.ndarray:
    """Indices into TRIANGLES whose area in `alpha` (reference space) is not empty."""
    h, w = alpha.shape[:2]
    keep = []
    for k, tri in enumerate(TRIANGLES):
        p = np.round(src_pts[tri, :2]).astype(np.int32)
        x0, y0 = np.maximum(p.min(0), 0)
        x1, y1 = np.minimum(p.max(0) + 1, [w, h])
        if x1 <= x0 or y1 <= y0:
            continue
        m = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillConvexPoly(m, p - [x0, y0], 1)
        if (alpha[y0:y1, x0:x1][m > 0] > threshold).any():
            keep.append(k)
    return np.array(keep, dtype=np.int32)


class MeshMapper:
    """Map pixels of the live frame to coordinates in the reference image."""

    def __init__(self, src_landmarks: np.ndarray):
        self.src = np.asarray(src_landmarks[:468, :2], dtype=np.float64)
        self.src_width = face_width(src_landmarks)

    def compute(self, dst_landmarks: np.ndarray, frame_shape: tuple[int, ...],
                tri_ids: np.ndarray, pad: int = 2) -> WarpMaps | None:
        if len(tri_ids) == 0:
            return None
        tris = TRIANGLES[tri_ids]
        dst = dst_landmarks[:, :2].astype(np.float64)
        d = dst[tris]  # (T, 3, 2)
        s = self.src[tris]

        fh, fw = frame_shape[:2]
        x0 = int(max(np.floor(d[..., 0].min()) - pad, 0))
        y0 = int(max(np.floor(d[..., 1].min()) - pad, 0))
        x1 = int(min(np.ceil(d[..., 0].max()) + pad, fw))
        y1 = int(min(np.ceil(d[..., 1].max()) + pad, fh))
        if x1 - x0 < 2 or y1 - y0 < 2:
            return None

        # Affine per triangle: [x, y, 1] @ M = [src_x, src_y].
        # Solved in closed form from two edges, several times faster than a batched solve.
        e1, e2 = d[:, 1] - d[:, 0], d[:, 2] - d[:, 0]
        f1, f2 = s[:, 1] - s[:, 0], s[:, 2] - s[:, 0]
        det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
        good = np.abs(det) > 1e-6
        inv = (1.0 / np.where(good, det, 1.0))[:, None]
        m = np.empty((len(tris), 3, 2))
        m[:, 0] = (e2[:, 1:] * f1 - e1[:, 1:] * f2) * inv
        m[:, 1] = (e1[:, :1] * f2 - e2[:, :1] * f1) * inv
        m[:, 2] = s[:, 0] - d[:, 0, :1] * m[:, 0] - d[:, 0, 1:] * m[:, 1]

        # Paint far triangles first so the nearer ones win where the mesh folds.
        z = dst_landmarks[tris, 2].mean(axis=1) if dst_landmarks.shape[1] > 2 else np.zeros(len(tris))
        order = np.argsort(-z)
        ids = np.full((y1 - y0, x1 - x0), -1, np.int32)
        polys = np.round(d - [x0, y0]).astype(np.int32)
        for k in order[good[order]].tolist():
            cv2.fillConvexPoly(ids, polys[k], k)

        # One extra table row (index -1) sends pixels outside the mesh far away.
        # Coefficients are relative to the box corner so float32 keeps precision.
        m[:, 2] += m[:, 0] * x0 + m[:, 1] * y0
        table = np.zeros((len(tris) + 1, 6), np.float32)
        table[:-1] = m.reshape(len(tris), 6)
        table[-1, 4:] = -1e5
        c = table[ids]  # (h, w, 6): ax, ay, bx, by, cx, cy
        gx = np.arange(x1 - x0, dtype=np.float32)[None, :]
        gy = np.arange(y1 - y0, dtype=np.float32)[:, None]
        map_x = gx * c[..., 0] + gy * c[..., 2] + c[..., 4]
        map_y = gx * c[..., 1] + gy * c[..., 3] + c[..., 5]

        scale = face_width(dst_landmarks) / max(self.src_width, 1e-6)
        return WarpMaps(map_x, map_y, (x0, y0, x1, y1), scale)


def remap_pyramid(pyr: list[np.ndarray], maps: WarpMaps, blur_bias: float = 0.0,
                  between: bool = False) -> np.ndarray:
    """Sample the pyramid level closest to the live scale; outside the mesh gives 0.

    `blur_bias` (in octaves) picks a softer level, for fine texture that would
    look sharper than a soft webcam picture around it. With `between` the two
    closest levels are mixed, so the texture does not jump in sharpness when
    the face moves nearer or further away.
    """
    if between and maps.scale > 0:
        exact = float(np.clip(np.log2(1.0 / maps.scale) + blur_bias, 0, len(pyr) - 1))
        low = int(exact)
        part = exact - low
        if part < 0.05 or low + 1 >= len(pyr):
            return _sample_level(pyr, low, maps)
        if part > 0.95:
            return _sample_level(pyr, low + 1, maps)
        return cv2.addWeighted(_sample_level(pyr, low, maps), 1.0 - part, _sample_level(pyr, low + 1, maps), part, 0.0)
    level = 0
    if maps.scale > 0:
        level = int(np.clip(np.floor(np.log2(1.0 / maps.scale) + blur_bias), 0, len(pyr) - 1))
    return _sample_level(pyr, level, maps)


def _sample_level(pyr: list[np.ndarray], level: int, maps: WarpMaps) -> np.ndarray:
    f = 0.5 ** level
    # pyrDown maps pixel centre x to (x + 0.5) / 2 - 0.5.
    mx = (maps.map_x + 0.5) * f - 0.5
    my = (maps.map_y + 0.5) * f - 0.5
    return cv2.remap(pyr[level], mx, my, interpolation=cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)
