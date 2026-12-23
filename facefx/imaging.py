"""Small image helpers shared by the effects."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def imread(path: str | Path) -> np.ndarray:
    """Read a BGR image. Works with non-ASCII Windows paths, unlike cv2.imread."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"cannot read image {path}")
    return img


def imwrite(path: str | Path, img: np.ndarray, quality: int = 92) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower() or ".png"
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if ext in (".jpg", ".jpeg") else []
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        raise OSError(f"cannot encode {path}")
    buf.tofile(str(path))


def shrink(img: np.ndarray, f: int) -> np.ndarray:
    """Average `f` x `f` blocks; the result is ceil(h / f) x ceil(w / f).

    The image is first padded (edge pixels repeated) to a multiple of `f`, so
    OpenCV's area resize takes its whole-factor path, which is about ten times
    faster than its general one.
    """
    if f <= 1:
        return img
    h, w = img.shape[:2]
    ph, pw = (-h) % f, (-w) % f
    if ph or pw:
        img = cv2.copyMakeBorder(img, 0, ph, 0, pw, cv2.BORDER_REPLICATE)
    return cv2.resize(img, ((w + pw) // f, (h + ph) // f), interpolation=cv2.INTER_AREA)


def smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def fill_poly_mask(shape: tuple[int, int], polys: list[np.ndarray], offset=(0.0, 0.0)) -> np.ndarray:
    """Antialiased float32 mask (0..1) of filled polygons given in float pixels."""
    mask = np.zeros(shape, np.uint8)
    pts = [np.round((np.asarray(p, np.float64) - offset) * 16).astype(np.int32) for p in polys]
    cv2.fillPoly(mask, pts, 255, lineType=cv2.LINE_AA, shift=4)
    return mask.astype(np.float32) / 255.0


def feather(mask: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return mask
    return cv2.GaussianBlur(mask, (0, 0), sigma)


def to_lab(bgr_u8: np.ndarray) -> np.ndarray:
    """uint8 BGR to float32 LAB with L in 0..100 and a, b around 0."""
    return cv2.cvtColor(bgr_u8.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)


def from_lab(lab: np.ndarray) -> np.ndarray:
    """float32 LAB to float32 BGR in 0..255."""
    return cv2.cvtColor(lab.astype(np.float32), cv2.COLOR_LAB2BGR) * 255.0


def weighted_stats(values: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Weighted mean and standard deviation per channel, or None if no weight."""
    w = weights.reshape(-1).astype(np.float64)
    total = w.sum()
    if total < 1e-3:
        return None
    v = values.reshape(-1, values.shape[-1]).astype(np.float64)
    mean = (v * w[:, None]).sum(0) / total
    std = np.sqrt((((v - mean) ** 2) * w[:, None]).sum(0) / total)
    return mean.astype(np.float32), std.astype(np.float32)


def hex_to_lab(color: str) -> np.ndarray:
    """'#RRGGBB' to an LAB triple."""
    c = color.lstrip("#")
    if len(c) != 6:
        raise ValueError(f"expected #RRGGBB, got {color!r}")
    r, g, b = (int(c[i:i + 2], 16) for i in (0, 2, 4))
    return to_lab(np.array([[[b, g, r]]], np.uint8))[0, 0]


def split_strength(strength: float) -> tuple[float, float]:
    """Split an effect strength into (blend, boost).

    Up to 1, strength fades the effect in (blend) at the reference's own
    intensity. Above 1, the effect stays fully on and the change itself is
    exaggerated by `boost`, so 2.0 means twice the reference's change.
    """
    s = max(0.0, float(strength))
    return min(s, 1.0), max(s, 1.0)


def apply_gain(region: np.ndarray, gain: np.ndarray, max_gain: float = 2.0, ready: bool = False) -> np.ndarray:
    """Return `region` (uint8 BGR) multiplied per pixel and channel by `gain`.

    `gain` may be smaller than `region` (it is resized up), so a color change
    worked out at low resolution keeps the full-resolution texture. The gain
    is stored as uint8 steps of 1/(255 // max_gain) and applied in one
    saturating multiply, which is much faster than float math on the region.
    With `ready` the gain is already in that uint8 form.
    """
    unit = 255 // max_gain
    g8 = gain if ready else np.clip(np.rint(gain * unit), 0, 255).astype(np.uint8)
    h, w = region.shape[:2]
    if g8.shape[:2] != (h, w):
        g8 = cv2.resize(g8, (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.multiply(region, g8, scale=1.0 / unit)
