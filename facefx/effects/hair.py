"""Hair recolor: match the live hair's LAB mean and spread to the reference hair."""

from __future__ import annotations

import cv2
import numpy as np

from facefx.imaging import apply_gain, feather, from_lab, shrink, smoothstep, split_strength, to_lab, weighted_stats
from facefx.effects.skin_tone import skin_weight
from facefx.skin import adapt_color


def soft_hair_mask(confidence: np.ndarray) -> np.ndarray:
    return feather(smoothstep(0.35, 0.75, confidence), 1.5)


def sample_hair_lab(img_bgr: np.ndarray, confidence: np.ndarray):
    """(mean, std) LAB of confidently-hair pixels, or None."""
    return weighted_stats(to_lab(img_bgr), smoothstep(0.6, 0.9, confidence))


class HairRecolor:
    name = "hair"

    def __init__(self, target_mean: np.ndarray, target_std: np.ndarray, strength: float = 0.8,
                 enabled: bool = True, max_spread: float = 2.5, smoothing: float = 0.8,
                 ref_skin: np.ndarray | None = None):
        self.target_mean = np.asarray(target_mean, np.float32)
        self.target_std = np.asarray(target_std, np.float32)
        self.strength = strength
        self.enabled = enabled
        self.max_spread = max_spread
        self.smoothing = smoothing  # EMA weight on the live stats, avoids flicker
        self.ref_skin = ref_skin
        self._live: tuple[np.ndarray, np.ndarray] | None = None

    def reset(self) -> None:
        self._live = None

    def apply(self, frame: np.ndarray, confidence: np.ndarray, live_skin: np.ndarray | None = None) -> None:
        """Recolor hair in `frame` in place.

        `confidence` is the raw hair mask at any resolution with the frame's
        aspect ratio (the live path passes the half-size model output). Only
        the box around the hair is upscaled and processed.
        """
        fh, fw = frame.shape[:2]
        ch, cw = confidence.shape[:2]
        sy, sx = fh / ch, fw / cw
        hair = (confidence > 0.2).astype(np.uint8)
        if cv2.countNonZero(hair) < 20:
            return
        bx, by, bw, bh = cv2.boundingRect(hair)
        pad = 3
        y0, y1 = int(max((by - pad) * sy, 0)), int(min((by + bh + pad) * sy, fh))
        x0, x1 = int(max((bx - pad) * sx, 0)), int(min((bx + bw + pad) * sx, fw))
        if y1 - y0 < 4 or x1 - x0 < 4:
            return
        # The color change is worked out at half size for large boxes and
        # applied to the full-size pixels as a per-pixel gain.
        crop = frame[y0:y1, x0:x1]
        f = 2 if (y1 - y0) > 160 else 1
        sw, sh = (x1 - x0 + f - 1) // f, (y1 - y0 + f - 1) // f
        small = shrink(crop, f)
        # Map the small box back onto the mask grid and resample just that part.
        m_x = (x0 + (np.arange(sw, dtype=np.float32) + 0.5) * f) / sx - 0.5
        m_y = (y0 + (np.arange(sh, dtype=np.float32) + 0.5) * f) / sy - 0.5
        conf = cv2.remap(confidence.astype(np.float32), *np.meshgrid(m_x, m_y), interpolation=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
        m = soft_hair_mask(conf)
        lab = to_lab(small)
        step = 3 if f == 1 else 2  # statistics from a sparse grid are plenty
        stats = weighted_stats(lab[::step, ::step], smoothstep(0.6, 0.9, conf[::step, ::step]))
        if stats is None:
            return
        if self._live is None:
            self._live = stats
        else:
            k = self.smoothing
            self._live = (k * self._live[0] + (1 - k) * stats[0], k * self._live[1] + (1 - k) * stats[1])
        mean, std = self._live
        spread = np.clip(self.target_std / np.maximum(std, 1e-3), 0.5, self.max_spread).astype(np.float32)
        blend, boost = split_strength(self.strength)
        # Hair color follows the light only weakly; full skin adaptation warms it too much.
        target = adapt_color(self.target_mean, self.ref_skin, live_skin, chroma=0.3)
        if boost > 1.0:
            # Exaggerate only the lightness change; boosting the color as well
            # turns brown into copper.
            gain = np.array([boost, 1.0, 1.0], np.float32)
            target = mean.astype(np.float32) + (target - mean.astype(np.float32)) * gain
        dev = lab - mean.astype(np.float32)
        # Pixels far from the hair's own color (skin at the hairline, mixed
        # edge pixels) would get their color difference stretched into a
        # copper band. Clamp the color part and fade those pixels out.
        limit = 2.5 * np.maximum(std[1:], 2.0).astype(np.float32)
        color_dev = np.sqrt(((dev[..., 1:] / limit) ** 2).sum(-1))
        dev[..., 1:] = np.clip(dev[..., 1:], -limit, limit)
        new = dev * np.concatenate([spread[:1], np.minimum(spread[1:], 1.0)]) + target
        # Lightness follows a soft power curve through (live mean -> target mean).
        # It keeps the strands' relative contrast, which an additive shift loses
        # when black hair is lifted to a much lighter color.
        rel = np.clip(lab[..., 0] / max(float(mean[0]), 1.0), 0.0, 4.0)
        new[..., 0] = float(target[0]) * rel ** 0.9
        # Brown hair is warmer in its highlights and close to neutral in the
        # shadows; one flat chroma everywhere looks like a dye filter.
        new[..., 1:] *= cv2.pow(np.clip(rel, 0.5, 1.6), 0.6)[..., None]
        # Cap lightness so mixed hair/background pixels at the edge cannot blow
        # out into a bright fringe.
        ceiling = float(target[0] + 2.0 * self.target_std[0])
        new[..., 0] = np.clip(new[..., 0], 0, np.maximum(lab[..., 0], ceiling))
        # The soft mask edge also covers background and forehead skin, which are
        # much lighter than hair. Stretching them gives a bright halo, so fade
        # the effect out for pixels well above the hair's own lightness.
        lo = float(mean[0] + 1.0 * std[0])
        hair_like = 1.0 - smoothstep(lo, lo + 2.0 * float(std[0]) + 12.0, lab[..., 0])
        not_skin = 1.0 if live_skin is None else 1.0 - skin_weight(lab, live_skin)
        # The mask edge reaches onto forehead skin; recoloring it leaves a band.
        hair_like = hair_like * not_skin
        hair_like = hair_like * (1.0 - smoothstep(1.0, 1.8, color_dev))
        core = m * hair_like
        alpha = (core * blend)[..., None]
        src = small.astype(np.float32)
        gain = 1.0 + alpha * (from_lab(new) / np.maximum(src, 2.0) - 1.0)
        # Stray strands and the soft outline are part hair, part background.
        # They get the average hair color change, scaled by how much of the
        # pixel is hair, instead of being left black.
        edge = self._edge_matte(lab[..., 0], m, float(mean[0]), max(sh, sw)) * (1.0 - core) * not_skin
        if edge.max() > 0.01:
            delta = (from_lab(target[None, None, :].astype(np.float32))
                     - from_lab(mean[None, None, :].astype(np.float32)))[0, 0]
            gain += (edge * blend)[..., None] * delta / np.maximum(src, 2.0)
        frame[y0:y1, x0:x1] = apply_gain(crop, gain, max_gain=4.0)

    @staticmethod
    def _edge_matte(L: np.ndarray, mask: np.ndarray, hair_l: float, size: int) -> np.ndarray:
        """How much of each pixel near the mask edge is a dark strand, 0 to 1.

        Works where the background is lighter than the hair: each pixel's
        darkness is measured against the local background lightness. Against
        a dark background the strands cannot be told apart and this is 0.
        """
        reach = max(3, int(round(0.08 * size)))
        # Box filters cost the same at any size, unlike a large round dilation.
        near = np.minimum(cv2.blur(mask, (2 * reach + 1,) * 2) * 4.0, 1.0)
        k = max(3, int(round(0.015 * size)) | 1)
        bg = cv2.blur(cv2.dilate(L, np.ones((k, k), np.uint8)), (k, k))
        span = bg - hair_l
        matte = np.clip((bg - L) / np.maximum(span, 1.0), 0.0, 1.0)
        return matte * smoothstep(12.0, 25.0, span) * near
