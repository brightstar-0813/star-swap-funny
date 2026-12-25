"""Hair recolor: tint the live hair toward the reference hair's color."""

from __future__ import annotations

import cv2
import numpy as np

from facefx import regions as R
from facefx.imaging import from_lab, shrink, smoothstep, split_strength, to_lab, weighted_stats
from facefx.skin import adapt_color


def sample_hair_lab(img_bgr: np.ndarray, confidence: np.ndarray):
    """(mean, std) LAB of confidently-hair pixels, or None."""
    return weighted_stats(to_lab(img_bgr), smoothstep(0.6, 0.9, confidence))


def _wide_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur for large sigmas, worked out on a small copy."""
    f = int(np.clip(sigma // 2, 1, 8))
    if f == 1:
        return cv2.GaussianBlur(img, (0, 0), sigma)
    h, w = img.shape[:2]
    small = cv2.GaussianBlur(shrink(img, f), (0, 0), sigma / f)
    return cv2.resize(small, (small.shape[1] * f, small.shape[0] * f), interpolation=cv2.INTER_LINEAR)[:h, :w]


def _strands(luma: np.ndarray, size: float) -> np.ndarray:
    """Light and dark strands, without the overall shading. `size` is the face width in pixels."""
    log = cv2.log(luma.astype(np.float32) + 8.0)
    fine = cv2.GaussianBlur(log, (0, 0), max(0.5, 0.003 * size))
    return fine - _wide_blur(log, max(2.0, 0.035 * size))


class StrandMap:
    """Hair texture of a sharp photo, to be laid over live hair.

    A webcam records black hair as a flat dark area. Colored light, that area
    looks like a cap, so the strands are taken from the user's own photo.
    """

    FACE = 300.0  # the photo is stored at this face width

    def __init__(self, img_bgr: np.ndarray, confidence: np.ndarray, landmarks: np.ndarray):
        s = self.FACE / max(R.face_width(landmarks), 1.0)
        size = (max(int(img_bgr.shape[1] * s), 8), max(int(img_bgr.shape[0] * s), 8))
        gray = cv2.resize(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY), size, interpolation=cv2.INTER_AREA)
        conf = cv2.resize(confidence.astype(np.float32), size, interpolation=cv2.INTER_AREA)
        # The photo's own hair outline must not show inside the live hair, so the
        # texture fades out well before it. The wall is painted over first.
        core = (cv2.GaussianBlur(conf, (0, 0), 4.0) > 0.9).astype(np.uint8)
        core = cv2.erode(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)), borderValue=0)
        inside = cv2.GaussianBlur(cv2.erode(core, None, iterations=6, borderValue=0).astype(np.float32), (0, 0), 5.0)
        middle = float(np.median(gray[core > 0])) if core.any() else 20.0
        tex = _strands(np.where(core > 0, gray, middle).astype(np.float32), self.FACE)
        spread = float(tex[inside > 0.9].std()) if (inside > 0.9).any() else 1.0
        self.texture = (np.clip(tex / max(spread, 1e-3), -2.5, 2.5) * inside).astype(np.float32)
        self.points = np.ascontiguousarray(landmarks[:468, :2] * s, np.float32)

    def place(self, landmarks: np.ndarray, x0: int, y0: int, shape: tuple[int, int]) -> np.ndarray:
        m, _ = cv2.estimateAffinePartial2D(self.points, np.ascontiguousarray(landmarks[:468, :2], np.float32))
        if m is None:
            return np.zeros(shape, np.float32)
        m[:, 2] -= [x0, y0]
        return cv2.warpAffine(self.texture, m, (shape[1], shape[0]), flags=cv2.INTER_LINEAR)


class HairRecolor:
    name = "hair"

    def __init__(self, target_mean: np.ndarray, target_std: np.ndarray, strength: float = 0.8,
                 enabled: bool = True, smoothing: float = 0.8,
                 ref_skin: np.ndarray | None = None):
        self.target_mean = np.asarray(target_mean, np.float32)
        self.target_std = np.asarray(target_std, np.float32)
        self.strength = strength
        self.enabled = enabled
        self.smoothing = smoothing  # EMA weight on the live stats, avoids flicker
        self.ref_skin = ref_skin
        self.strands: StrandMap | None = None
        self._live: tuple[np.ndarray, np.ndarray] | None = None

    def reset(self) -> None:
        self._live = None

    def apply(self, frame: np.ndarray, confidence: np.ndarray, live_skin: np.ndarray | None = None,
              landmarks: np.ndarray | None = None) -> None:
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
        # The tint is worked out at half size for large boxes; it is smooth, so
        # adding it to the full-size pixels keeps every strand.
        crop = frame[y0:y1, x0:x1]
        dyed = self.ref_skin is None and self.target_mean[0] > 14.0  # lighter than black
        f = 2 if (y1 - y0) > 160 else 1
        sw, sh = (x1 - x0 + f - 1) // f, (y1 - y0 + f - 1) // f
        small = shrink(crop, f)
        # Map the small box back onto the mask grid and resample just that part.
        m_x = (x0 + (np.arange(sw, dtype=np.float32) + 0.5) * f) / sx - 0.5
        m_y = (y0 + (np.arange(sh, dtype=np.float32) + 0.5) * f) / sy - 0.5
        conf = cv2.remap(confidence.astype(np.float32), *np.meshgrid(m_x, m_y), interpolation=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
        step = 3 if f == 1 else 2  # statistics from a sparse grid are plenty
        stats = weighted_stats(to_lab(small[::step, ::step]), smoothstep(0.6, 0.9, conf[::step, ::step]))
        if stats is None:
            return
        if self._live is None:
            self._live = stats
        else:
            k = self.smoothing
            self._live = (k * self._live[0] + (1 - k) * stats[0], k * self._live[1] + (1 - k) * stats[1])
        mean = np.asarray(self._live[0], np.float32)
        blend, boost = split_strength(self.strength)
        # Hair color follows the light only weakly; full skin adaptation warms it too much.
        target = adapt_color(self.target_mean, self.ref_skin, live_skin, chroma=0.3)
        if self.ref_skin is not None:
            # In cool light brown would turn gray; keep most of its own color.
            target[1:] = np.maximum(target[1:], np.minimum(0.7 * self.target_mean[1:], self.target_mean[1:]))
            # Where the camera shows plain black there are no strands to see, and a
            # full lift gives a flat brown cap. Stay darker there.
            target[0] = min(float(target[0]), float(2.0 * mean[0] + 3.5))
        elif live_skin is not None:
            # A chosen color is meant for a well lit face; in a dim room it would glow.
            target[0] *= float(np.clip(live_skin[0] / 65.0, 0.4, 1.1))
        # Exaggerate only the lightness; boosting the color too turns brown into copper.
        target[0] = mean[0] + (target[0] - mean[0]) * boost
        colors = [mean, target] + ([] if live_skin is None else [np.asarray(live_skin, np.float32)])
        bgr = from_lab(np.array([colors], np.float32))[0]
        # The tint is added, never multiplied in. Dark hair on a webcam is a few
        # steps above black, and a gain there blows up noise, compression blocks
        # and color errors into green patches and copper edges.
        tint = (bgr[1] - bgr[0]) * blend
        luma = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
        hair_y = float(bgr[0] @ _LUMA)
        light_y = 0.75 * float(bgr[2] @ _LUMA) if live_skin is not None else 90.0
        # 1 for a subtle change, toward 0 for a much lighter color such as blond.
        subtle = 1.0 / (1.0 + (max(float(tint @ _LUMA), 0.0) / 30.0) ** 2)
        share = self._hair_share(luma, conf, hair_y, max(light_y, hair_y + 30.0), subtle)
        if dyed:
            roots = self._roots(conf, landmarks, f)
            full = cv2.merge([share * blend, roots, conf])
            if f > 1:
                full = cv2.resize(full, (sw * f, sh * f), interpolation=cv2.INTER_LINEAR)[:y1 - y0, :x1 - x0]
            share, roots, conf = cv2.split(full)
            luma = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            color = self._dyed(luma, conf, roots, bgr[1], landmarks, x0, y0)
            keep = 1.0 - share
            frame[y0:y1, x0:x1] = cv2.add(cv2.multiply(crop, cv2.merge([keep] * 3), dtype=cv2.CV_32F),
                                          cv2.multiply(color, cv2.merge([share] * 3)), dtype=cv2.CV_8U)
            return
        # Highlights take more of the color than shadows, as in real brown hair.
        soft = cv2.GaussianBlur(luma, (0, 0), 1.0)
        shade = np.clip((soft + 10.0) / (hair_y + 10.0), 0.5, 1.3)
        # Mixed pixels at the outline are light too, but not because they shine.
        amount = share * (1.0 + (shade - 1.0) * share * share)
        layer = cv2.merge([amount * float(t) for t in tint])
        if f > 1:
            layer = cv2.resize(layer, (sw * f, sh * f), interpolation=cv2.INTER_LINEAR)[:y1 - y0, :x1 - x0]
        frame[y0:y1, x0:x1] = cv2.add(crop, layer, dtype=cv2.CV_8U)

    @staticmethod
    def _roots(conf: np.ndarray, landmarks: np.ndarray | None, f: int) -> np.ndarray:
        """Log brightness that falls toward the hairline and the outline."""
        size = (R.face_width(landmarks) if landmarks is not None else 0.7 * conf.shape[1] * f) / f
        depth = _wide_blur(conf, max(1.0, 0.05 * size))
        return np.log(0.42 + 0.58 * smoothstep(0.45, 1.0, depth)).astype(np.float32)

    def _dyed(self, luma, conf, roots, color_bgr, landmarks, x0, y0) -> np.ndarray:
        """Light hair painted from its color, strands and shading, in BGR.

        Lightening black hair by a tint leaves it flat with a bright rim. Real
        dyed hair is darkest at the roots and edges and its shadows are redder.
        """
        size = R.face_width(landmarks) if landmarks is not None else 0.7 * luma.shape[1]
        own = _strands(luma, size)
        sample = own[::2, ::2][conf[::2, ::2] > 0.8]
        spread = float(sample.std()) if sample.size else 1.0
        # Below this the live texture is mostly noise and must not be blown up.
        own = np.clip(own / max(spread, 0.2), -2.5, 2.5)
        if self.strands is not None and landmarks is not None:
            own = cv2.addWeighted(own, 0.6, self.strands.place(landmarks, x0, y0, luma.shape), 0.7, 0.0)
        log_tone = cv2.addWeighted(own, 0.3, roots, 1.0, 0.0)
        return cv2.merge([cv2.exp(log_tone * p) * float(color_bgr[i]) for i, p in enumerate((1.2, 1.05, 0.9))])

    @staticmethod
    def _hair_share(luma: np.ndarray, conf: np.ndarray, hair_y: float, light_y: float, subtle: float = 1.0) -> np.ndarray:
        """How much of each pixel is hair, 0 to 1, without a hard edge anywhere.

        A pixel between hair and something lighter (forehead, wall) is a mix of
        the two, so its lightness tells how much hair it holds. The lighter
        side is measured around each pixel, but never below `light_y`, so
        shiny strands inside the hair still count as hair.
        """
        size = max(luma.shape)
        k = max(3, int(round(0.03 * size)) | 1)
        around = cv2.blur(cv2.dilate(luma, np.ones((k, k), np.uint8)), (k, k))
        light = np.maximum(around, light_y)
        share = np.clip((light - luma) / (light - hair_y), 0.0, 1.0)
        # The segmenter's edge is a few pixels off either way. Reach a little past
        # it with a wide fade, so stray strands are tinted and no line forms.
        r = max(2, int(round(0.012 * size)))
        near = cv2.GaussianBlur(conf, (0, 0), r)
        # A large color change must reach every mixed pixel in full, or the old dark
        # hair shows as a line around the new color.
        reach = smoothstep(0.02 + 0.06 * subtle, 0.2 + 0.4 * subtle, near)
        return cv2.pow(share.astype(np.float32), 1.0 + subtle) * reach


_LUMA = np.array([0.114, 0.587, 0.299], np.float32)  # BGR
