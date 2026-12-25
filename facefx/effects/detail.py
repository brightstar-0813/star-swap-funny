"""Detail transfer: copy beard, brow and skin-mark texture from the reference.

From the reference photo we store how much each pixel is darker than the bare
skin around it (`ratio = pixel / skin`, at most 1). On the live frame the
effect multiplies by that ratio, so hair is added on top of the live skin and
the live lighting is kept.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from facefx.imaging import from_lab, split_strength
from facefx.mesh import WarpMaps, build_pyramid, remap_pyramid, triangles_covering
from facefx.skin import adapt_color


def detail_ratio(img_bgr: np.ndarray, kernel_px: int, deadzone: float, floor: float = 0.2,
                 spot_px: float = 0.0) -> np.ndarray:
    """Per-channel darkening ratio of `img_bgr` relative to its local skin tone.

    The skin estimate is a morphological closing (removes dark strands thinner
    than the kernel) followed by a blur. Darkening smaller than `deadzone` is
    dropped so pores and soft shading do not carry over. With `spot_px` > 0 the
    darkening is opened with a disc of that diameter, which keeps round spots
    such as moles and drops thin lines such as wrinkles.
    """
    f = img_bgr.astype(np.float32) / 255.0
    k = max(3, int(kernel_px) | 1)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    skin = cv2.morphologyEx(f, cv2.MORPH_CLOSE, se)
    skin = cv2.GaussianBlur(skin, (0, 0), k / 2.0)
    ratio = f / np.maximum(skin, 1e-3)
    dark = np.clip(1.0 - ratio, 0.0, 1.0 - floor)
    dark = np.maximum(dark - deadzone, 0.0)
    if spot_px > 0:
        s = max(3, int(round(spot_px)) | 1)
        dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (s, s)))
    return (1.0 - dark).astype(np.float32)


@dataclass
class DetailTexture:
    """A ratio map plus alpha, in reference image space, ready to warp."""

    name: str
    pyramid: list[np.ndarray]  # each level (h, w, 4): B, G, R ratio, alpha
    tri_ids: np.ndarray

    @classmethod
    def build(cls, name: str, ratio: np.ndarray, alpha: np.ndarray, src_landmarks: np.ndarray) -> "DetailTexture":
        tex = np.dstack([ratio, alpha]).astype(np.float32)
        tri_ids = triangles_covering(alpha, src_landmarks)
        return cls(name, build_pyramid(tex), tri_ids)


class DetailEffect:
    def __init__(self, texture: DetailTexture, strength: float = 1.0, enabled: bool = True):
        self.texture = texture
        self.strength = strength
        self.enabled = enabled

    @property
    def name(self) -> str:
        return self.texture.name

    def factor(self, maps: WarpMaps, live_skin: np.ndarray | None = None) -> np.ndarray:
        """Multiplicative factor (h, w, 3) for the warp box."""
        tex = remap_pyramid(self.texture.pyramid, maps)
        blend, boost = split_strength(self.strength)
        ratio, alpha = cv2.split(tex)[:3], tex[..., 3] * blend
        if boost > 1.0:
            # Denser hair: each strand darkens as if it were `boost` strands.
            ratio = [cv2.pow(r, float(boost)) for r in ratio]
        keep = 1.0 - alpha
        return cv2.merge([keep + alpha * r for r in ratio])


@dataclass
class BeardColors:
    """Beard colors measured on the reference, in LAB."""

    skin: np.ndarray  # cheek skin outside the beard
    base: np.ndarray  # skin between the hairs: the shadow left by shaved stubble
    hair: np.ndarray  # the hairs themselves
    hair_contrast: float  # hair brightness over base brightness, 0 to 1


class BeardEffect(DetailEffect):
    """Stubble as two layers: a shadow over the whole beard area, then hairs.

    A beard darkens the skin between the hairs as well as at each hair, and it
    takes red out of the skin. Multiplying the live skin by the reference's
    per-hair darkening keeps the live skin's own color, which on warm skin
    looks like an orange smear. Here each layer moves the skin toward a color
    measured on the reference (shadow, hair), re-expressed for the live skin.

    The texture has three channels: hair coverage, shadow coverage, alpha.
    """

    def __init__(self, texture: DetailTexture, colors: BeardColors, strength: float = 1.0,
                 enabled: bool = True, blur_bias: float = -0.25):
        super().__init__(texture, strength, enabled)
        self.colors = colors
        self.blur_bias = blur_bias
        self.color_lab: np.ndarray | None = None  # a chosen hair color; None uses the reference's
        self._gain_key: tuple | None = None
        self._gains: tuple[np.ndarray, np.ndarray] = (np.ones(3, np.float32), np.ones(3, np.float32))

    def set_color(self, lab: np.ndarray | None) -> None:
        self.color_lab = None if lab is None else np.asarray(lab, np.float32)
        self._gain_key = None

    def gains(self, live_skin: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
        """Per-channel BGR gains that turn live skin into shadow and into hair."""
        skin = self.colors.skin if live_skin is None else np.asarray(live_skin, np.float32)
        chosen = None if self.color_lab is None else tuple(self.color_lab.round(1))
        key = (tuple(np.round(skin, 1)), chosen)
        if key != self._gain_key:
            if self.color_lab is None:
                # On the reference the beard is about as warm as the skin around it. It has
                # to follow cooler light closely, or it turns tan. Warmer light it
                # follows less, or it turns orange.
                cool = float(skin[2]) < float(self.colors.skin[2])
                base = adapt_color(self.colors.base, self.colors.skin, skin, chroma=0.85 if cool else 0.5)
                hair = adapt_color(self.colors.hair, self.colors.skin, skin, chroma=0.7 if cool else 0.3)
            else:
                # A chosen color is the hair as given. The shadow lies the
                # same share of the way from skin to hair as in the reference,
                # and never lighter than the skin: a gray or blond beard
                # lightens only where the hairs are.
                hair = self.color_lab.copy()
                step = (self.colors.base - self.colors.skin) / np.where(
                    np.abs(self.colors.hair - self.colors.skin) > 1.0, self.colors.hair - self.colors.skin, 1.0)
                share = np.clip(step, 0.2, 0.6)
                base = skin + share * (hair - skin)
                base[0] = min(float(base[0]), float(skin[0]))
            bgr = from_lab(np.array([[skin, base, hair]], np.float32))[0]
            bgr = np.maximum(bgr, 1.0)
            g_base = np.clip(bgr[1] / bgr[0], 0.05, 1.0)
            g_hair = np.clip(bgr[2] / bgr[1], 0.05, 2.0)  # relative to the shadow under it
            self._gains = (g_base.astype(np.float32), g_hair.astype(np.float32))
            self._gain_key = key
        return self._gains

    def factor(self, maps: WarpMaps, live_skin: np.ndarray | None = None) -> np.ndarray:
        tex = remap_pyramid(self.texture.pyramid, maps, self.blur_bias, between=True)
        blend, boost = split_strength(self.strength)
        hair, shadow, alpha = tex[..., 0], tex[..., 1], tex[..., 2] * blend
        if boost > 1.0:
            # Denser beard: more hairs and a darker shadow.
            hair = 1.0 - cv2.pow(np.ascontiguousarray(1.0 - hair), float(boost))
            shadow = np.minimum(shadow * float(np.sqrt(boost)), 1.0)
        g_base, g_hair = self.gains(live_skin)
        cb, ch = alpha * shadow, alpha * hair
        # Per channel in 2D: numpy broadcasting (h, w, 1) against 3 channels is
        # more than twice as slow here.
        return cv2.merge([cv2.multiply(1.0 + cb * float(g_base[i] - 1.0), 1.0 + ch * float(g_hair[i] - 1.0))
                          for i in range(3)])


def brow_layers(ratio: np.ndarray, alpha: np.ndarray, face_px: float) -> np.ndarray:
    """Single hairs, density and coverage of the reference brows, (h, w, 3).

    The darkening `ratio` is split in two: its smooth part (density) and what is
    left (hairs: below 1 on a hair, above 1 in the gap next to it, 1 on average).
    """
    lum = ratio @ np.array([0.114, 0.587, 0.299], np.float32)
    density = cv2.GaussianBlur(lum, (0, 0), 0.012 * face_px)
    hairs = np.clip(lum / np.maximum(density, 1e-3), 0.4, 1.6)
    cover = np.clip((1.0 - density) / 0.35, 0.0, 1.0)
    return np.dstack([hairs, density, cover]).astype(np.float32)


class BrowEffect(DetailEffect):
    """Eyebrows with single hairs, even density and the reference's brown.

    On top of the face swap (`over_swap`) the brows are already dark and in the
    right shape but smooth, patchy and, in cool light, purple. So only a little
    darkening is added there; the hairs and the color do the work.
    """

    def __init__(self, texture: DetailTexture, color_lab: np.ndarray, ref_skin: np.ndarray | None,
                 strength: float = 1.0, enabled: bool = True):
        super().__init__(texture, strength, enabled)
        self.color_lab = np.asarray(color_lab, np.float32)
        self.ref_skin = ref_skin
        self.over_swap = False
        self.hair_depth = 1.6  # a webcam softens hairs, so they are drawn deeper than in the photo
        self.density = 0.15  # share of the reference darkening added over the swap
        self.color = 0.8

    def _tint(self, live_skin: np.ndarray | None) -> np.ndarray:
        """BGR of the brow color for a gray value of 1."""
        lab = adapt_color(self.color_lab, self.ref_skin, live_skin, chroma=0.3)
        # Cool light would turn brown hair gray or purple; keep most of its own color.
        lab[1:] = np.maximum(lab[1:], 0.8 * self.color_lab[1:])
        lab[1] = min(float(lab[1]), float(self.color_lab[1]) + 1.0)
        bgr = np.maximum(from_lab(lab[None, None])[0, 0], 1.0)
        return bgr / float(bgr @ np.array([0.114, 0.587, 0.299], np.float32))

    def apply(self, crop: np.ndarray, maps: WarpMaps, live_skin: np.ndarray | None = None) -> None:
        """Draw the brows into `crop`, the part of the frame `maps` covers, in place."""
        blend, boost = split_strength(self.strength)
        tex = remap_pyramid(self.texture.pyramid, maps, -0.4, between=True)
        rows = np.flatnonzero(cv2.reduce(tex[..., 3], 1, cv2.REDUCE_MAX)[:, 0] > 0.004)
        if len(rows) == 0:
            return
        y0, y1 = int(rows[0]), int(rows[-1]) + 1
        part = crop[y0:y1]
        hairs, density, cover, alpha = cv2.split(tex[y0:y1])
        alpha = alpha * blend
        depth = self.hair_depth * boost
        shade = cv2.pow(np.maximum(hairs, 0.05), depth) * \
            cv2.pow(np.maximum(density, 0.05), (self.density if self.over_swap else 1.0) * boost)
        shade = 1.0 + alpha * (np.clip(shade, 0.2, 1.12) - 1.0)
        gray = cv2.cvtColor(part, cv2.COLOR_BGR2GRAY).astype(np.float32)
        w = alpha * cover * cover * self.color  # thin edges keep the skin's color
        tint = self._tint(live_skin)
        mixed = [((1.0 - w) * part[..., i] + w * gray * float(tint[i])) * shade for i in range(3)]
        part[:] = cv2.convertScaleAbs(cv2.merge(mixed))
