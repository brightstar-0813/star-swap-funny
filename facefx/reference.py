"""Read the reference photo once and extract everything the effects need."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from facefx import regions as R
from facefx.effects.detail import BeardColors, DetailTexture, detail_ratio, brow_layers
from facefx.effects.eyes import IrisProfile, sample_iris_profile
from facefx.effects.hair import StrandMap, sample_hair_lab
from facefx.effects.lip_color import sample_lip_lab
from facefx.imaging import feather, fill_poly_mask, imread, to_lab
from facefx.skin import sample_skin_lab
from facefx.tracker import FaceTracker, HairSegmenter


@dataclass
class StyleReference:
    image: np.ndarray
    landmarks: np.ndarray
    iris_profile: IrisProfile | None
    skin_lab: np.ndarray | None
    hair_mean: np.ndarray | None
    hair_std: np.ndarray | None
    textures: dict[str, DetailTexture]
    alphas: dict[str, np.ndarray]  # kept for the debug view
    ratios: dict[str, np.ndarray]
    source_landmarks: np.ndarray | None = None  # the user's neutral photo, for the shape morph
    beard_colors: BeardColors | None = None
    strands: StrandMap | None = None  # hair texture of the user's own photo
    lip_lab: np.ndarray | None = None
    brow_lab: np.ndarray | None = None  # eyebrow hairs


def _poly(lm: np.ndarray, idx: list[int]) -> np.ndarray:
    return lm[idx, :2]


def _dilate(mask: np.ndarray, px: float) -> np.ndarray:
    k = max(3, int(round(px)) * 2 + 1)
    return cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))


def build_reference(path: str | Path, tracker: FaceTracker | None = None,
                    segmenter: HairSegmenter | None = None, source: str | Path | None = None) -> StyleReference:
    img = imread(path)
    own_tracker = tracker is None
    tracker = tracker or FaceTracker(mode="image")
    source_lm = source_img = None
    try:
        lm = tracker.detect(img)
        if source is not None and Path(source).exists():
            source_img = imread(source)
            source_lm = tracker.detect(source_img)
    finally:
        if own_tracker:
            tracker.close()
    if lm is None:
        raise ValueError(f"no face found in reference image {path}")

    own_seg = segmenter is None
    segmenter = segmenter or HairSegmenter()
    try:
        hair_conf = segmenter.hair_mask(img)
        strands = None
        if source_lm is not None:
            strands = StrandMap(source_img, segmenter.hair_mask(source_img), source_lm)
    finally:
        if own_seg:
            segmenter.close()

    h, w = img.shape[:2]
    fw = R.face_width(lm)
    shape = (h, w)

    lips = _dilate(fill_poly_mask(shape, [_poly(lm, R.LIPS_OUTER)]), 0.004 * fw)
    eyes = _dilate(fill_poly_mask(shape, [_poly(lm, R.RIGHT_EYE), _poly(lm, R.LEFT_EYE)]), 0.03 * fw)
    brows_core = fill_poly_mask(shape, [_poly(lm, R.RIGHT_BROW), _poly(lm, R.LEFT_BROW)])
    oval = fill_poly_mask(shape, [_poly(lm, R.FACE_OVAL)])
    not_hair = 1.0 - np.clip(hair_conf * 1.5, 0, 1)

    beard = fill_poly_mask(shape, [_poly(lm, R.BEARD)])
    # The face mesh ends at the jaw line; fade the beard out just inside it so
    # it never stops at a hard edge.
    oval_core = cv2.erode(oval, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(0.04 * fw) | 1,) * 2))
    beard_alpha = feather(beard * oval_core, 0.015 * fw) * (1.0 - feather(lips, 0.004 * fw))

    brows = _dilate(brows_core, 0.025 * fw)
    brows_alpha = feather(brows, 0.012 * fw) * (1.0 - eyes)

    # Nostrils: an ellipse spanning the nose base, from the tip down to the lip.
    nose = np.zeros(shape, np.float32)
    nose_c = lm[[R.NOSE_TIP, R.SUBNASALE, R.NOSE_BASE_RIGHT, R.NOSE_BASE_LEFT], :2].mean(0)
    nose_w = np.linalg.norm(lm[R.NOSE_BASE_LEFT, :2] - lm[R.NOSE_BASE_RIGHT, :2])
    nose_h = np.linalg.norm(lm[R.SUBNASALE, :2] - lm[R.NOSE_TIP, :2])
    cv2.ellipse(nose, (round(nose_c[0]), round(nose_c[1])), (round(0.85 * nose_w), round(1.3 * nose_h)),
                0, 0, 360, 1.0, -1)
    eyes_wide = _dilate(eyes, 0.04 * fw)

    oval_inner = cv2.erode(oval, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    marks = oval_inner * (1 - beard) * (1 - brows) * (1 - eyes_wide) * (1 - lips) * (1 - nose) * not_hair
    marks_alpha = feather(marks, 0.01 * fw)

    ratios = {
        "beard": _beard_ratio(img, fw),
        "brows": detail_ratio(img, kernel_px=0.09 * fw, deadzone=0.05),
        "marks": detail_ratio(img, kernel_px=0.025 * fw, deadzone=0.06, spot_px=0.007 * fw),
    }
    alphas = {"beard": beard_alpha, "brows": brows_alpha, "marks": marks_alpha}
    textures = {name: DetailTexture.build(name, ratios[name], alphas[name], lm) for name in ("brows", "marks")}
    # The hairs themselves: the darkest pixels inside the brows.
    dark = ratios["brows"] @ _LUMA
    in_brow = brows_core > 0.5
    brow_lab = to_lab(img)[in_brow & (dark < np.percentile(dark[in_brow], 35))].mean(axis=0).astype(np.float32)
    textures["brows"] = DetailTexture.build("brows", brow_layers(ratios["brows"], brows_alpha, fw), brows_alpha, lm)
    skin_lab = sample_skin_lab(img, lm)
    beard_cover, beard_colors = _beard_layers(img, ratios["beard"], beard_alpha, skin_lab, fw)
    textures["beard"] = DetailTexture.build("beard", beard_cover, beard_alpha, lm)

    hair_stats = sample_hair_lab(img, hair_conf)
    return StyleReference(
        image=img,
        landmarks=lm,
        iris_profile=sample_iris_profile(img, lm),
        lip_lab=sample_lip_lab(img, lm),
        brow_lab=brow_lab,
        skin_lab=skin_lab,
        beard_colors=beard_colors,
        source_landmarks=source_lm,
        strands=strands,
        hair_mean=None if hair_stats is None else hair_stats[0],
        hair_std=None if hair_stats is None else hair_stats[1],
        textures=textures,
        alphas=alphas,
        ratios=ratios,
    )


def _beard_ratio(img: np.ndarray, fw: float) -> np.ndarray:
    """Stubble darkening with round spots (moles, pimples) taken out.

    The marks effect already carries the spots. Left in the beard texture they
    would be darkened again by the beard strength and look like a rash.
    """
    ratio = detail_ratio(img, kernel_px=0.035 * fw, deadzone=0.05)
    spots = detail_ratio(img, kernel_px=0.035 * fw, deadzone=0.0, spot_px=0.009 * fw)
    spots = cv2.erode(spots, None, iterations=max(1, int(0.003 * fw)))  # cover the spot rims too
    return np.minimum(ratio / np.maximum(spots, 0.2), 1.0).astype(np.float32)


_LUMA = np.array([0.114, 0.587, 0.299], np.float32)  # BGR


def _beard_layers(img: np.ndarray, ratio: np.ndarray, alpha: np.ndarray, skin_lab: np.ndarray | None,
                  fw: float) -> tuple[np.ndarray, BeardColors | None]:
    """Hair and shadow coverage maps (h, w, 2) and the beard's colors.

    Hair coverage is how far each pixel is from the skin between the hairs
    toward a full hair. Shadow coverage is the local hair density, smoothed,
    so the shadow fades out where the beard thins at its edges.
    """
    lum = ratio @ _LUMA
    core = alpha > 0.6
    colors = None
    contrast = 0.5
    if skin_lab is not None and core.sum() > 200:
        strands = core & (lum < np.percentile(lum[core], 8))
        between = core & (lum > 0.97)
        if strands.sum() > 20 and between.sum() > 20:
            lab = to_lab(img)
            base = np.median(lab[between], axis=0)
            hair = lab[strands].mean(axis=0)
            f = img.astype(np.float32)
            contrast = float(np.clip((f[strands] @ _LUMA).mean() / max((f[between] @ _LUMA).mean(), 1.0), 0.1, 0.9))
            colors = BeardColors(skin_lab.astype(np.float32), base.astype(np.float32),
                                 hair.astype(np.float32), contrast)
    hair_cover = np.clip((1.0 - lum) / (1.0 - contrast), 0.0, 1.0).astype(np.float32)
    density = cv2.GaussianBlur(hair_cover, (0, 0), 0.02 * fw)
    top = np.percentile(density[core], 90) if core.any() else 1.0
    shadow = np.sqrt(np.clip(density / max(float(top), 1e-3), 0.0, 1.0))
    return np.dstack([hair_cover, shadow]).astype(np.float32), colors


def debug_view(ref: StyleReference) -> np.ndarray:
    """Reference image with each effect's alpha tinted, plus the combined darkening."""
    img = ref.image.astype(np.float32)
    tint = {"beard": (0, 0, 255), "brows": (0, 255, 0), "marks": (255, 0, 0)}
    over = img.copy()
    for name, color in tint.items():
        a = ref.alphas[name][..., None] * 0.45
        over = over * (1 - a) + np.array(color, np.float32) * a
    for p in ref.landmarks[:, :2]:
        cv2.circle(over, (int(p[0]), int(p[1])), 1, (255, 255, 255), -1)
    dark = np.ones_like(img)
    for name in tint:
        a = ref.alphas[name][..., None]
        dark *= 1 - a + a * ref.ratios[name]
    dark_view = (dark * 255).clip(0, 255)
    return np.hstack([over, dark_view]).astype(np.uint8)
