"""Per-frame processing: track the face, then apply the enabled effects."""

from __future__ import annotations

import time

import cv2
import numpy as np

from facefx.config import COLOR_EFFECTS, EFFECT_NAMES, PICTURE_KEYS, SCULPT_KEYS, SHAPE_SLIDERS, SWAP_KEYS, Config
from facefx.effects.contour import ContourEffect
from facefx.effects.detail import BeardEffect, BrowEffect, DetailEffect
from facefx.effects.eyes import IrisProfile, IrisRecolor
from facefx.effects.hair import HairRecolor
from facefx.effects.lip_color import LipColor
from facefx.effects.picture import PictureAdjust
from facefx.effects.sculpt import Sculpt
from facefx.effects.skin_tone import SkinTone
from facefx.effects.swap import FaceSwap
from facefx.imaging import hex_to_lab
from facefx.mesh import MeshMapper
from facefx.reference import StyleReference, build_reference
from facefx import regions as R
from facefx.regions import face_width
from facefx.shape import ShapeDelta, ShapeMorph, ShapeSliders
from facefx.skin import SkinTracker
from facefx.tracker import AsyncHairMask, FaceTracker, HairSegmenter


class FacePipeline:
    def __init__(self, cfg: Config, mode: str = "image", reference: StyleReference | None = None):
        self.cfg = cfg
        self.tracker = FaceTracker(mode=mode, min_cutoff=cfg.smoothing_min_cutoff, beta=cfg.smoothing_beta)
        # Live video runs the hair model at half size on a worker thread.
        self.segmenter = HairSegmenter(scale=0.5 if mode == "video" else 1.0)
        self._async_hair = AsyncHairMask(self.segmenter) if mode == "video" else None
        self.reference = reference or build_reference(cfg.reference_path, segmenter=self.segmenter,
                                                        source=cfg.source_path)
        ref = self.reference

        self.mapper = MeshMapper(ref.landmarks)
        self.details = {
            "brows": BrowEffect(ref.textures["brows"], ref.brow_lab, ref.skin_lab, cfg.brows.strength, cfg.brows.enabled),
            "marks": DetailEffect(ref.textures["marks"], cfg.marks.strength, cfg.marks.enabled),
        }
        if ref.beard_colors is not None:
            beard = BeardEffect(ref.textures["beard"], ref.beard_colors, cfg.beard.strength, cfg.beard.enabled)
        else:  # no clear stubble in the reference: nothing to add
            beard = DetailEffect(ref.textures["beard"], cfg.beard.strength, False)
        self.details = {"beard": beard, **self.details}

        self.eyes = IrisRecolor(IrisProfile.flat(hex_to_lab("#5f7040")), cfg.eyes.strength,
                                cfg.eyes.enabled and (ref.iris_profile is not None or bool(cfg.eyes.color)))
        self.set_color("eyes", cfg.eyes.color)

        self.hair = None
        if ref.hair_mean is not None or cfg.hair.color:
            self.hair = HairRecolor(np.zeros(3, np.float32), np.ones(3, np.float32), cfg.hair.strength,
                                    cfg.hair.enabled)
            self.hair.strands = ref.strands
            self.set_color("hair", cfg.hair.color)
        self.skin = SkinTracker()

        delta = None
        if ref.source_landmarks is not None:
            delta = ShapeDelta.measure(ref.source_landmarks, ref.landmarks)
        sliders = ShapeSliders(soften=int(cfg.soften), **{name: getattr(cfg, name) for name in SHAPE_SLIDERS})
        self.shape = ShapeMorph(delta, sliders, cfg.shape.strength, cfg.shape.enabled,
                                refresh_every=2 if mode == "video" else 1)
        self.skin_tone = SkinTone(ref.skin_lab, cfg.skin.strength, cfg.skin.enabled and ref.skin_lab is not None) \
            if ref.skin_lab is not None else None
        self.contour = ContourEffect(ref.image, ref.landmarks, cfg.contour.strength, cfg.contour.enabled)
        self.lip_color = LipColor(ref.lip_lab, ref.skin_lab, cfg.lip_color.strength,
                                  cfg.lip_color.enabled and (ref.lip_lab is not None or bool(cfg.lip_color.color)))
        self.picture = PictureAdjust(cfg.picture)
        self.sculpt = Sculpt(cfg.sculpt.strength, cfg.sculpt.enabled, **{k: getattr(cfg, k) for k in SCULPT_KEYS})
        self.swap = FaceSwap(ref.image, ref.landmarks, cfg.swap.strength, cfg.swap.enabled,
                             live=mode == "video", **{k: getattr(cfg, k) for k in SWAP_KEYS})
        for name in ("beard", "lip_color", "skin"):
            if getattr(cfg, name).color:
                self.set_color(name, getattr(cfg, name).color)

        self.bypass = False  # True passes frames through untouched (before/after)
        self.master = 1.0  # scales every effect's strength
        self.timings: dict[str, float] = {}
        self._errors_seen: set[str] = set()

    @property
    def effects(self) -> dict[str, object]:
        out: dict[str, object] = {"eyes": self.eyes, **self.details}
        if self.hair is not None:
            out["hair"] = self.hair
        out["shape"] = self.shape
        if self.skin_tone is not None:
            out["skin"] = self.skin_tone
        out["contour"] = self.contour
        out["lip_color"] = self.lip_color
        out["sculpt"] = self.sculpt
        out["swap"] = self.swap
        return out

    def set_color(self, name: str, color: str) -> None:
        """Set an effect's color: "#RRGGBB", or "" for the reference's own color.

        Works for the eyes, hair, beard, lip_color and skin effects.

        An explicit color is used as given. Colors sampled from the reference
        are adapted to the live skin tone each frame.
        """
        ref = self.reference
        if name == "eyes":
            if color:
                self.eyes.profile, self.eyes.ref_skin = IrisProfile.flat(hex_to_lab(color)), None
            elif ref.iris_profile is not None:
                self.eyes.profile, self.eyes.ref_skin = ref.iris_profile, ref.skin_lab
            self.cfg.eyes.color = color
        elif name == "hair" and self.hair is not None:
            if color:
                mean = hex_to_lab(color)
                # Lighter hair shows more strand contrast, so ask for more spread.
                base = ref.hair_std if ref.hair_std is not None else np.array([8, 3, 4], np.float32)
                self.hair.target_mean = mean
                self.hair.target_std = np.maximum(base, [0.3 * mean[0], 3, 4]).astype(np.float32)
                self.hair.ref_skin = None
            elif ref.hair_mean is not None:
                self.hair.target_mean = np.asarray(ref.hair_mean, np.float32)
                self.hair.target_std = np.asarray(ref.hair_std, np.float32)
                self.hair.ref_skin = ref.skin_lab
            self.cfg.hair.color = color
        elif name == "beard":
            beard = self.details.get("beard")
            if isinstance(beard, BeardEffect):
                beard.set_color(hex_to_lab(color) if color else None)
            self.cfg.beard.color = color
        elif name == "skin" and self.skin_tone is not None:
            self.skin_tone.color_lab = hex_to_lab(color) if color else None
            self.cfg.skin.color = color
        elif name == "lip_color":
            if color:
                self.lip_color.target_lab, self.lip_color.ref_skin = hex_to_lab(color), None
            else:
                self.lip_color.target_lab, self.lip_color.ref_skin = self.reference.lip_lab, ref.skin_lab
            self.cfg.lip_color.color = color

    def apply_config(self, cfg: Config) -> None:
        """Take every value the control panel can change from `cfg` (a saved look)."""
        effects = self.effects
        for name in EFFECT_NAMES:
            e = effects.get(name)
            if e is None:
                continue
            e.enabled = bool(getattr(cfg, name).enabled)
            e.strength = float(getattr(cfg, name).strength)
        for name in COLOR_EFFECTS:
            self.set_color(name, getattr(cfg, name).color)
        for name in SHAPE_SLIDERS:
            setattr(self.shape.sliders, name, float(getattr(cfg, name)))
        self.shape.sliders.soften = int(cfg.soften)
        for key in SCULPT_KEYS:
            setattr(self.sculpt, key, float(getattr(cfg, key)))
        for key in SWAP_KEYS:
            setattr(self.swap, key, float(getattr(cfg, key)))
        for key in PICTURE_KEYS:
            setattr(self.picture, key, float(getattr(cfg.picture, key)))
        self.master = 1.0

    def current_config(self, bake_master: bool = True) -> Config:
        """The config with the pipeline's current switches, strengths and sliders.

        With `bake_master` the overall strength is multiplied into each effect.
        """
        cfg = self.cfg
        effects = self.effects
        for name in EFFECT_NAMES:
            e = effects.get(name)
            if e is None:
                continue
            c = getattr(cfg, name)
            c.enabled = bool(e.enabled)
            c.strength = round(float(e.strength) * (self.master if bake_master else 1.0), 3)
        for name in SHAPE_SLIDERS:
            setattr(cfg, name, round(float(getattr(self.shape.sliders, name)), 3))
        cfg.soften = int(self.shape.sliders.soften)
        for key, value in self.sculpt.values().items():
            setattr(cfg, key, round(value, 3))
        for key in SWAP_KEYS:
            setattr(cfg, key, round(float(getattr(self.swap, key)), 3))
        for key, value in self.picture.values().items():
            setattr(cfg.picture, key, round(value, 3))
        return cfg

    def toggle(self, name: str) -> bool:
        effect = self.effects.get(name)
        if effect is None:
            return False
        effect.enabled = not effect.enabled
        return effect.enabled

    def process(self, frame: np.ndarray, timestamp_ms: int | None = None) -> np.ndarray:
        """Return an edited copy of `frame` (BGR uint8). Never raises on a bad frame."""
        t0 = time.perf_counter()
        landmarks = self.tracker.detect(frame, timestamp_ms)
        return self.edit(frame, landmarks, (time.perf_counter() - t0) * 1000)

    def edit(self, frame: np.ndarray, landmarks: np.ndarray | None, tracking_ms: float = 0.0) -> np.ndarray:
        """`process` for a frame whose face is already tracked (see feed.py)."""
        t0 = time.perf_counter() - tracking_ms / 1000
        self.timings = {"landmarks": tracking_ms}
        if self.bypass:
            return frame.copy()

        out = frame.copy()
        try:
            moved = self._apply(out, landmarks)
            t = time.perf_counter()
            self.picture.apply(out, moved)
            self.timings["picture"] = (time.perf_counter() - t) * 1000
        except Exception as exc:  # keep the call going if one effect fails
            msg = repr(exc)
            if msg not in self._errors_seen:
                self._errors_seen.add(msg)
                print(f"effect error (frame passed through unchanged): {msg}")
            return frame.copy()
        self.timings["total"] = (time.perf_counter() - t0) * 1000
        return out

    def _scaled(self, effect, fn):
        base = effect.strength
        effect.strength = base * self.master
        try:
            return fn()
        finally:
            effect.strength = base

    def _apply(self, out: np.ndarray, landmarks: np.ndarray | None) -> np.ndarray | None:
        """Apply the face effects in place; return the landmarks after the shape warp."""
        t = time.perf_counter()
        # The swap network runs on its own thread while the steps below, which
        # only need the camera picture, get done. It must see that plain picture.
        swapping = None
        if landmarks is not None and self.swap.enabled:
            self.swap.own_eyes = not self.eyes.enabled  # "eyes off" means the user's real eyes
            swapping = self._scaled(self.swap, lambda: self.swap.start(out, landmarks))
        # Skin color and the hair mask come from the unedited frame.
        live_skin = self.skin.update(out, landmarks) if landmarks is not None else self.skin.value
        conf = None
        if self.hair is not None and self.hair.enabled:
            if self._async_hair is not None:
                conf = self._async_hair.update(out, landmarks)
            else:
                conf = self.segmenter.hair_mask(out)
        reshape = self.shape.enabled and self.shape.strength > 0
        maps = bend = None
        moved = landmarks
        if landmarks is not None:
            if reshape:
                moved, bend = self._scaled(self.shape, lambda: self.shape.plan(out.shape, landmarks,
                                                                               over_swap=swapping is not None))
            maps = self._detail_maps(moved, out.shape)
        self.timings["prep"] = (time.perf_counter() - t) * 1000

        t = time.perf_counter()
        if swapping is not None:
            self._scaled(self.swap, lambda: self.swap.finish(out, swapping))
        self.timings["swap"] = (time.perf_counter() - t) * 1000

        t = time.perf_counter()
        # Then the shape warp; every later effect uses the moved landmarks.
        if landmarks is not None and reshape:
            self.shape.warper.draw(out, bend)
            landmarks = moved
        self.timings["shape"] = (time.perf_counter() - t) * 1000

        t = time.perf_counter()
        # Hair goes before skin tone: the hair effect tells skin from hair by
        # the live skin color, which the skin tone effect changes.
        if conf is not None:
            # Over the swap the brows have their own color, a little darker than the hair.
            if landmarks is not None and self.details["brows"].enabled and swapping is None:
                conf = _with_brows(conf, landmarks, out.shape)
            self._scaled(self.hair, lambda: self.hair.apply(out, conf, live_skin, landmarks))
        if landmarks is not None and self.skin_tone is not None and self.skin_tone.enabled:
            self._scaled(self.skin_tone, lambda: self.skin_tone.apply(out, landmarks, live_skin))
        self.timings["color"] = (time.perf_counter() - t) * 1000

        if landmarks is None:
            return None

        t = time.perf_counter()
        active, use_contour = self._active_details()
        if maps is not None:
            x0, y0, x1, y1 = maps.box
            crop = out[y0:y1, x0:x1]
            factor = None
            if use_contour:
                fw = face_width(landmarks)
                shade = self._scaled(self.contour, lambda: self.contour.factor(maps, crop, fw))
                factor = cv2.merge([shade, shade, shade])
            brows = self.details["brows"]
            for e in active:
                if e is brows:
                    continue
                part = self._scaled(e, lambda e=e: e.factor(maps, live_skin))
                factor = part if factor is None else cv2.multiply(factor, part)
            # convertScaleAbs rounds and saturates to uint8 in one pass.
            if factor is not None:
                out[y0:y1, x0:x1] = cv2.convertScaleAbs(cv2.multiply(crop, factor, dtype=cv2.CV_32F))
            if brows in active:
                brows.over_swap = swapping is not None
                self._scaled(brows, lambda: brows.apply(crop, maps, live_skin))
        if self.sculpt.enabled:
            self._scaled(self.sculpt, lambda: self.sculpt.apply(out, landmarks))
        self.timings["detail"] = (time.perf_counter() - t) * 1000

        t = time.perf_counter()
        if self.eyes.enabled:
            self._scaled(self.eyes, lambda: self.eyes.apply(out, landmarks, live_skin))
        if self.lip_color.enabled and self.lip_color.strength > 0:
            self._scaled(self.lip_color, lambda: self.lip_color.apply(out, landmarks, live_skin))
        self.timings["eyes"] = (time.perf_counter() - t) * 1000
        return landmarks

    def _active_details(self) -> tuple[list, bool]:
        active = [e for e in self.details.values() if e.enabled and e.strength > 0]
        return active, self.contour.enabled and self.contour.strength > 0

    def _detail_maps(self, landmarks: np.ndarray, shape):
        """The mesh warp for the active texture effects, or None when there are none."""
        active, use_contour = self._active_details()
        tri_sets = [e.texture.tri_ids for e in active] + ([self.contour.tri_ids] if use_contour else [])
        if not tri_sets:
            return None
        return self.mapper.compute(landmarks, shape, np.unique(np.concatenate(tri_sets)))

    def close(self) -> None:
        if self._async_hair is not None:
            self._async_hair.close()
        self.tracker.close()
        self.segmenter.close()


def _with_brows(conf: np.ndarray, landmarks: np.ndarray, frame_shape) -> np.ndarray:
    """Add the eyebrows to the hair mask so they take the same hair color."""
    ch, cw = conf.shape[:2]
    scale = np.array([cw / frame_shape[1], ch / frame_shape[0]], np.float32)
    brows = np.zeros((ch, cw), np.float32)
    for idx in (R.RIGHT_BROW, R.LEFT_BROW):
        pts = np.round(landmarks[idx, :2] * scale).astype(np.int32)
        cv2.fillPoly(brows, [cv2.convexHull(pts)], 0.9)
    k = max(int(0.01 * R.face_width(landmarks) * scale[0]), 1) * 2 + 1
    brows = cv2.GaussianBlur(brows, (k, k), 0)
    return np.maximum(conf.astype(np.float32), brows)
