"""Iris recolor using the MediaPipe iris landmarks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from facefx import regions as R
from facefx.imaging import fill_poly_mask, from_lab, smoothstep, split_strength, to_lab, weighted_stats
from facefx.skin import adapt_color

SMALL_LIFT = 5.0  # most lightness added to an iris too small to show its pupil
SMALL_LIFT_CHOSEN = 10.0  # the same for a color picked by hand
MAX_WARMING = np.array([2.0, 4.0], np.float32)  # most a, b that warm light may add to the iris
EYES = (
    (R.RIGHT_EYE, R.RIGHT_IRIS_CENTER, R.RIGHT_IRIS_RING),
    (R.LEFT_EYE, R.LEFT_IRIS_CENTER, R.LEFT_IRIS_RING),
)


class _EyeGeometry:
    """Crop box and per-pixel masks for one eye."""

    def __init__(self, landmarks: np.ndarray, eye_idx, center_idx, ring_idx, shape):
        center = landmarks[center_idx, :2]
        radius = float(np.linalg.norm(landmarks[ring_idx, :2] - center, axis=1).mean())
        poly = landmarks[eye_idx, :2]
        h, w = shape[:2]
        lo = np.minimum(poly.min(0), center - radius) - 3
        hi = np.maximum(poly.max(0), center + radius) + 3
        self.x0, self.y0 = int(max(np.floor(lo[0]), 0)), int(max(np.floor(lo[1]), 0))
        self.x1, self.y1 = int(min(np.ceil(hi[0]), w)), int(min(np.ceil(hi[1]), h))
        self.valid = radius >= 1.5 and self.x1 - self.x0 > 2 and self.y1 - self.y0 > 2
        if not self.valid:
            return
        ch, cw = self.y1 - self.y0, self.x1 - self.x0
        yy, xx = np.mgrid[0:ch, 0:cw].astype(np.float32)
        cx, cy = center[0] - self.x0, center[1] - self.y0
        self.dx, self.dy = xx - cx, yy - cy
        self.d = np.hypot(self.dx, self.dy) / radius  # 1.0 at the iris edge
        self.eye = fill_poly_mask((ch, cw), [poly], offset=(self.x0, self.y0))
        # A small iris blurs into the white of the eye at its edge; keep inside it.
        edge0, edge1 = (0.9, 1.05) if radius >= 7 else (0.72, 0.9)
        if radius < 12:
            edge0 -= 0.12  # softer edge: the camera blurs it too
        self.iris = 1.0 - smoothstep(edge0, edge1, self.d)
        # The outer band of the visible iris, 0 inside and 1 at the mask edge.
        self.rim = smoothstep(edge0 - 0.2, edge1 - 0.1, self.d)
        # Distance under the upper lid, in iris radii. The lid's shadow follows the
        # lid itself: on a narrow eye the top of the iris circle is hidden behind it.
        inside = self.eye > 0.5
        top = np.where(inside.any(0), inside.argmax(0), 0).astype(np.float32)
        self.under_lid = (yy - top[None, :]) / radius
        # How far the eye is open at the iris, in iris diameters.
        near = (np.abs(self.dx) < 0.5 * radius)
        self.opening = float((self.eye * near).sum() / max(float(near[0].sum()), 1.0) / (2.0 * radius))
        self.outside_pupil = smoothstep(0.24, 0.48, self.d)
        # A webcam does not resolve the pupil, rim and streaks of a small iris.
        # Drawing them there gives a ring with a black dot, like a doll's eye.
        # 0 = tint only, 1 = large enough to draw them.
        self.detail = float(smoothstep(12.0, 20.0, np.float32(radius)))

    @property
    def slices(self):
        return slice(self.y0, self.y1), slice(self.x0, self.x1)


PROFILE_BINS = np.linspace(0.30, 1.00, 8, dtype=np.float32)  # radius / iris radius


@dataclass
class IrisProfile:
    """Mean LAB color of the iris at each radius, plus its overall spread."""

    radii: np.ndarray  # (n,)
    lab: np.ndarray  # (n, 3)
    std: np.ndarray  # (3,)

    @classmethod
    def flat(cls, lab: np.ndarray, std: np.ndarray | None = None) -> "IrisProfile":
        lab = np.asarray(lab, np.float32)
        n = len(PROFILE_BINS)
        ramp = 1.0 - 0.3 * np.clip((PROFILE_BINS - 0.72) / 0.28, 0, 1)  # darker rim
        prof = np.tile(lab, (n, 1))
        prof[:, 0] *= ramp
        return cls(PROFILE_BINS.copy(), prof, np.array([8, 3, 4], np.float32) if std is None else std)

    @property
    def mean(self) -> np.ndarray:
        return self.lab.mean(axis=0)

    def shifted(self, delta_lab: np.ndarray, l_scale: float = 1.0) -> "IrisProfile":
        lab = self.lab.copy()
        lab[:, 0] *= l_scale
        lab[:, 1:] += delta_lab[1:]
        return IrisProfile(self.radii, lab, self.std)


def sample_iris_profile(img_bgr: np.ndarray, landmarks: np.ndarray) -> IrisProfile | None:
    """Radial LAB profile of both irises, excluding pupil, sclera and highlights."""
    labs, ds, wts = [], [], []
    for eye_idx, c, ring in EYES:
        g = _EyeGeometry(landmarks, eye_idx, c, ring, img_bgr.shape)
        if not g.valid:
            continue
        lab = to_lab(img_bgr[g.slices])
        w = g.eye * g.iris * g.outside_pupil
        stats = weighted_stats(lab, w)
        if stats is None:
            continue
        w = w * (1.0 - smoothstep(stats[0][0] + 15, stats[0][0] + 30, lab[..., 0]))
        labs.append(lab.reshape(-1, 3))
        ds.append(g.d.reshape(-1))
        wts.append(w.reshape(-1))
    if not labs:
        return None
    lab, d, w = np.concatenate(labs), np.concatenate(ds), np.concatenate(wts)
    stats = weighted_stats(lab[:, None, :], w)
    if stats is None:
        return None
    half = (PROFILE_BINS[1] - PROFILE_BINS[0])
    prof = []
    for r in PROFILE_BINS:
        wb = w * (np.abs(d - r) <= half)
        sb = weighted_stats(lab[:, None, :], wb)
        prof.append(stats[0] if sb is None or wb.sum() < 5 else sb[0])
    return IrisProfile(PROFILE_BINS.copy(), np.array(prof, np.float32), stats[1])


def _fiber_table(seed: int, bins: int = 256) -> np.ndarray:
    """Smooth random values around the circle, for radial iris streaks."""
    rng = np.random.default_rng(seed)
    v = rng.normal(0, 1, bins)
    k = np.exp(-0.5 * (np.arange(-4, 5) / 1.5) ** 2)
    v = np.convolve(np.concatenate([v[-4:], v, v[:4]]), k / k.sum(), mode="valid")
    return (v / (np.abs(v).max() + 1e-6)).astype(np.float32)


_FIBERS = (_fiber_table(7), _fiber_table(11))


class IrisRecolor:
    """Give each iris the reference iris's radial color profile.

    The live iris keeps its own texture (deviation from its mean, scaled to
    the reference spread). Lightness is shifted, not multiplied, so very dark
    brown irises reach the target without amplifying sensor noise.
    """

    name = "eyes"

    def __init__(self, profile: IrisProfile, strength: float = 0.9, enabled: bool = True,
                 max_lift: float = 16.0, ref_skin: np.ndarray | None = None, fibers: float = 0.12,
                 rim: float = 0.45, lid_shadow: float = 0.5):
        self.profile = profile
        self.strength = strength
        self.enabled = enabled
        self.max_lift = max_lift
        self.ref_skin = ref_skin
        self.fibers = fibers  # depth of the procedural radial streaks, 0 turns them off
        self.rim = rim  # darkening at the iris edge
        self.lid_shadow = lid_shadow  # darkening at the top of the iris

    def _profile_for(self, live_skin: np.ndarray | None) -> IrisProfile:
        if self.ref_skin is None or live_skin is None:
            return self.profile
        target_mean = adapt_color(self.profile.mean, self.ref_skin, live_skin)
        delta = target_mean - self.profile.mean
        # Cool light would carry a hazel iris past gray into teal or blue. It may
        # lose a little of its yellow and none of its red.
        own_yellow = max(float(self.profile.mean[2]), 0.0)
        delta[2] = max(float(delta[2]), -0.15 * own_yellow)
        # Warm light would turn it amber.
        delta[1:] = np.minimum(delta[1:], MAX_WARMING)
        if self.profile.mean[1] > 0:
            delta[1] = max(float(delta[1]), 0.0)
        l_scale = target_mean[0] / max(self.profile.mean[0], 1e-3)
        return self.profile.shifted(delta, l_scale)

    def apply(self, frame: np.ndarray, landmarks: np.ndarray, live_skin: np.ndarray | None = None) -> None:
        """Recolor both irises of `frame` in place."""
        prof = self._profile_for(live_skin)
        for k, (eye_idx, c, ring) in enumerate(EYES):
            g = _EyeGeometry(landmarks, eye_idx, c, ring, frame.shape)
            if not g.valid:
                continue
            crop = frame[g.slices]
            lab = to_lab(crop)
            L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
            region = g.eye * g.iris
            stats = weighted_stats(lab, region * g.outside_pupil)
            if stats is None:
                continue
            # Pixels much brighter than the iris average are sclera or catchlights
            # caught by the circle. Leave them out of the stats and the blend.
            iris_like = 1.0 - smoothstep(stats[0][0] + 12.0, stats[0][0] + 28.0, L)
            stats = weighted_stats(lab, region * g.outside_pupil * iris_like) or stats
            (lm, am, bm), (ls, _, _) = stats
            # A nearly closed eye shows only lashes and shadow.
            open_enough = float(smoothstep(0.22, 0.45, np.float32(g.opening)))
            if open_enough <= 0.0:
                continue
            # On a far sideways look the tracker can leave the iris on the white of
            # the eye. That is as light as the skin; painting it gives a gray disc.
            on_iris = 1.0
            if live_skin is not None:
                on_iris = 1.0 - float(smoothstep(0.55 * live_skin[0], 0.8 * live_skin[0], np.float32(lm)))
                if on_iris <= 0.0:
                    continue

            d = np.clip(g.d, prof.radii[0], prof.radii[-1])
            blend, boost = split_strength(self.strength)
            tl = np.interp(d, prof.radii, prof.lab[:, 0])
            ta = np.interp(d, prof.radii, prof.lab[:, 1])
            tb = np.interp(d, prof.radii, prof.lab[:, 2])
            # Center-to-rim color changes are lost on a small iris; use the average.
            tl = float(prof.mean[0]) + g.detail * (tl - float(prof.mean[0]))
            ta = float(prof.mean[1]) + g.detail * (ta - float(prof.mean[1]))
            tb = float(prof.mean[2]) + g.detail * (tb - float(prof.mean[2]))
            if boost > 1.0:
                # Exaggerate the color change. Lightness gets only a little of
                # the boost: a strongly lifted iris glows like a colored lens.
                tl = lm + (tl - lm) * (1.0 + 0.3 * (boost - 1.0))
                ta = am + (ta - am) * boost
                tb = bm + (tb - bm) * boost

            # Shift lightness without stretching contrast, and by a limited
            # amount: lifting a dark iris far reads as a painted disc.
            small_lift = (SMALL_LIFT if self.ref_skin is not None else SMALL_LIFT_CHOSEN) * boost
            max_lift = min(small_lift, self.max_lift) * (1.0 - g.detail) + self.max_lift * g.detail
            lift = np.clip(tl - lm, -max_lift, max_lift)
            # Pixels at the iris edge are part sclera; lifting them gives a
            # pale ring around the iris.
            lift = lift * (1.0 - 0.7 * g.rim)
            # The pupil stays dark. On a small iris the light comes in from below
            # the lid's shadow instead, so no ring forms around the middle.
            below_lid = smoothstep(0.1, 1.3, g.under_lid)
            new_l = L + lift * (below_lid + g.detail * (g.outside_pupil - below_lid))
            # A real iris has a dark rim (the limbal ring) where it meets the white.
            new_l *= 1.0 - g.detail * self.rim * g.rim
            # The upper lid and lashes shade the top of the iris.
            new_l *= 1.0 - g.detail * self.lid_shadow * (1.0 - smoothstep(0.0, 0.7, g.under_lid))
            if self.fibers > 0 and g.detail > 0:
                # Dark irises have almost no texture of their own to lift, so add
                # faint radial streaks. The angle is taken relative to the eye
                # corners, so the pattern turns with the head.
                corner = landmarks[eye_idx[8], :2] - landmarks[eye_idx[0], :2]
                tilt = np.arctan2(corner[1], corner[0])
                theta = np.arctan2(g.dy, g.dx) - tilt
                table = _FIBERS[k]
                idx = ((theta / (2 * np.pi)) % 1.0 * len(table)).astype(np.int32) % len(table)
                fade = smoothstep(0.3, 0.45, g.d) * (1.0 - smoothstep(0.85, 1.0, g.d))
                new_l = new_l * (1.0 + g.detail * self.fibers * table[idx] * fade)
            # Shaded parts of the iris are less colorful as well as darker.
            depth = np.clip(new_l / max(float(np.mean(lm + lift)), 1.0), 0.25, 1.0)
            depth = depth * (0.8 + 0.2 * g.detail)  # full color on a small dark iris reads as green
            new_a = ta * depth + 0.35 * (a - am)
            new_b = tb * depth + 0.35 * (b - bm)
            recolored = from_lab(np.dstack([new_l, new_a, new_b]).astype(np.float32))

            # The rim stays mostly the live color, darkened: recoloring its
            # half-sclera pixels green gives a pale band around the iris.
            alpha = region * iris_like * (1.0 - 0.75 * g.detail * (1.0 - g.outside_pupil)) * (1.0 - 0.4 * g.rim) * blend * on_iris * open_enough
            alpha = alpha[..., None]
            out = crop.astype(np.float32) * (1.0 - alpha) + recolored * alpha
            frame[g.slices] = np.clip(out, 0, 255).astype(np.uint8)
