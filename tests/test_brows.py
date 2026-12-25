"""Eyebrow hairs, and leaving the white of the eye alone."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from facefx.effects.detail import BrowEffect, DetailTexture, brow_layers
from facefx.effects.eyes import EYES, IrisProfile, IrisRecolor, _EyeGeometry
from facefx.imaging import from_lab, to_lab
from facefx.mesh import WarpMaps
from facefx.effects.swap import FaceSwap
from facefx.imaging import imread
from facefx.tracker import FaceTracker

BROWN = np.array([25.0, 5.0, 8.0], np.float32)
SKIN = np.array([60.0, 12.0, 18.0], np.float32)
COOL_SKIN = np.array([45.0, 12.0, 4.0], np.float32)


def _brow(strength=1.0):
    h, w = 80, 160
    ratio = np.full((h, w, 3), 0.7, np.float32)
    ratio[:, ::6] = 0.35  # hairs
    alpha = np.zeros((h, w), np.float32)
    alpha[20:60, 20:140] = 1.0
    tex = np.dstack([brow_layers(ratio, alpha, 400.0), alpha]).astype(np.float32)
    effect = BrowEffect(DetailTexture("brows", [tex], np.array([0])), BROWN, SKIN, strength)
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return effect, WarpMaps(gx, gy, (0, 0, w, h), 1.0)


def test_smooth_purple_brow_gets_hairs_and_turns_brown():
    effect, maps = _brow()
    effect.over_swap = True
    purple = from_lab(np.array([[[22.0, 10.0, -12.0]]], np.float32))[0, 0].round().astype(np.uint8)
    crop = np.full((80, 160, 3), purple, np.uint8)
    before = crop.copy()
    effect.apply(crop, maps, COOL_SKIN)
    inside = to_lab(crop[25:55, 30:130])
    assert inside[..., 2].mean() > 0  # yellow side of gray: brown, not purple
    assert inside[..., 0].std() > 2  # hairs
    assert np.array_equal(crop[:18], before[:18]) and np.array_equal(crop[:, :18], before[:, :18])


def test_brow_darkens_less_over_the_swap():
    effect, maps = _brow()
    skin = np.full((80, 160, 3), (90, 110, 150), np.uint8)
    results = []
    for over in (True, False):
        effect.over_swap, crop = over, skin.copy()
        effect.apply(crop, maps, SKIN)
        results.append(crop[25:55, 30:130].mean())
    assert results[1] < results[0] - 5 < skin.mean()


@pytest.fixture(scope="module")
def face():
    src = imread(Path(__file__).resolve().parent.parent / "Original.jpg")
    tracker = FaceTracker()
    landmarks = tracker.detect(src)
    tracker.close()
    return src, landmarks


def test_no_iris_is_painted_on_the_white_of_the_eye(face):
    src, landmarks = face
    white = np.full_like(src, 190)
    out = white.copy()
    IrisRecolor(IrisProfile.flat(np.array([35.0, 0.0, 20.0], np.float32)), 1.0).apply(out, landmarks, SKIN)
    assert np.array_equal(out, white)
    out = src.copy()
    IrisRecolor(IrisProfile.flat(np.array([35.0, 0.0, 20.0], np.float32)), 1.0).apply(out, landmarks, SKIN)
    assert not np.array_equal(out, src)


def test_swap_keeps_camera_grain_neutral(face):
    # cv2.max(image, number) applies to blue only; the kept grain was blue specks.
    class Same:
        def swap(self, patch):
            return cv2.GaussianBlur(patch, (0, 0), 2).astype(np.float32)

    src, landmarks = face
    gray = cv2.cvtColor(cv2.cvtColor(src, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    gray = np.clip(gray + np.random.default_rng(0).integers(-3, 4, gray.shape[:2])[..., None], 0, 255).astype(np.uint8)
    out = gray.copy()
    FaceSwap(src, landmarks, engine=Same(), live_nose=0.0).apply(out, landmarks)
    assert not np.array_equal(out, gray)
    assert np.ptp(out.astype(int), axis=2).max() <= 1


def test_swap_does_not_turn_the_eye_whites_blue(face):
    class Blue:
        def swap(self, patch):
            return np.clip(patch.astype(np.float32) + [40.0, 0.0, -10.0], 0, 255)

    src, landmarks = face
    gray = np.full_like(src, 120)
    out = gray.copy()
    FaceSwap(src, landmarks, engine=Blue()).apply(out, landmarks)
    for eye_idx, _, _ in EYES:
        x, y = landmarks[eye_idx, :2].mean(0).astype(int)
        assert np.ptp(out[y, x].astype(int)) <= 4
    x, y = (0.6 * landmarks[1, :2] + 0.4 * landmarks[234, :2]).astype(int)  # the cheek still changes
    assert int(out[y, x, 0]) - int(out[y, x, 2]) > 25


HAZEL = np.array([30.0, 2.0, 12.0], np.float32)


def _small(face):
    """The photo at webcam size, where an iris is about 10 px wide."""
    src, landmarks = face
    k = 720 / src.shape[0]
    landmarks = landmarks.copy()
    landmarks[:, :2] = (landmarks[:, :2] + 0.5) * k - 0.5
    return cv2.resize(src, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), landmarks


def test_small_iris_is_tinted_without_a_ring_around_a_dot(face):
    # A light ring around a dark middle looks like a doll's eye. The live light
    # and dark must stay: the middle may not fall behind the iris around it.
    src, landmarks = _small(face)
    out = src.copy()
    IrisRecolor(IrisProfile.flat(HAZEL), 1.0).apply(out, landmarks, None)
    for eye_idx, c, ring in EYES:
        g = _EyeGeometry(landmarks, eye_idx, c, ring, src.shape)
        assert g.detail == 0
        before, after = to_lab(src[g.slices]), to_lab(out[g.slices])
        lift = after[..., 0] - before[..., 0]
        level = (np.abs(g.dy) < 0.3 * np.abs(g.dx).max()) & (g.eye > 0.9)
        middle, around = level & (g.d < 0.25), level & (g.d > 0.45) & (g.d < 0.65)
        assert abs(lift[around].mean() - lift[middle].mean()) < 2.5
        zone = (g.eye > 0.9) & (g.d < 0.6)
        assert after[zone][:, 2].mean() > before[zone][:, 2].mean()  # still more hazel


def test_a_closing_eye_gets_no_iris_color(face):
    src, landmarks = _small(face)
    closed = landmarks.copy()
    for eye_idx, _, _ in EYES:
        mid = closed[eye_idx, 1].mean()
        closed[eye_idx, 1] = mid + 0.1 * (closed[eye_idx, 1] - mid)
    out = src.copy()
    IrisRecolor(IrisProfile.flat(HAZEL), 1.0).apply(out, closed, None)
    assert np.array_equal(out, src)


def test_warm_light_does_not_turn_the_iris_amber():
    effect = IrisRecolor(IrisProfile.flat(HAZEL), 1.0, ref_skin=np.array([75.0, 14.0, 7.0], np.float32))
    warm = effect._profile_for(np.array([50.0, 18.0, 24.0], np.float32)).mean
    assert warm[2] <= HAZEL[2] + 4.01 and warm[1] <= HAZEL[1] + 2.01
