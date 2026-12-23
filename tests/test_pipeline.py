"""End-to-end checks on Original.jpg with target.png as the reference."""

from pathlib import Path

import numpy as np
import pytest

from facefx import regions as R
from facefx.config import Config
from facefx.effects.eyes import EYES, _EyeGeometry
from facefx.imaging import imread, to_lab, weighted_stats
from facefx.pipeline import FacePipeline

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def run():
    pipeline = FacePipeline(Config(), mode="image")
    src = imread(ROOT / "Original.jpg")
    out = pipeline.process(src)
    lm = pipeline.tracker.detect(src)
    yield src, out, lm, pipeline
    pipeline.close()


def _box_mean_l(img, center, half):
    x, y = int(center[0]), int(center[1])
    return float(to_lab(img[y - half:y + half, x - half:x + half])[..., 0].mean())


def test_background_is_untouched(run):
    src, out, _, _ = run
    assert np.array_equal(src[:100, :100], out[:100, :100])
    assert np.array_equal(src[:100, -100:], out[:100, -100:])


def test_irises_get_lighter(run):
    src, out, lm, _ = run
    for eye_idx, c, ring in EYES:
        g = _EyeGeometry(lm, eye_idx, c, ring, src.shape)
        w = g.eye * g.iris * g.outside_pupil
        before = weighted_stats(to_lab(src[g.slices]), w)[0][0]
        after = weighted_stats(to_lab(out[g.slices]), w)[0][0]
        assert after > before + 3, (before, after)


def test_chin_gets_darker_from_beard(run):
    # Other effects lighten the skin, so compare with the beard switched off.
    src, out, lm, pipeline = run
    beard = pipeline.effects["beard"]
    beard.enabled = False
    try:
        no_beard = pipeline.process(src)
    finally:
        beard.enabled = True
    chin = 0.6 * lm[152, :2] + 0.4 * lm[17, :2]
    assert _box_mean_l(out, chin, 12) < _box_mean_l(no_beard, chin, 12) - 2


def test_skin_gets_lighter(run):
    src, out, lm, _ = run
    cheek = lm[R.FACE_LEFT_EDGE, :2] * 0.6 + lm[R.NOSE_TIP, :2] * 0.4
    assert _box_mean_l(out, cheek, 10) > _box_mean_l(src, cheek, 10) + 3


def test_lips_are_left_alone(run):
    src, out, lm, _ = run
    lip = 0.5 * (lm[14, :2] + lm[17, :2])  # middle of the lower lip
    assert abs(_box_mean_l(out, lip, 3) - _box_mean_l(src, lip, 3)) < 2


def test_hair_turns_lighter_and_warmer(run):
    src, out, _, pipeline = run
    hair = pipeline.segmenter.hair_mask(src) > 0.9
    assert hair.sum() > 1000
    before, after = to_lab(src)[hair].mean(0), to_lab(out)[hair].mean(0)
    assert after[0] > before[0] + 2, (before, after)
    assert after[2] > before[2], (before, after)  # more yellow, i.e. browner


def test_frame_without_face_passes_through(run):
    *_, pipeline = run
    blank = np.full((360, 640, 3), 180, np.uint8)
    assert np.array_equal(pipeline.process(blank), blank)


def test_bypass_returns_input(run):
    src, *_, pipeline = run
    pipeline.bypass = True
    try:
        assert np.array_equal(pipeline.process(src), src)
    finally:
        pipeline.bypass = False


def test_color_can_change_while_running(run):
    src, _, _, pipeline = run
    before = pipeline.hair.target_mean.copy()
    pipeline.set_color("hair", "#c9ac74")
    try:
        assert pipeline.hair.target_mean[0] > before[0] + 20  # blond is much lighter
        assert pipeline.cfg.hair.color == "#c9ac74"
    finally:
        pipeline.set_color("hair", "")
    assert np.allclose(pipeline.hair.target_mean, before)


def test_beard_does_not_turn_the_chin_orange(run):
    # Stubble darkens skin and takes some red out of it. Multiplying warm skin
    # by a darkening ratio keeps its color and reads as an orange smear.
    src, out, lm, pipeline = run
    beard = pipeline.effects["beard"]
    beard.enabled = False
    try:
        no_beard = pipeline.process(src)
    finally:
        beard.enabled = True
    x, y = (0.6 * lm[152, :2] + 0.4 * lm[17, :2]).astype(int)
    with_lab = to_lab(out[y - 12:y + 12, x - 12:x + 12]).reshape(-1, 3).mean(0)
    without_lab = to_lab(no_beard[y - 12:y + 12, x - 12:x + 12]).reshape(-1, 3).mean(0)
    assert np.hypot(*with_lab[1:]) < np.hypot(*without_lab[1:])


def test_beard_gains_only_darken():
    from facefx.effects.detail import BeardColors, BeardEffect, DetailTexture
    colors = BeardColors(np.array([63.7, 16.2, 17.6], np.float32), np.array([46.8, 12.6, 18.4], np.float32),
                         np.array([23.2, 9.1, 13.3], np.float32), 0.5)
    tex = DetailTexture("beard", [np.zeros((4, 4, 3), np.float32)], np.zeros(0, np.int32))
    beard = BeardEffect(tex, colors)
    for skin in ([49.4, 17.8, 23.8], [70.0, 10.0, 12.0], [35.0, 20.0, 30.0]):
        g_base, g_hair = beard.gains(np.array(skin, np.float32))
        assert np.all(g_base <= 1.0) and np.all(g_base > 0.4)
        assert np.all(g_hair <= 1.0) and np.all(g_hair > 0.1)


def test_iris_rim_gets_darker_than_its_middle(run):
    # The edge pixels are part sclera, so they start out lighter than the
    # middle. A lifted edge reads as a pale ring; the rim must lose ground.
    src, out, lm, _ = run

    def rim_minus_middle(img, g):
        crop = to_lab(img[g.slices])[..., :1]
        inside = g.eye * g.iris
        middle = weighted_stats(crop, inside * (np.abs(g.d - 0.6) < 0.1))[0][0]
        rim = weighted_stats(crop, inside * (np.abs(g.d - 0.92) < 0.05))[0][0]
        return rim - middle

    for eye_idx, c, ring in EYES:
        g = _EyeGeometry(lm, eye_idx, c, ring, src.shape)
        before, after = rim_minus_middle(src, g), rim_minus_middle(out, g)
        assert after < before - 2, (before, after)


def test_hair_edge_matte_finds_strands_on_light_background():
    from facefx.effects.hair import HairRecolor
    size = 100
    L = np.full((size, size), 80.0, np.float32)
    mask = np.zeros((size, size), np.float32)
    mask[60:, :] = 1.0
    L[60:, :] = 12.0
    L[50:60, 50] = 12.0  # a strand sticking out of the mask
    matte = HairRecolor._edge_matte(L, mask, 12.0, size)
    assert matte[54, 50] > 0.5 and matte[57, 50] > 0.8
    assert matte[54, 20] < 0.05  # background next to it
    assert matte[5, 50] < 0.05  # far from the hair
    dark = np.where(L > 50, 18.0, L).astype(np.float32)  # dark wall: cannot tell
    assert HairRecolor._edge_matte(dark, mask, 12.0, size).max() < 0.05
