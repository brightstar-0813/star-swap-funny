"""End-to-end checks on Original.jpg with target.png as the reference."""

from pathlib import Path

import cv2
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


def test_beard_stays_off_the_lips(run):
    # Lip color and skin tone may move the lips toward the reference's, but not past them.
    src, out, lm, pipeline = run
    lip = 0.5 * (lm[14, :2] + lm[17, :2])  # middle of the lower lip
    beard = pipeline.effects["beard"]
    beard.enabled = False
    try:
        no_beard = pipeline.process(src)
    finally:
        beard.enabled = True
    after = _box_mean_l(out, lip, 3)
    assert abs(after - _box_mean_l(no_beard, lip, 3)) < 0.5
    before, target = _box_mean_l(src, lip, 3), pipeline.lip_color.target_lab[0]
    assert min(before, target) - 2 < after < max(before, target) + 2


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


def test_hair_share_follows_strands_and_skips_the_wall():
    from facefx.effects.hair import HairRecolor
    size = 100
    luma = np.full((size, size), 150.0, np.float32)
    conf = np.zeros((size, size), np.float32)
    conf[60:, :] = 1.0
    luma[60:, :] = 12.0
    luma[56:60, 50] = 12.0  # a strand sticking out of the mask
    share = HairRecolor._hair_share(luma, conf, 12.0, 100.0)
    assert share[90, 50] > 0.95 and share[59, 50] > 0.3
    assert share[58, 20] < 0.02  # wall next to it
    assert share[5, 50] < 0.01  # far from the hair


@pytest.mark.parametrize("black", [0, 3, 12])
def test_near_black_hair_gets_no_color_errors(black):
    """Webcam hair in harsh light: nearly black, blocky, with stray color. It came out green with copper edges."""
    from facefx.effects.hair import HairRecolor
    rng = np.random.default_rng(0)
    skin = np.array([110, 130, 175], np.float32)  # BGR
    mix = np.clip((np.arange(200) - 95) / 10.0, 0, 1)[:, None, None]  # soft hairline
    img = (1 - mix) * black + mix * skin + np.zeros((200, 200, 3))
    blocks = np.kron(rng.integers(0, 6, (25, 25, 3)), np.ones((8, 8, 1)))  # compression color blocks
    img = np.clip(img + blocks * (1 - mix), 0, 255).astype(np.uint8)
    conf = np.repeat(1.0 - np.clip((np.arange(200) - 92) / 12.0, 0, 1)[:, None], 200, 1).astype(np.float32)
    out = img.copy()
    live_skin = to_lab(skin[None, None].astype(np.uint8))[0, 0]
    HairRecolor(np.array([15.6, 3.5, 5.5]), np.array([9.6, 2.3, 3.1]), 1.1,
                ref_skin=np.array([63.7, 16.2, 17.6], np.float32)).apply(out, conf, live_skin)
    d = out.astype(int) - img.astype(int)
    assert d.min() >= 0 and d.max() < 45
    hair = d[:80].reshape(-1, 3)
    assert hair[:, 2].mean() >= hair[:, 1].mean() >= hair[:, 0].mean()  # brown, not green
    assert d[:80].std(axis=(0, 1)).max() < 4  # an even tint: blocks are not magnified
    row = out.mean(axis=(1, 2))
    assert (np.diff(row[85:115]) > -1.0).all()  # dark to light without a line in between


def test_light_hair_has_strands_dark_roots_and_no_glow():
    from facefx.effects.hair import HairRecolor
    rng = np.random.default_rng(0)
    img = np.full((240, 240, 3), 150, np.uint8)
    conf = np.zeros((240, 240), np.float32)
    cv2.circle(conf, (120, 120), 90, 1.0, -1)
    img[conf > 0] = np.clip(8 + 3 * rng.standard_normal((int(conf.sum()), 3)), 0, 255)
    blond = to_lab(np.array([[[0x5c, 0x89, 0xa8]]], np.uint8))[0, 0]
    light = {}
    for name, skin_l in (("bright", 65.0), ("dim", 40.0)):
        out = img.copy()
        HairRecolor(blond, np.array([15.0, 3.0, 4.0]), 1.0).apply(
            out, conf, np.array([skin_l, 12.0, 8.0], np.float32))
        light[name] = to_lab(out)[..., 0]
    middle, rim = light["bright"][100:140, 100:140], light["bright"][115:125, 34:42]
    assert middle.mean() > 40 and rim.mean() < 0.85 * middle.mean()  # roots and edges darker, never a bright rim
    assert light["dim"][100:140, 100:140].mean() < 0.75 * middle.mean()  # follows the room


def test_photo_strands_do_not_carry_the_photo_outline():
    from facefx.effects.hair import StrandMap
    pts = np.zeros((478, 3), np.float32)
    pts[:, 0], pts[:, 1] = np.linspace(100, 300, 478), np.linspace(300, 380, 478)
    pts[R.FACE_LEFT_EDGE, :2], pts[R.FACE_RIGHT_EDGE, :2] = (50, 300), (350, 300)
    img = np.full((400, 400, 3), 200, np.uint8)
    conf = np.zeros((400, 400), np.float32)
    cv2.circle(conf, (200, 150), 110, 1.0, -1)
    img[conf > 0] = 15
    img[145:148, 150:250] = 40  # one strand
    tex = StrandMap(img, conf, pts).texture
    yy, xx = np.mgrid[:tex.shape[0], :tex.shape[1]]
    away = np.abs(yy - 146) > 20
    assert tex.max() > 1.0 and np.abs(tex[away]).max() < 0.2 * tex.max()
