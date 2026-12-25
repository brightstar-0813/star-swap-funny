"""The skin fixes for the mask look, and the controls added with them."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from facefx import regions as R
from facefx.config import Config, load_config, save_config
from facefx.effects.lip_color import lip_mask
from facefx.effects.picture import PictureAdjust
from facefx.imaging import imread, to_lab
from facefx.pipeline import FacePipeline
from facefx.shape import ShapeSliders, ShapeWarper
from facefx.skin import sample_skin_lab

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def pipe():
    p = FacePipeline(Config(), mode="image")
    src = imread(ROOT / "Original.jpg")
    yield p, src, p.tracker.detect(src)
    p.close()


def _only(p, name, src):
    state = {k: e.enabled for k, e in p.effects.items()}
    for k, e in p.effects.items():
        e.enabled = k == name
    try:
        return p.process(src)
    finally:
        for k, e in p.effects.items():
            e.enabled = state[k]


def _gain(src, out, center, r):
    x, y = int(center[0]), int(center[1])
    a = src[y - r:y + r, x - r:x + r].astype(np.float32).sum()
    return float(out[y - r:y + r, x - r:x + r].astype(np.float32).sum() / a)


def test_neck_gets_the_same_skin_lift_as_the_face(pipe):
    # A face lightened over an unchanged neck looks like a mask.
    p, src, lm = pipe
    out = _only(p, "skin", src)
    fw = R.face_width(lm)
    r = int(0.03 * fw)
    cheek = _gain(src, out, 0.55 * lm[R.NOSE_TIP, :2] + 0.45 * lm[R.FACE_RIGHT_EDGE, :2], r)
    neck = _gain(src, out, lm[152, :2] + [0, 0.25 * fw], r)
    assert cheek > 1.1
    assert abs(neck - cheek) < 0.05, (cheek, neck)
    assert _gain(src, out, (30, 30), 20) == pytest.approx(1.0)  # the wall


def test_shape_warp_keeps_skin_texture(pipe):
    _, src, lm = pipe
    target = lm.copy()
    target[:, :2] += ShapeSliders(nose_width=-0.1, face_width=-0.08).offsets(lm).astype(np.float32)
    out = ShapeWarper().warp(src, lm, target)
    c = (0.55 * lm[R.NOSE_TIP, :2] + 0.45 * lm[R.FACE_RIGHT_EDGE, :2]).astype(int)
    r = int(0.06 * R.face_width(lm))

    def hf(img):
        g = cv2.cvtColor(img[c[1] - r:c[1] + r, c[0] - r:c[0] + r], cv2.COLOR_BGR2GRAY).astype(np.float32)
        return float((g - cv2.GaussianBlur(g, (0, 0), 1.5)).std())

    assert hf(out) > 0.93 * hf(src)


def test_new_shape_sliders_move_the_right_way(pipe):
    _, _, lm = pipe
    off = ShapeSliders(brow_height=0.2, soften=0).offsets(lm)
    assert off[R.RIGHT_BROW, 1].mean() < -2 and np.abs(off[R.FACE_OVAL]).max() == 0
    off = ShapeSliders(eye_tilt=0.2).offsets(lm)
    assert off[33, 1] < -2 and off[263, 1] < -2  # outer corners up
    assert off[133, 1] > 2 and off[362, 1] > 2  # inner corners down
    off = ShapeSliders(cheekbones=0.1).offsets(lm)
    assert off[R.FACE_LEFT_EDGE, 0] < -2 and off[R.FACE_RIGHT_EDGE, 0] > 2
    off = ShapeSliders(face_length=0.1).offsets(lm)
    assert off[152, 1] > 5 and off[10, 1] == 0


def test_picture_at_zero_changes_nothing_and_each_setting_works(pipe):
    _, src, lm = pipe
    pic = PictureAdjust()
    frame = src.copy()
    pic.apply(frame, lm)
    assert np.array_equal(frame, src)
    pic.brightness = 0.5
    frame = src.copy(); pic.apply(frame, lm)
    assert frame.mean() > src.mean() + 5
    pic.brightness, pic.saturation = 0.0, -1.0
    frame = src.copy(); pic.apply(frame, lm)
    assert np.abs(frame[..., 2].astype(int) - frame[..., 0]).max() <= 2  # gray
    pic.saturation, pic.warmth = 0.0, 0.8
    frame = src.copy(); pic.apply(frame, lm)
    assert frame[..., 2].mean() > src[..., 2].mean() and frame[..., 0].mean() < src[..., 0].mean()


def test_skin_detail_stays_inside_the_face(pipe):
    _, src, lm = pipe
    for value in (-0.8, 0.8):
        pic = PictureAdjust()
        pic.skin_detail = value
        frame = src.copy()
        pic.apply(frame, lm)
        assert np.array_equal(frame[:150], src[:150])  # wall above the head
        assert not np.array_equal(frame, src)


def test_lip_color_changes_only_the_lips(pipe):
    p, src, lm = pipe
    p.set_color("lip_color", "#a3303b")
    p.lip_color.strength = 1.0
    try:
        out = _only(p, "lip_color", src)
    finally:
        p.set_color("lip_color", "")
        p.lip_color.strength = Config().lip_color.strength
    m = lip_mask(src.shape[:2], lm)
    changed = np.abs(out.astype(int) - src).sum(2) > 3
    assert changed[m > 0.9].mean() > 0.8
    assert changed[m == 0].mean() < 0.002


def test_lip_mask_leaves_out_an_open_mouth(pipe):
    _, src, lm = pipe
    opened = lm.copy()
    lower = [i for i in R.LIPS_INNER if lm[i, 1] > lm[R.LIPS_INNER, 1].mean()]
    lower_outer = [i for i in R.LIPS_OUTER if lm[i, 1] > lm[R.LIPS_OUTER, 1].mean()]
    gap = 0.12 * R.face_width(lm)
    opened[lower + lower_outer, 1] += gap
    m = lip_mask(src.shape[:2], opened)
    c = opened[R.LIPS_INNER, :2].mean(0).astype(int)
    assert m[c[1], c[0]] < 0.05
    assert m.max() > 0.9


def test_beard_color_moves_the_beard_toward_it(pipe):
    p, src, lm = pipe
    chin = (0.6 * lm[152, :2] + 0.4 * lm[17, :2]).astype(int)

    def chin_lab(img):
        return to_lab(img[chin[1] - 12:chin[1] + 12, chin[0] - 12:chin[0] + 12]).reshape(-1, 3).mean(0)

    target = chin_lab(_only(p, "beard", src))
    p.set_color("beard", "#9c6b3c")  # ginger
    try:
        ginger = chin_lab(_only(p, "beard", src))
    finally:
        p.set_color("beard", "")
    assert ginger[2] > target[2] + 1  # more yellow
    assert ginger[0] > target[0]  # lighter than the dark target stubble


def test_saved_look_loads_back(pipe, tmp_path):
    p, src, _ = pipe
    p.shape.sliders.cheekbones = 0.12
    p.picture.warmth = 0.3
    p.set_color("beard", "#9c6b3c")
    p.effects["eyes"].strength = 1.7
    path = save_config(p.current_config(bake_master=True), tmp_path / "party.toml")
    p.apply_config(Config())  # back to defaults
    assert p.shape.sliders.cheekbones == Config().cheekbones and p.picture.warmth == 0 and p.cfg.beard.color == ""
    p.apply_config(load_config(path))
    assert p.shape.sliders.cheekbones == pytest.approx(0.12)
    assert p.picture.warmth == pytest.approx(0.3)
    assert p.cfg.beard.color == "#9c6b3c"
    assert p.effects["eyes"].strength == pytest.approx(1.7)
    p.apply_config(Config())


def test_fine_sliders_move_their_points(pipe):
    _, _, lm = pipe

    def off(**kw):
        return ShapeSliders(soften=0, **kw).offsets(lm)

    o = off(upper_lid=0.2)
    assert o[159, 1] < -1 and o[386, 1] < -1 and abs(o[145, 1]) < 1e-9  # upper lids up, lower stay
    o = off(lower_lid=0.2)
    assert o[145, 1] > 1 and abs(o[159, 1]) < 1e-9
    o = off(inner_corner=0.3)
    assert o[133, 0] > 1 and o[362, 0] < -1  # inner corners toward the nose
    o = off(eye_spacing=0.1)
    assert o[33, 0] < -1 and o[263, 0] > 1 and o[R.RIGHT_IRIS_CENTER, 0] < -1
    o = off(brow_arch=0.3)
    right = np.asarray(R.RIGHT_BROW)
    assert o[right, 1].min() < -1 and o[55, 1] > o[right, 1].min()  # the inner end rises least
    o = off(brow_inner=0.3)
    assert o[55, 1] < o[46, 1]  # inner end rises more than the outer end
    o = off(bridge_width=-0.3)
    assert abs(o[R.NOSE_BASE_RIGHT, 0]) < abs(o[193, 0]) + 1e-9 or abs(o[R.NOSE_BASE_RIGHT, 0]) < 0.5
    o = off(nostril_width=-0.2)
    assert o[R.NOSE_BASE_RIGHT, 0] > 1 and o[R.NOSE_BASE_LEFT, 0] < -1 and abs(o[168, 0]) < 1e-9
    o = off(tip_height=0.3)
    assert o[R.NOSE_TIP, 1] < -1
    o = off(upper_lip=0.2, lower_lip=0.2)
    assert o[0, 1] < -1 and o[17, 1] > 1
    o = off(mouth_corners=0.3)
    assert o[61, 1] < -1 and o[291, 1] < -1 and abs(o[0, 1]) < 0.5
    o = off(philtrum=0.1)
    assert o[0, 1] > 1 and o[17, 1] > 1
    o = off(chin_width=-0.2)
    assert o[148, 0] > 0 > o[377, 0]
    o = off(jaw_angle=0.2)
    assert o[172, 0] < -1 and o[397, 0] > 1
    o = off(forehead=0.2)
    assert o[10, 1] < -1 and abs(o[152, 1]) < 1e-9
    o = off(temples=-0.2)
    assert o[127, 0] > 0 > o[356, 0]


def test_soften_spreads_and_fades(pipe):
    _, _, lm = pipe
    hard = ShapeSliders(nostril_width=-0.2, soften=0).offsets(lm)
    soft = ShapeSliders(nostril_width=-0.2).offsets(lm)
    moved = np.abs(hard).sum(1) > 1e-6
    # The moved points keep their offsets; some neighbors now follow, less far.
    assert np.allclose(soft[moved], hard[moved])
    near = np.abs(soft[~moved]).sum(1)
    assert near.max() > 0.2 and near.max() < np.abs(hard[moved]).sum(1).max()
    assert np.abs(soft[R.FACE_OVAL]).max() < 0.05  # far away: still


def test_sculpt_at_zero_changes_nothing(pipe):
    from facefx.effects.sculpt import Sculpt

    _, src, lm = pipe
    frame = src.copy()
    Sculpt(strength=1.0).apply(frame, lm)
    assert np.array_equal(frame, src)


def test_sculpt_crease_darkens_above_the_lid_and_leaves_the_eye(pipe):
    from facefx.effects.sculpt import Sculpt

    _, src, lm = pipe
    frame = src.copy()
    Sculpt(strength=1.0, crease=1.0, socket=1.0).apply(frame, lm)
    eye_h = float(np.linalg.norm(lm[159, :2] - lm[145, :2]))
    above = lm[159, :2] - [0, 0.55 * eye_h]  # where the crease line runs
    r = max(2, int(0.15 * eye_h))
    assert _gain(src, frame, above, r) < 0.97
    # Inside the eye opening (iris and white) the picture stays as it was.
    iris = lm[468, :2]
    assert _gain(src, frame, iris, 2) == pytest.approx(1.0, abs=0.01)


def test_sculpt_bridge_lightens_the_ridge_and_darkens_the_sides(pipe):
    from facefx.effects.sculpt import Sculpt

    _, src, lm = pipe
    frame = src.copy()
    Sculpt(strength=1.0, bridge=1.0).apply(frame, lm)
    r = max(2, int(0.01 * R.face_width(lm)))
    ridge = lm[6, :2]
    side = 0.55 * (0.5 * (lm[168, :2] + lm[133, :2])) + 0.45 * lm[R.NOSE_BASE_RIGHT, :2]
    assert _gain(src, frame, ridge, r) > 1.02
    assert _gain(src, frame, side, r) < _gain(src, frame, ridge, r) - 0.04


def test_starter_looks_load():
    european = load_config(ROOT / "looks" / "European.toml")
    plain = load_config(ROOT / "looks" / "Target only.toml")
    assert european.brow_height < 0 and european.crease > 0
    assert plain.brow_height == 0 and plain.crease == 0
    assert plain.beard.strength == european.beard.strength


def _skin_run(p, src, color, strength=0.8):
    p.set_color("skin", color)
    p.skin.value = None  # forget the light of the last picture
    old, p.skin_tone.strength = p.skin_tone.strength, strength
    try:
        return _only(p, "skin", src)
    finally:
        p.set_color("skin", "")
        p.skin_tone.strength = old


def test_chosen_skin_colors_differ_and_stay_within_the_light(pipe):
    p, src = pipe[0], pipe[1]
    lm = p.tracker.detect(src)
    before = sample_skin_lab(src, lm)
    fair = sample_skin_lab(_skin_run(p, src, "#e6c7b4"), lm)
    olive = sample_skin_lab(_skin_run(p, src, "#cbad88"), lm)
    assert fair[0] > before[0] + 5
    assert fair[0] < before[0] * 1.4  # no glowing face
    assert fair[2] < olive[2] - 2  # olive is yellower
    dim = cv2.convertScaleAbs(src, alpha=0.5)
    low = sample_skin_lab(dim, lm)
    lifted = sample_skin_lab(_skin_run(p, dim, "#e6c7b4"), lm)
    assert low[0] < lifted[0] < low[0] * 1.45


def test_chosen_skin_color_reaches_the_hairline_but_not_the_wall(pipe):
    p, src = pipe[0], pipe[1]
    # Cool light, in which a gray wall is close to skin in color.
    cool = np.clip(src * np.array([1.35, 1.0, 0.85]), 0, 255).astype(np.uint8)
    lm = p.tracker.detect(cool)
    out = _skin_run(p, cool, "#e6c7b4")
    hair = p.segmenter.hair_mask(cool)
    top = int(np.flatnonzero((hair > 0.5).any(axis=1))[0])
    change = np.abs(out.astype(int) - cool).max(axis=2)
    x = lm[:468, 0]
    wall = change[max(top - 60, 0):top - 8, int(x.min()):int(x.max())]
    assert wall.size and wall.mean() < 1.0
    x0, y0 = lm[10, :2].astype(int)
    fw = np.ptp(x)
    inside = change[y0 + int(.04 * fw):y0 + int(.08 * fw), x0 - 10:x0 + 10].mean()
    above = change[y0 - int(.04 * fw):y0, x0 - 10:x0 + 10]
    skin = hair[y0 - int(.04 * fw):y0, x0 - 10:x0 + 10] < 0.1
    if skin.sum() > 20:
        assert above[skin].mean() > 0.5 * inside


def test_skin_color_is_saved_with_a_look(pipe, tmp_path):
    p = pipe[0]
    p.set_color("skin", "#d9b699")
    try:
        path = tmp_path / "look.toml"
        save_config(p.current_config(), path)
        assert load_config(path).skin.color == "#d9b699"
    finally:
        p.set_color("skin", "")
