"""Shape warp, skin tone and contour helpers."""

from pathlib import Path

import numpy as np
import pytest

from facefx import regions as R
from facefx.effects.contour import shading
from facefx.effects.skin_tone import SkinTone, skin_weight
from facefx.imaging import imread, to_lab
from facefx.shape import ShapeDelta, ShapeMorph, ShapeSliders, ShapeWarper, umeyama
from facefx.tracker import FaceTracker

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def face():
    img = imread(ROOT / "Original.jpg")
    tracker = FaceTracker(mode="image")
    lm = tracker.detect(img)
    tracker.close()
    assert lm is not None
    return img, lm


def test_umeyama_recovers_similarity():
    rng = np.random.default_rng(0)
    src = rng.normal(size=(50, 3))
    ang = 0.3
    rot = np.array([[np.cos(ang), -np.sin(ang), 0], [np.sin(ang), np.cos(ang), 0], [0, 0, 1]])
    dst = (2.5 * (rot @ src.T)).T + [1.0, -2.0, 0.5]
    s, r, t = umeyama(src, dst)
    assert s == pytest.approx(2.5, rel=1e-6)
    assert np.allclose(r, rot, atol=1e-6)
    assert np.allclose(t, [1.0, -2.0, 0.5], atol=1e-6)


def test_same_photo_gives_no_shape_change(face):
    _, lm = face
    delta = ShapeDelta.measure(lm, lm)
    assert np.abs(delta.delta).max() < 1e-3
    assert np.allclose(delta.target_landmarks(lm, 1.0), lm, atol=1e-2)


def test_warp_without_movement_keeps_frame(face):
    img, lm = face
    out = ShapeWarper().warp(img, lm, lm.copy())
    assert np.abs(out.astype(int) - img).max() <= 2


def test_warp_leaves_area_outside_face_alone(face):
    img, lm = face
    target = lm.copy()
    target[R.NOSE, 0] += 6.0
    out = ShapeWarper().warp(img, lm, target)
    assert np.array_equal(out[:150], img[:150])  # above the head
    assert np.abs(out.astype(int) - img).max() > 10  # the nose did move


def test_nose_slider_narrows_nose(face):
    _, lm = face
    off = ShapeSliders(nose_width=-0.1, soften=0).offsets(lm)
    left, right = lm[R.NOSE_BASE_RIGHT, 0], lm[R.NOSE_BASE_LEFT, 0]
    assert left < right
    assert off[R.NOSE_BASE_RIGHT, 0] > 0 and off[R.NOSE_BASE_LEFT, 0] < 0
    assert np.abs(off[R.LIPS_ALL]).max() == 0


def test_eye_slider_opens_eyes(face):
    _, lm = face
    off = ShapeSliders(eye_open=0.2).offsets(lm)
    # 159 upper lid, 145 lower lid of the right eye (image left)
    assert off[159, 1] < 0 < off[145, 1]


def test_shape_morph_returns_moved_landmarks(face):
    img, lm = face
    frame = img.copy()
    morph = ShapeMorph(None, ShapeSliders(nose_width=-0.1))
    new = morph.apply(frame, lm)
    assert new[R.NOSE_BASE_RIGHT, 0] > lm[R.NOSE_BASE_RIGHT, 0]
    assert not np.array_equal(frame, img)


def test_skin_weight_peaks_at_skin_color():
    skin = np.array([65.0, 15.0, 20.0], np.float32)
    lab = np.array([[skin, skin + [0, 15, 0], skin + [-40, 0, 0]]], np.float32)
    w = skin_weight(lab, skin)[0]
    assert w[0] == pytest.approx(1.0)
    assert w[1] < 0.2 and w[2] < 0.3


def test_skin_tone_moves_cheek_toward_reference(face):
    img, lm = face
    cheek = lm[R.FACE_LEFT_EDGE, :2] * 0.6 + lm[R.NOSE_TIP, :2] * 0.4
    x, y = int(cheek[0]), int(cheek[1])
    before = to_lab(img[y - 10:y + 10, x - 10:x + 10]).reshape(-1, 3).mean(0)
    frame = img.copy()
    ref = before + [10.0, 0.0, -5.0]
    SkinTone(ref, strength=1.0).apply(frame, lm, before)
    after = to_lab(frame[y - 10:y + 10, x - 10:x + 10]).reshape(-1, 3).mean(0)
    assert after[0] - before[0] > 6
    assert after[2] - before[2] < -3
    assert np.array_equal(frame[:100, :100], img[:100, :100])


def test_shading_is_flat_on_flat_image():
    s = shading(np.full((80, 80), 120, np.uint8), 60.0)
    assert np.allclose(s, 1.0, atol=1e-4)


def test_new_sliders_move_the_right_points(face):
    _, lm = face
    zero = ShapeSliders().offsets(lm)
    assert np.abs(zero).max() == 0

    chin = ShapeSliders(chin_length=0.2, soften=0).offsets(lm)
    assert chin[152, 1] > 2  # chin tip moves down
    assert np.abs(chin[R.RIGHT_EYE]).max() == 0  # eyes stay

    nose = ShapeSliders(nose_length=0.1, soften=0).offsets(lm)
    assert nose[R.NOSE_TIP, 1] > 1 and abs(nose[168]).max() == 0

    mouth = ShapeSliders(mouth_width=0.1).offsets(lm)
    assert mouth[61, 0] < 0 < mouth[291, 0]  # corners move apart

    size = ShapeSliders(eye_size=0.2).offsets(lm)
    assert size[33, 0] < 0 < size[133, 0]  # right eye corners move apart


def test_cached_slider_offsets_follow_the_head():
    """Between refreshes the offsets are reused in the face's frame, so a moved
    and turned head gets the same offsets as a fresh calculation would give."""
    from facefx.config import Config
    from facefx.pipeline import FacePipeline
    from facefx.shape import ShapeMorph

    p = FacePipeline(Config(), mode="image")
    try:
        lm = p.tracker.detect(imread(ROOT / "Original.jpg"))
    finally:
        p.close()
    sliders = ShapeSliders(brow_height=-0.2, bridge_width=-0.15, chin_length=0.08)
    morph = ShapeMorph(None, sliders, refresh_every=2)
    first = morph._slider_offsets(lm)
    assert np.allclose(first, sliders.offsets(lm))
    # Same face, turned 10 degrees, half again as large and moved.
    a = np.radians(10)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    moved = lm.copy()
    moved[:, :2] = (lm[:, :2] @ rot.T) * 1.5 + [40, -25]
    reused = morph._slider_offsets(moved)
    assert np.allclose(reused, sliders.offsets(moved), atol=1e-3)
    # A slider change is picked up at once.
    sliders.brow_height = 0.1
    assert np.allclose(morph._slider_offsets(moved), sliders.offsets(moved))


def test_jaw_over_the_swap_leaves_the_rest_of_the_face_alone(face):
    img, lm = face
    morph = ShapeMorph(None, ShapeSliders(jaw_angle=0.05, chin_width=0.15))
    target, maps = morph.plan(img.shape, lm, over_swap=True)
    out = img.copy()
    morph.warper.draw(out, maps)
    width = lambda p, a, b: float(np.linalg.norm(p[a, :2] - p[b, :2]))
    assert width(target, 172, 397) > 1.02 * width(lm, 172, 397)  # jaw corners
    assert width(target, 149, 378) > 1.05 * width(lm, 149, 378)  # chin
    still = sorted(set(R.LIPS_ALL + R.NOSE + R.RIGHT_EYE + R.LEFT_EYE + R.RIGHT_BROW + R.LEFT_BROW))
    assert np.allclose(target[still], lm[still])
    assert np.array_equal(out[:int(lm[R.NOSE_TIP, 1] - 0.2 * R.face_width(lm))],
                          img[:int(lm[R.NOSE_TIP, 1] - 0.2 * R.face_width(lm))])
    neck = int(lm[R.CHIN, 1] + 0.2 * R.face_width(lm))
    assert np.array_equal(out[neck:], img[neck:])
    assert not np.array_equal(out, img)


def test_other_sliders_still_change_the_whole_face_over_the_swap(face):
    img, lm = face
    morph = ShapeMorph(None, ShapeSliders(jaw_angle=0.05, eye_open=0.2))
    target, _ = morph.plan(img.shape, lm, over_swap=True)
    assert np.abs(target[R.RIGHT_EYE] - lm[R.RIGHT_EYE]).max() > 0.5
