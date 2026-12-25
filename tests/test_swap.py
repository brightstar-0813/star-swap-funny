"""The face swap effect. Most tests use a stand-in for the swap network."""

import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from facefx import regions as R
from facefx.camera import CameraDevice
from facefx.config import Config, load_config, save_config
from facefx.effects.swap import PATCH, FaceSwap, Student, Teacher, align, crop_face, reference_key
from facefx.imaging import imread
from facefx.models import FACE_EMBEDDER, SWAP_FILES, SWAP_STUDENT, find_model
from facefx.pipeline import FacePipeline
from facefx.tracker import FaceTracker

ROOT = Path(__file__).resolve().parent.parent
needs_models = pytest.mark.skipif(any(find_model(n) is None for n in SWAP_FILES),
                                  reason="full swap model not installed (scripts/get_swap_models.py)")
needs_student = pytest.mark.skipif(find_model(SWAP_STUDENT) is None, reason="run: python -m facefx learn")


class Brighter:
    """Stand-in network: the whole crop gets 30 levels brighter."""

    def swap(self, patch):
        return patch.astype(np.float32) + 30.0


@pytest.fixture(scope="module")
def face():
    tracker = FaceTracker()
    src, ref = imread(ROOT / "Original.jpg"), imread(ROOT / "target.png")
    yield src, tracker.detect(src), ref, tracker.detect(ref)
    tracker.close()


def _swap(face, **kw):
    _, _, ref, ref_lm = face
    return FaceSwap(ref, ref_lm, **{"engine": Brighter(), "live_lips": 0.0, "live_nose": 0.0, **kw})


def _change(src, out, point, r=4):
    x, y = int(point[0]), int(point[1])
    box = np.s_[y - r:y + r, x - r:x + r]
    return float(out[box].astype(np.float32).mean() - src[box].astype(np.float32).mean())


def _cheek(lm):
    return 0.6 * lm[R.FACE_LEFT_EDGE, :2] + 0.4 * lm[R.NOSE_TIP, :2]


def test_change_lands_on_the_face_and_nowhere_else(face):
    src, lm, *_ = face
    out = src.copy()
    _swap(face).apply(out, lm)
    assert _change(src, out, _cheek(lm)) == pytest.approx(30, abs=2)
    outside = np.ones(src.shape[:2], bool)
    x0, y0 = lm[:468, :2].min(0).astype(int) - 4
    x1, y1 = lm[:468, :2].max(0).astype(int) + 4
    outside[y0:y1, x0:x1] = False
    assert np.array_equal(out[outside], src[outside])
    assert abs(_change(src, out, lm[152, :2], 2)) < 6  # no edge at the chin


def test_change_goes_back_where_it_came_from(face):
    # Catches a shift between cutting the crop out and putting the change back.
    src, lm, *_ = face

    class Dot:
        def __init__(self, level):
            self.level = level

        def swap(self, patch):
            out = patch.astype(np.float32)
            out[80:83, 45:48] += self.level
            return out

    plain, out = src.copy(), src.copy()
    _swap(face, engine=Dot(0)).apply(plain, lm)
    _swap(face, engine=Dot(90)).apply(out, lm)
    diff = np.clip(out.astype(float) - plain, 0, None).sum(2)
    diff[diff < 60] = 0
    yy, xx = np.nonzero(diff)
    w = diff[yy, xx]
    m = align(lm)
    back = m[:, :2] @ np.array([(xx * w).sum() / w.sum(), (yy * w).sum() / w.sum()]) + m[:, 2]
    assert np.allclose(back, [46, 81], atol=0.6), back


def test_strength_lips_and_mouth_opening(face):
    src, lm, *_ = face
    half, off, lips = src.copy(), src.copy(), src.copy()
    _swap(face, strength=0.5).apply(half, lm)
    _swap(face, strength=0.0).apply(off, lm)
    _swap(face, live_lips=1.0).apply(lips, lm)
    assert _change(src, half, _cheek(lm)) == pytest.approx(15, abs=2)
    assert np.array_equal(off, src)
    assert abs(_change(src, lips, 0.5 * (lm[14, :2] + lm[17, :2]), 3)) < 6
    opened = lm.copy()
    opened[R.LIPS_INNER[1:10] + R.LIPS_OUTER[1:10], 1] += 0.15 * R.face_width(lm)
    mouth = src.copy()
    _swap(face).apply(mouth, opened)
    assert abs(_change(src, mouth, 0.5 * (opened[13, :2] + opened[14, :2]), 3)) < 4


def test_face_at_the_picture_edge_and_tiny_face(face):
    src, lm, *_ = face
    s = _swap(face)
    x = int(lm[R.NOSE_TIP, 0])
    cut, moved = src[:, x:].copy(), lm - np.array([x, 0, 0], np.float32)
    s.apply(cut, moved)
    assert not np.array_equal(cut, src[:, x:])
    s.apply(src[:200, :200].copy(), lm * 0.03)


def test_crop_is_the_same_at_any_face_size(face):
    src, lm, *_ = face
    big = crop_face(src, align(lm)).astype(int)
    small_img = cv2.resize(src, None, fx=0.4, fy=0.4, interpolation=cv2.INTER_AREA)
    small_lm = lm * 0.4
    small_lm[:, :2] += 0.4 * 0.5 - 0.5
    small = crop_face(small_img, align(small_lm)).astype(int)
    assert big.shape == (PATCH, PATCH, 3)
    assert np.abs(big - small)[20:110, 25:105].mean() < 4


def test_missing_network_leaves_the_picture_alone(face, monkeypatch):
    src, lm, ref, ref_lm = face
    monkeypatch.setattr("facefx.effects.swap.find_model", lambda name: None)
    for live in (False, True):
        s = FaceSwap(ref, ref_lm, live=live)
        out = src.copy()
        s.apply(out, lm)
        assert np.array_equal(out, src)
        assert "facefx learn" in s.status


def test_swap_settings_save_and_old_looks_keep_it_off(tmp_path):
    cfg = Config()
    cfg.swap.enabled, cfg.swap.strength, cfg.skin_detail, cfg.live_lips = True, 0.8, 0.3, 0.9
    back = load_config(save_config(cfg, tmp_path / "look.toml"))
    assert (back.swap.enabled, back.swap.strength, back.skin_detail, back.live_lips) == (True, 0.8, 0.3, 0.9)
    old = tmp_path / "old.toml"
    old.write_text("[beard]\nstrength = 1.0\n", encoding="utf-8")
    assert load_config(old).swap.enabled is False
    assert load_config(ROOT / "looks" / "European.toml").swap.enabled is False
    assert load_config(ROOT / "looks" / "Natural swap.toml").swap.enabled is True


def test_control_panel_drives_the_swap():
    tk = pytest.importorskip("tkinter")
    from facefx.panel import ControlPanel

    p = FacePipeline(Config(), mode="image")
    try:
        panel = ControlPanel(p)
    except tk.TclError as exc:
        p.close()
        pytest.skip(f"no display: {exc}")
    try:
        panel._strength["swap"].set(0.6)
        panel._set_strength("swap")
        assert p.swap.enabled and p.swap.strength == pytest.approx(0.6)
        panel._swap["live_lips"].set(0.9)
        panel._set_swap("live_lips")
        assert p.swap.live_lips == pytest.approx(0.9)
        panel.revert()
        assert not p.swap.enabled and p.swap.live_lips == pytest.approx(Config().live_lips)
    finally:
        panel.close()
        p.close()


def test_hazel_iris_does_not_turn_blue_in_cool_light():
    from facefx.effects.eyes import IrisProfile, IrisRecolor

    hazel = IrisProfile.flat(np.array([30, -3, 8], np.float32))
    eyes = IrisRecolor(hazel, ref_skin=np.array([64, 16, 18], np.float32))
    assert eyes._profile_for(np.array([53, 15, 6], np.float32)).mean[2] > 3


def test_youcam_counts_as_a_virtual_camera():
    assert CameraDevice(0, "CyberLink YouCam 10").is_virtual
    assert not CameraDevice(1, "USB 2.0 Camera").is_virtual


def _similarity(face, engine):
    import onnxruntime as ort

    src, lm, ref, ref_lm = face
    net = ort.InferenceSession(str(find_model(FACE_EMBEDDER)), providers=["CPUExecutionProvider"])

    def identity(img, points):
        crop = cv2.warpAffine(img, align(points, 112), (112, 112))
        x = ((crop[..., ::-1].astype(np.float32) - 127.5) / 127.5).transpose(2, 0, 1)[None]
        e = net.run(None, {net.get_inputs()[0].name: x})[0][0]
        return e / np.linalg.norm(e)

    out = src.copy()
    FaceSwap(ref, ref_lm, engine=engine, skin_detail=0.7, live_lips=0.4).apply(out, lm)
    target = identity(ref, ref_lm)
    before, after = float(identity(src, lm) @ target), float(identity(out, lm) @ target)
    print(f"similarity to the target: {before:.2f} -> {after:.2f}")
    return before, after


@needs_models
def test_full_model_moves_the_identity_to_the_target(face):
    before, after = _similarity(face, Teacher(face[2], face[3]))
    assert after > before + 0.2


@needs_models
@needs_student
def test_learned_network_moves_the_identity_to_the_target(face):
    before, after = _similarity(face, Student(find_model(SWAP_STUDENT), reference_key(face[2])))
    assert after > before + 0.2


@needs_student
def test_learned_network_is_fast_and_tied_to_its_target(face):
    s = Student(find_model(SWAP_STUDENT), reference_key(face[2]))
    patch, times = crop_face(face[0], align(face[1])), []
    for _ in range(30):
        t = time.perf_counter()
        s.swap(patch)
        times.append(time.perf_counter() - t)
    assert np.median(times) < 0.025
    with pytest.raises(ValueError, match="facefx learn"):
        Student(find_model(SWAP_STUDENT), "another photo")


def test_smooth_network_output_gets_the_live_skin_texture_back():
    rng = np.random.default_rng(0)
    patch = np.clip(120 + 4 * rng.standard_normal((128, 128, 3)), 0, 255).astype(np.float32)
    smooth = np.full_like(patch, 140.0)
    on_skin = FaceSwap._retexture(smooth, patch, np.ones((128, 128), np.float32))
    assert on_skin.std() > 0.8 * patch.std()
    assert abs(on_skin.mean() - 140.0) < 0.5
    # A strong live edge must not come back as a ghost of the old face.
    patch[:, 64:] = 20.0
    ghost = FaceSwap._retexture(smooth, patch, np.ones((128, 128), np.float32)) - smooth
    assert np.abs(ghost).max() <= 12.01
    off_skin = FaceSwap._retexture(smooth, patch, np.zeros((128, 128), np.float32))
    assert np.abs(off_skin - smooth).max() < 0.01


def test_own_nose_keeps_the_live_nose_tip_only(face):
    src, lm, *_ = face
    swapped, own = src.copy(), src.copy()
    _swap(face).apply(swapped, lm)
    _swap(face, live_nose=1.0).apply(own, lm)
    tip = lm[4, :2]
    assert _change(src, swapped, tip, 3) > 20
    assert abs(_change(src, own, tip, 3)) < 3
    assert _change(src, own, _cheek(lm)) == pytest.approx(_change(src, swapped, _cheek(lm)), abs=0.5)


def test_texture_sharpness_changes_smoothly_with_face_size():
    from types import SimpleNamespace

    from facefx.mesh import remap_pyramid

    pyr = [np.full((64 >> i, 64 >> i), float(i), np.float32) for i in range(4)]
    grid = np.full((4, 4), 20.0, np.float32)
    levels = [float(remap_pyramid(pyr, SimpleNamespace(scale=s, map_x=grid, map_y=grid), between=True)[0, 0])
              for s in np.geomspace(0.9, 0.2, 40)]
    steps = np.diff(levels)
    assert (steps >= 0).all() and steps.max() < 0.2


def test_hazel_eyes_do_not_turn_green_in_cool_light():
    from facefx.effects.eyes import IrisProfile, IrisRecolor

    hazel = IrisProfile.flat(np.array([20.5, 2.3, 5.1], np.float32))
    eyes = IrisRecolor(hazel, ref_skin=np.array([63.7, 16.2, 17.6], np.float32))
    mean = eyes._profile_for(np.array([47.0, 11.5, 1.5], np.float32)).mean
    assert mean[1] >= 2.2 and mean[2] > 4


def test_eyes_off_keeps_the_live_eyes_under_the_swap(face):
    src, lm = face[:2]
    swap = _swap(face)
    changed = src.copy()
    swap.apply(changed, lm)
    swap.own_eyes = True
    own = src.copy()
    swap.apply(own, lm)
    for eye in (R.RIGHT_EYE, R.LEFT_EYE):
        x, y = lm[eye, :2].mean(0).astype(int)
        spot = np.s_[y - 2:y + 3, x - 2:x + 3]
        assert np.abs(changed[spot].astype(int) - src[spot]).mean() > 3
        assert np.abs(own[spot].astype(int) - src[spot]).mean() < 1.5
    x, y = lm[50, :2].astype(int)  # the cheek is still swapped
    assert np.abs(own[y - 2:y + 3, x - 2:x + 3].astype(int) - src[y - 2:y + 3, x - 2:x + 3]).mean() > 3
