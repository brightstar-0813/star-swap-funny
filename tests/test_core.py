import numpy as np

from facefx import regions as R
from facefx.mesh import MeshMapper, build_pyramid, remap_pyramid
from facefx.smoothing import OneEuroFilter


def test_tessellation_has_852_closed_triangles():
    assert R.TRIANGLES.shape == (852, 3)
    assert R.TRIANGLES.min() >= 0 and R.TRIANGLES.max() < 468


def test_region_indices_are_in_range():
    for poly in (R.RIGHT_EYE, R.LEFT_EYE, R.RIGHT_BROW, R.LEFT_BROW, R.LIPS_OUTER, R.FACE_OVAL, R.BEARD):
        assert all(0 <= i < 468 for i in poly)
    assert R.BEARD[0] == R.FACE_RIGHT_EDGE and R.FACE_LEFT_EDGE in R.BEARD


def _grid_landmarks(offset=(0.0, 0.0), scale=1.0):
    # Fake landmarks: spread the 478 points over a disc so every triangle has area.
    rng = np.random.default_rng(0)
    ang = rng.uniform(0, 2 * np.pi, 478)
    rad = np.sqrt(rng.uniform(0, 1, 478)) * 80
    pts = np.stack([100 + rad * np.cos(ang), 100 + rad * np.sin(ang), np.zeros(478)], 1)
    pts[R.FACE_LEFT_EDGE, :2] = (20, 100)
    pts[R.FACE_RIGHT_EDGE, :2] = (180, 100)
    pts[:, :2] = pts[:, :2] * scale + offset
    return pts.astype(np.float32)


def test_mesh_warp_identity_returns_texture():
    lm = _grid_landmarks()
    yy, xx = np.mgrid[0:200, 0:200].astype(np.float32)
    tex = np.dstack([xx / 200, yy / 200, np.ones_like(xx), np.ones_like(xx)])
    maps = MeshMapper(lm).compute(lm, (200, 200), np.arange(len(R.TRIANGLES)))
    out = remap_pyramid(build_pyramid(tex, levels=1), maps)
    x0, y0, x1, y1 = maps.box
    covered = out[..., 3] > 0.99
    assert covered.mean() > 0.3
    assert np.allclose(out[..., 0][covered], tex[y0:y1, x0:x1, 0][covered], atol=0.02)


def test_mesh_warp_follows_translation():
    src = _grid_landmarks()
    dst = _grid_landmarks(offset=(30.0, 10.0))
    maps = MeshMapper(src).compute(dst, (260, 260), np.arange(len(R.TRIANGLES)))
    valid = maps.map_x > -1000
    gx = np.arange(maps.box[0], maps.box[2])[None, :].repeat(maps.map_x.shape[0], 0)
    assert np.allclose((gx - maps.map_x)[valid], 30.0, atol=0.5)
    assert abs(maps.scale - 1.0) < 1e-3


def test_one_euro_smooths_jitter_and_follows_moves():
    f = OneEuroFilter(min_cutoff=1.0, beta=0.02)
    rng = np.random.default_rng(1)
    still = [f(np.array([100.0]) + rng.normal(0, 1.0, 1), i / 30) for i in range(60)]
    assert np.std(still[30:]) < 0.6  # raw jitter std is 1.0
    for i in range(60, 120):
        out = f(np.array([300.0]), i / 30)
    assert abs(out[0] - 300.0) < 1.0


def test_strength_above_one_boosts_instead_of_blending():
    from facefx.imaging import split_strength
    assert split_strength(0.5) == (0.5, 1.0)
    assert split_strength(1.7) == (1.0, 1.7)
    assert split_strength(-1) == (0.0, 1.0)


def test_landmarks_do_not_trail_a_moving_head():
    from facefx.smoothing import HeadMotionFilter

    rng = np.random.default_rng(3)
    face = rng.uniform(-100, 100, (478, 3)).astype(np.float32)
    face[234, :2], face[454, :2] = (-120, 0), (120, 0)
    f = HeadMotionFilter()
    for i in range(30):  # 12 px per frame while turning
        yaw = 0.02 * i
        turn = np.array([[np.cos(yaw), 0, np.sin(yaw)], [0, 1, 0], [-np.sin(yaw), 0, np.cos(yaw)]], np.float32)
        now = face @ turn.T + np.array([300 + 12 * i, 300, 0], np.float32)
        out = f(now, i / 24)
    assert np.abs(out[:, :2] - now[:, :2]).max() < 1.0
    still = [f(now + rng.normal(0, 0.4, now.shape).astype(np.float32), (30 + i) / 24) for i in range(60)]
    assert np.std([s[4, 0] for s in still[20:]]) < 0.24  # raw jitter std is 0.4; a webcam gives 0.2 to 0.35
