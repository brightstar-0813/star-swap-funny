"""Face shape morph: move the live face's landmarks toward the reference's shape.

The shape difference is measured once between two neutral photos of the user:
the source photo (Original.jpg, the user as they are) and the reference
(target.png, the look to copy). Both are aligned in 3D with a similarity
transform, so only the proportions differ, not position, size or head pose.

Each frame the difference is rotated and scaled to the live head pose and
added to the live landmarks. The live expression (open mouth, smile, blink)
stays, because it is already in the live landmarks.

The image is then warped with a thin-plate spline through a subset of the
landmarks, with a ring of fixed points around the face so the background
does not move.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from facefx import regions as R


def umeyama(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Similarity (s, R, t) minimizing |s R src + t - dst|^2 over points (n, d)."""
    src = np.asarray(src, np.float64)
    dst = np.asarray(dst, np.float64)
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    cov = xd.T @ xs / len(src)
    u, d, vt = np.linalg.svd(cov)
    sign = np.eye(src.shape[1])
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        sign[-1, -1] = -1
    rot = u @ sign @ vt
    var = (xs ** 2).sum() / len(src)
    s = float(np.trace(np.diag(d) @ sign) / max(var, 1e-12))
    t = mu_d - s * rot @ mu_s
    return s, rot, t


def _control_indices() -> np.ndarray:
    """Landmarks that steer the warp: the feature contours plus a sparse fill."""
    contours = (R.FACE_OVAL + R.RIGHT_EYE + R.LEFT_EYE + R.RIGHT_BROW + R.LEFT_BROW + R.LIPS_ALL + R.NOSE
                + [1, 2, 4, 5, 6, 168, 197, 195, 98, 327, 64, 294, 129, 358, 49, 279,
                   13, 14, 78, 308, 50, 280, 205, 425, 151, 9, 108, 337])
    fill = list(range(0, 468, 9))
    irises = [R.RIGHT_IRIS_CENTER, *R.RIGHT_IRIS_RING, R.LEFT_IRIS_CENTER, *R.LEFT_IRIS_RING]
    return np.array(sorted(set(contours) | set(fill) | set(irises)), dtype=np.int32)


CONTROL = _control_indices()


def _mesh_smoother() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Face mesh edges as (row, neighbor, weight), weights summing to 1 per row."""
    n = 478
    a = np.zeros((n, n), np.float64)
    for i, j, k in R.TRIANGLES:
        a[i, j] = a[j, i] = a[i, k] = a[k, i] = a[j, k] = a[k, j] = 1.0
    deg = a.sum(1, keepdims=True)
    a = np.divide(a, deg, out=np.zeros_like(a), where=deg > 0)
    rows, cols = np.nonzero(a)
    return rows, cols, a[rows, cols]


_SMOOTHER = _mesh_smoother()

# Eye corners and lid midpoints; MediaPipe "right" is the subject's right (image left).
EYES = (
    # contour, outer corner, inner corner, top, bottom, iris center, iris ring, outward sign along ux
    (R.RIGHT_EYE, 33, 133, 159, 145, R.RIGHT_IRIS_CENTER, R.RIGHT_IRIS_RING, -1.0),
    (R.LEFT_EYE, 263, 362, 386, 374, R.LEFT_IRIS_CENTER, R.LEFT_IRIS_RING, 1.0),
)
BROWS = ((R.RIGHT_BROW, R.RIGHT_EYE, -1.0), (R.LEFT_BROW, R.LEFT_EYE, 1.0))


# The sliders that only move the outline of the lower face.
JAW_SLIDERS = ("face_width", "jaw_angle", "chin_width", "chin_length")
# The jaw warp ends this close around the face. Further out the neck widens with
# the jaw, which looks heavy instead of angular.
JAW_RING = 1.2
_LIPS_AND_NOSE = np.array(sorted(set(R.LIPS_ALL) | set(R.NOSE)), dtype=np.int32)


def _bump(x: np.ndarray, center: float, width: float) -> np.ndarray:
    return np.exp(-(((x - center) / max(width, 1e-6)) ** 2))


@dataclass
class ShapeDelta:
    """Per-landmark offset (478, 3) in the source photo's frame."""

    source: np.ndarray  # source photo landmarks (478, 3)
    delta: np.ndarray  # reference shape minus source shape, in source frame

    @classmethod
    def measure(cls, source_lm: np.ndarray, reference_lm: np.ndarray) -> "ShapeDelta":
        src = np.asarray(source_lm, np.float64)
        ref = np.asarray(reference_lm, np.float64)
        s, rot, t = umeyama(ref[:468], src[:468])
        ref_in_src = (s * (rot @ ref.T)).T + t
        delta = ref_in_src - src
        # Gaze differs between the two photos; the irises follow the eyelids
        # instead of copying the reference's gaze.
        for center, ring, eye in ((R.RIGHT_IRIS_CENTER, R.RIGHT_IRIS_RING, R.RIGHT_EYE),
                                  (R.LEFT_IRIS_CENTER, R.LEFT_IRIS_RING, R.LEFT_EYE)):
            delta[[center] + ring] = delta[eye].mean(0)
        return cls(src, delta)

    def target_landmarks(self, live: np.ndarray, amount: float) -> np.ndarray:
        """Live landmarks moved `amount` of the way toward the reference shape."""
        s, rot, _ = umeyama(self.source[:468], live[:468])
        offset = (s * (rot @ self.delta.T)).T
        out = live.astype(np.float64).copy()
        out += amount * offset
        return out.astype(np.float32)


def _tps_kernel(r2: np.ndarray) -> np.ndarray:
    r2 = np.maximum(r2, 1e-12)  # r2 log r2 goes to 0 as r2 goes to 0
    return 0.5 * r2 * np.log(r2)


def _sq_dists(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Squared distances between rows of a (N, 2) and b (M, 2), as (N, M)."""
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    d = (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2.0 * (a @ b.T)
    return np.maximum(d, 0.0)


def _anchor_ring(landmarks: np.ndarray, scale: float = 1.45, count: int = 28) -> np.ndarray:
    """Fixed points on an ellipse around the face (and neck) that the warp may not move."""
    oval = landmarks[R.FACE_OVAL, :2].astype(np.float64)
    c = oval.mean(0)
    half_w = (oval[:, 0].max() - oval[:, 0].min()) / 2
    half_h = (oval[:, 1].max() - oval[:, 1].min()) / 2
    ang = np.linspace(0, 2 * np.pi, count, endpoint=False)
    return np.stack([c[0] + scale * half_w * np.cos(ang), c[1] + scale * half_h * np.sin(ang)], 1)


class ShapeWarper:
    """Warp a frame so the face moves from `live` to `target` landmark positions."""

    def __init__(self, grid_step_frac: float = 1 / 28, regularization: float = 1e-3):
        self.grid_step_frac = grid_step_frac
        self.reg = regularization

    def warp(self, frame: np.ndarray, live: np.ndarray, target: np.ndarray, in_place: bool = False) -> np.ndarray:
        """Return the warped frame. Pixels outside the anchor ring are untouched.

        With `in_place` the frame itself is changed and returned.
        """
        out = frame if in_place else frame.copy()
        self.draw(out, self.maps(frame.shape, live, target))
        return out

    @staticmethod
    def draw(frame: np.ndarray, maps) -> None:
        """Warp `frame` in place with the result of `maps`."""
        if maps is None:
            return
        (x0, y0, x1, y1), map_x, map_y = maps
        # Cubic: bilinear resampling at sub-pixel offsets loses about a fifth
        # of the fine skin texture, and the face then looks smoother than the
        # rest of the picture.
        frame[y0:y1, x0:x1] = cv2.remap(frame, map_x, map_y, interpolation=cv2.INTER_CUBIC,
                                        borderMode=cv2.BORDER_REPLICATE)

    def maps(self, frame_shape, live: np.ndarray, target: np.ndarray, top: float | None = None):
        """Where each pixel of the warped area comes from, or None when there is nothing to do.

        `top` limits the warp to the picture below that row, fading in under it.
        """
        h, w = frame_shape[:2]
        whole = ring = _anchor_ring(live) if top is None else _anchor_ring(live, JAW_RING, 40)
        control = CONTROL
        if top is not None:
            control = CONTROL[live[CONTROL, 1] > top]
            ring = ring[ring[:, 1] > top]
            if len(control) < 8 or len(ring) < 3:
                return None
        src = np.concatenate([live[control, :2], ring]).astype(np.float64)
        dst = np.concatenate([target[control, :2], ring]).astype(np.float64)
        ring = whole  # the whole ellipse gives the size and the fade

        # Thin-plate spline from destination positions to the backward offset (src - dst).
        n = len(dst)
        scale = max(np.ptp(dst[:, 0]), np.ptp(dst[:, 1]), 1.0)
        d = dst / scale
        k = _tps_kernel(_sq_dists(d, d)).astype(np.float64)
        k[np.diag_indices(n)] += self.reg
        p = np.concatenate([np.ones((n, 1)), d], 1)
        a = np.zeros((n + 3, n + 3))
        a[:n, :n], a[:n, n:], a[n:, :n] = k, p, p.T
        rhs = np.zeros((n + 3, 2))
        rhs[:n] = src - dst
        try:
            coef = np.linalg.solve(a, rhs)
        except np.linalg.LinAlgError:
            return None

        x0, y0 = np.floor(ring.min(0)).astype(int)
        x1, y1 = np.ceil(ring.max(0)).astype(int) + 1
        if top is not None:
            y0 = max(int(y0), int(top))
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
        if x1 - x0 < 4 or y1 - y0 < 4:
            return None
        step = max(2, int(scale * self.grid_step_frac))
        gx = np.arange(x0, x1 + step, step, dtype=np.float64)
        gy = np.arange(y0, y1 + step, step, dtype=np.float64)
        pts = np.stack(np.meshgrid(gx, gy), -1).reshape(-1, 2)
        q = pts / scale
        kq = _tps_kernel(_sq_dists(q, d))
        disp = kq @ coef[:n].astype(np.float32) + coef[n] + q @ coef[n + 1:]
        disp = disp.reshape(len(gy), len(gx), 2)

        # Fade to zero outside the anchor ellipse so the edge of the box never shows.
        c = ring.mean(0)
        rx = max(np.ptp(ring[:, 0]) / 2, 1.0)
        ry = max(np.ptp(ring[:, 1]) / 2, 1.0)
        e = np.sqrt(((pts[:, 0] - c[0]) / rx) ** 2 + ((pts[:, 1] - c[1]) / ry) ** 2).reshape(len(gy), len(gx))
        fade = np.clip((1.05 - e) / 0.1, 0.0, 1.0)
        if top is not None:
            fade = fade * np.clip((gy[:, None] - y0) / max(0.12 * ry, 1.0), 0.0, 1.0)
        disp *= fade[..., None]

        bw, bh = x1 - x0, y1 - y0
        full = cv2.resize(disp.astype(np.float32), (int(len(gx) * step), int(len(gy) * step)),
                          interpolation=cv2.INTER_LINEAR)[:bh, :bw]
        # Resizing a grid of samples shifts it by half a step; the shift is the
        # same everywhere and well under a pixel of displacement error.
        map_x = full[..., 0] + np.arange(x0, x1, dtype=np.float32)[None, :]
        map_y = full[..., 1] + np.arange(y0, y1, dtype=np.float32)[:, None]
        return (x0, y0, x1, y1), map_x, map_y


@dataclass
class ShapeSliders:
    """Hand-set proportion changes, as fractions (0.1 = 10 percent).

    eye_open: taller eye openings. eye_size: bigger eyes and irises.
    nose_width: negative is narrower. nose_length: positive moves the nose tip
    down. mouth_width: wider mouth. lips: fuller (taller) lips.
    face_width: negative narrows the lower face and jaw. chin_length:
    positive makes the chin longer. brow_height: positive raises the brows,
    as a fraction of the brow-to-eye gap. eye_tilt: positive lifts the outer
    eye corners. cheekbones: wider face at cheekbone level. face_length:
    positive stretches everything below the eyes.

    Finer controls, each moving one small group of points:
    eyes: upper_lid (higher upper lid), lower_lid (lower lower lid),
    inner_corner (inner corner further toward the nose and lower, which
    opens the inner eye), eye_spacing (eyes further apart).
    brows: brow_arch (higher middle-outer part), brow_inner (inner ends
    higher), brow_thickness (thicker brows).
    nose: bridge_width (upper nose between the eyes), nostril_width, tip_width,
    tip_height (positive lifts the tip).
    mouth: upper_lip and lower_lip (fullness of each), mouth_corners
    (positive lifts the corners), philtrum (positive moves the mouth down,
    away from the nose).
    face: chin_width, jaw_angle (width at the jaw corners), forehead (positive
    is a taller forehead), temples.

    Points next to a moved group follow part of the way (`soften`), the way
    soft tissue does, so the skin around a changed feature does not crease.
    """

    eye_open: float = 0.0
    nose_width: float = 0.0
    face_width: float = 0.0
    lips: float = 0.0
    eye_size: float = 0.0
    nose_length: float = 0.0
    mouth_width: float = 0.0
    chin_length: float = 0.0
    brow_height: float = 0.0
    eye_tilt: float = 0.0
    cheekbones: float = 0.0
    face_length: float = 0.0
    upper_lid: float = 0.0
    lower_lid: float = 0.0
    inner_corner: float = 0.0
    eye_spacing: float = 0.0
    brow_arch: float = 0.0
    brow_inner: float = 0.0
    brow_thickness: float = 0.0
    bridge_width: float = 0.0
    nostril_width: float = 0.0
    tip_width: float = 0.0
    tip_height: float = 0.0
    upper_lip: float = 0.0
    lower_lip: float = 0.0
    mouth_corners: float = 0.0
    philtrum: float = 0.0
    chin_width: float = 0.0
    jaw_angle: float = 0.0
    forehead: float = 0.0
    temples: float = 0.0

    soften: int = 4  # mesh rings the falloff reaches; 0 moves only the named points

    def offsets(self, lm: np.ndarray) -> np.ndarray:
        """Per-landmark 2D offsets (478, 2) in pixels for the live face."""
        off = self._raw_offsets(lm)
        if self.soften > 0 and np.abs(off).max() > 1e-6:
            off = _soften(off, self.soften)
        return off

    def _raw_offsets(self, lm: np.ndarray) -> np.ndarray:
        off = np.zeros((len(lm), 2), np.float64)
        p = lm[:, :2].astype(np.float64)
        re, le = p[R.RIGHT_EYE].mean(0), p[R.LEFT_EYE].mean(0)
        ex = le - re
        iod = float(np.linalg.norm(ex))
        if iod < 1e-3:
            return off
        ux = ex / iod
        uy = np.array([-ux[1], ux[0]])  # points down the face

        def local(idx, center):
            d = p[idx] - center
            return d @ ux, d @ uy

        if self.eye_open:
            for eye, center_i, ring in ((R.RIGHT_EYE, R.RIGHT_IRIS_CENTER, R.RIGHT_IRIS_RING),
                                        (R.LEFT_EYE, R.LEFT_IRIS_CENTER, R.LEFT_IRIS_RING)):
                c = p[eye].mean(0)
                u, v = local(eye, c)
                off[eye] += np.outer(u * 0.25 * self.eye_open, ux) + np.outer(v * self.eye_open, uy)
                # The iris grows a little and stays round.
                iris = [center_i] + ring
                u, v = local(iris, c)
                k = 0.3 * self.eye_open
                off[iris] += np.outer(u * k, ux) + np.outer(v * k, uy)

        if self.eye_size:
            for eye, center_i, ring in ((R.RIGHT_EYE, R.RIGHT_IRIS_CENTER, R.RIGHT_IRIS_RING),
                                        (R.LEFT_EYE, R.LEFT_IRIS_CENTER, R.LEFT_IRIS_RING)):
                idx = eye + [center_i] + ring
                off[idx] += (p[idx] - p[eye].mean(0)) * self.eye_size

        if self.eye_tilt:
            # Points beyond the eye center move up (outward side) or down
            # (inner side) in proportion to their distance from it.
            for eye, outward in ((R.RIGHT_EYE, -1.0), (R.LEFT_EYE, 1.0)):
                u, _ = local(eye, p[eye].mean(0))
                off[eye] -= np.outer(u * outward * self.eye_tilt, uy)

        if self.brow_height:
            for brow, eye in ((R.RIGHT_BROW, R.RIGHT_EYE), (R.LEFT_BROW, R.LEFT_EYE)):
                gap = float((p[eye].mean(0) - p[brow].mean(0)) @ uy)
                off[brow] -= np.outer(np.full(len(brow), gap * self.brow_height), uy)

        mid = p[[R.NOSE_TIP, 168, 6]].mean(0)
        if self.cheekbones:
            eye_line = (re + le) / 2
            _, v = local(R.FACE_OVAL, eye_line)
            u, _ = local(R.FACE_OVAL, mid)
            # Most change half way between the eyes and the nose tip.
            v_cb = 0.5 * float((p[R.NOSE_TIP] - eye_line) @ uy)
            weight = np.exp(-0.5 * ((v - v_cb) / max(0.6 * abs(v_cb) + 1.0, 1.0)) ** 2)
            off[R.FACE_OVAL] += np.outer(u * self.cheekbones * weight, ux)

        if self.face_length:
            eye_line = (re + le) / 2
            _, v = local(np.arange(len(p)), eye_line)
            off += np.outer(np.maximum(v, 0.0) * self.face_length, uy)

        if self.nose_width:
            u, _ = local(R.NOSE, mid)
            off[R.NOSE] += np.outer(u * self.nose_width, ux)
        if self.nose_length:
            # 168 sits between the eyes and stays put; the tip moves the most.
            _, v = local(R.NOSE, p[168])
            off[R.NOSE] += np.outer(np.maximum(v, 0.0) * self.nose_length, uy)

        if self.face_width:
            eye_line = (re + le) / 2
            chin_v = float((p[152] - eye_line) @ uy)
            u, v = local(R.FACE_OVAL, mid)
            _, v_eye = local(R.FACE_OVAL, eye_line)
            # No change at eye level, full change from the mouth down.
            weight = np.clip(v_eye / max(0.6 * chin_v, 1e-3), 0.0, 1.0)
            off[R.FACE_OVAL] += np.outer(u * self.face_width * weight, ux)

        if self.chin_length:
            # Everything below the lower lip moves down, in proportion to how
            # far below the lip it is, so the chin tip moves the most.
            _, v = local(np.arange(len(p)), p[17])
            off += np.outer(np.maximum(v, 0.0) * self.chin_length, uy)

        if self.lips or self.mouth_width:
            c = p[R.LIPS_ALL].mean(0)
            u, v = local(R.LIPS_ALL, c)
            off[R.LIPS_ALL] += np.outer(u * (0.15 * self.lips + self.mouth_width), ux) + np.outer(v * self.lips, uy)

        self._fine_eyes(off, p, ux, uy, iod, local)
        self._fine_brows(off, p, ux, uy, local)
        self._fine_nose(off, p, ux, uy, local)
        self._fine_mouth(off, p, ux, uy, local)
        self._fine_face(off, p, ux, uy, re, le, local)
        return off

    def _fine_eyes(self, off, p, ux, uy, iod, local) -> None:
        if not (self.upper_lid or self.lower_lid or self.inner_corner or self.eye_spacing):
            return
        for eye, outer, inner, top, bottom, iris_c, iris_r, outward in EYES:
            c = 0.5 * (p[outer] + p[inner])
            half_w = max(0.5 * float(np.linalg.norm(p[outer] - p[inner])), 1.0)
            eye_h = max(float(np.linalg.norm(p[top] - p[bottom])), 1.0)
            u, v = local(eye, c)
            # 1 at the middle of the lid, 0 at the corners.
            lid = np.clip(1.0 - (u / half_w) ** 2, 0.0, 1.0)
            idx = np.asarray(eye)
            if self.upper_lid:
                up = v < 0
                off[idx[up]] -= np.outer(lid[up] * self.upper_lid * eye_h, uy)
            if self.lower_lid:
                down = v > 0
                off[idx[down]] += np.outer(lid[down] * self.lower_lid * eye_h, uy)
            if self.inner_corner:
                # The corner itself fully, its two contour neighbors half.
                k = eye.index(inner)
                for j, w in ((k, 1.0), (k - 1, 0.5), ((k + 1) % len(eye), 0.5)):
                    off[eye[j]] += (-outward * ux * 0.25 * half_w + uy * 0.12 * eye_h) * self.inner_corner * w
            if self.eye_spacing:
                group = eye + [iris_c] + iris_r
                off[group] += outward * ux * 0.5 * iod * self.eye_spacing

    def _fine_brows(self, off, p, ux, uy, local) -> None:
        if not (self.brow_arch or self.brow_inner or self.brow_thickness or self.eye_spacing):
            return
        for (brow, eye, outward), (_, _, _, top, *_rest) in zip(BROWS, EYES):
            gap = max(float((p[top] - p[brow].mean(0)) @ uy), 1.0)
            u, _ = local(brow, p[brow].mean(0))
            u = u * outward  # increases toward the outer end
            t = (u - u.min()) / max(float(np.ptp(u)), 1.0)  # 0 inner end, 1 outer end
            idx = np.asarray(brow)
            if self.brow_arch:
                off[idx] -= np.outer(_bump(t, 0.65, 0.3) * self.brow_arch * gap, uy)
            if self.brow_inner:
                off[idx] -= np.outer((1.0 - t) ** 2 * self.brow_inner * gap, uy)
            if self.brow_thickness:
                # The list is the lower edge (5 points) then the upper edge.
                lower, upper = idx[:5], idx[5:]
                thick = max(float(((p[lower] - p[upper[::-1]]) @ uy).mean()), 1.0)
                off[upper] -= uy * 0.7 * thick * self.brow_thickness
                off[lower] += uy * 0.3 * thick * self.brow_thickness
            if self.eye_spacing:
                # Brows follow the eyes part of the way.
                off[idx] += outward * ux * 0.3 * float(np.linalg.norm(p[263] - p[33])) * 0.5 * self.eye_spacing

    def _fine_nose(self, off, p, ux, uy, local) -> None:
        if not (self.bridge_width or self.nostril_width or self.tip_width or self.tip_height):
            return
        nose = np.asarray(R.NOSE)
        length = max(float((p[R.SUBNASALE] - p[168]) @ uy), 1.0)
        nose_w = max(float(np.linalg.norm(p[R.NOSE_BASE_LEFT] - p[R.NOSE_BASE_RIGHT])), 1.0)
        axis = 0.5 * (p[168] + p[R.SUBNASALE])
        u, _ = local(nose, axis)
        _, v = local(nose, p[168])
        vn = v / length  # 0 between the eyes, 1 under the nose
        if self.bridge_width:
            w = 1.0 - np.clip((vn - 0.5) / 0.25, 0.0, 1.0)
            off[nose] += np.outer(u * self.bridge_width * w, ux)
        if self.nostril_width:
            w = np.clip((vn - 0.55) / 0.25, 0.0, 1.0)
            off[nose] += np.outer(u * self.nostril_width * w, ux)
        tip = _bump(vn, 0.88, 0.16) * _bump(u / nose_w, 0.0, 0.3)
        if self.tip_width:
            off[nose] += np.outer(u * self.tip_width * tip, ux)
        if self.tip_height:
            off[nose] -= np.outer(tip * self.tip_height * 0.25 * length, uy)

    def _fine_mouth(self, off, p, ux, uy, local) -> None:
        if not (self.upper_lip or self.lower_lip or self.mouth_corners or self.philtrum):
            return
        lips = np.asarray(R.LIPS_ALL)
        line = 0.5 * (p[13] + p[14])  # between the lips
        u, v = local(lips, line)
        half_w = max(0.5 * float(np.linalg.norm(p[291] - p[61])), 1.0)
        if self.upper_lip:
            off[lips] -= np.outer(np.maximum(-v, 0.0) * self.upper_lip, uy)
        if self.lower_lip:
            off[lips] += np.outer(np.maximum(v, 0.0) * self.lower_lip, uy)
        if self.mouth_corners:
            w = np.clip(np.abs(u) / half_w, 0.0, 1.0) ** 4
            off[lips] -= np.outer(w * self.mouth_corners * 0.2 * half_w, uy)
        if self.philtrum:
            gap = max(float((p[0] - p[R.SUBNASALE]) @ uy), 1.0)
            off[lips] += uy * self.philtrum * gap

    def _fine_face(self, off, p, ux, uy, re, le, local) -> None:
        if not (self.chin_width or self.jaw_angle or self.forehead or self.temples):
            return
        oval = np.asarray(R.FACE_OVAL)
        eye_line = (re + le) / 2
        mid = p[[R.NOSE_TIP, 168, 6]].mean(0)
        u, _ = local(oval, mid)
        _, v = local(oval, eye_line)
        chin_v = max(float((p[152] - eye_line) @ uy), 1.0)
        vn = v / chin_v  # 0 at eye level, 1 at the chin tip
        if self.chin_width:
            off[oval] += np.outer(u * self.chin_width * _bump(vn, 1.0, 0.22), ux)
        if self.jaw_angle:
            off[oval] += np.outer(u * self.jaw_angle * _bump(vn, 0.7, 0.16), ux)
        brow_v = min(float(((p[R.RIGHT_BROW + R.LEFT_BROW].mean(0) - eye_line) @ uy)), -1.0)
        if self.temples:
            off[oval] += np.outer(u * self.temples * _bump(v, brow_v, 0.6 * abs(brow_v)), ux)
        if self.forehead:
            # Everything above the brows rises, the hairline the most.
            _, v_all = local(np.arange(len(p)), eye_line)
            rise = np.maximum(brow_v - v_all, 0.0) * self.forehead
            off -= np.outer(rise, uy)


def _soften(off: np.ndarray, steps: int, carry: float = 0.75) -> np.ndarray:
    """Let mesh points next to moved points follow part of the way.

    Points a slider moved keep their offsets. Every other point takes the
    mean offset of its mesh neighbors, scaled by `carry`, once per step, so
    the movement fades out over a few rings of the mesh.
    """
    moved = np.abs(off).sum(1) > 1e-6
    out = off.copy()
    free = ~moved
    free[468:] = False  # the iris points are not in the mesh
    rows, cols, weights = _SMOOTHER
    n = len(out)
    for _ in range(steps):
        # Neighbor mean of every point, as a sparse sum over the mesh edges.
        spread = np.stack([np.bincount(rows, weights * out[cols, c], minlength=n) for c in range(2)], 1)
        out[free] = carry * spread[free]
    return out


class ShapeMorph:
    """The shape effect: reference shape difference plus the hand-set sliders."""

    name = "shape"

    def __init__(self, delta: ShapeDelta | None, sliders: ShapeSliders, strength: float = 1.0, enabled: bool = True,
                 refresh_every: int = 1):
        self.delta = delta
        self.sliders = sliders
        self.strength = strength
        self.enabled = enabled
        self.warper = ShapeWarper()
        # Live video works the slider offsets out every `refresh_every` frames.
        # In between, the last ones are kept in the face's own frame (along and
        # across the eye line, per eye distance) and placed on the current face.
        self.refresh_every = max(1, int(refresh_every))
        self._cached: np.ndarray | None = None
        self._cached_key: tuple | None = None
        self._age = 0

    def _slider_offsets(self, landmarks: np.ndarray) -> np.ndarray:
        p = landmarks[:, :2].astype(np.float64)
        ex = p[R.LEFT_EYE].mean(0) - p[R.RIGHT_EYE].mean(0)
        iod = float(np.linalg.norm(ex))
        if iod < 1e-3:
            return np.zeros((len(landmarks), 2))
        basis = np.stack([ex / iod, np.array([-ex[1], ex[0]]) / iod])  # rows: ux, uy
        key = tuple(vars(self.sliders).values())
        if self._cached is None or key != self._cached_key or self._age + 1 >= self.refresh_every:
            off = self.sliders.offsets(landmarks)
            self._cached = (off @ basis.T) / iod
            self._cached_key = key
            self._age = 0
            return off
        self._age += 1
        return (self._cached @ basis) * iod

    def apply(self, frame: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
        """Warp `frame` in place; return the landmarks of the warped face."""
        target, maps = self.plan(frame.shape, landmarks)
        self.warper.draw(frame, maps)
        return target

    def plan(self, frame_shape, landmarks: np.ndarray, over_swap: bool = False):
        """The warped face's landmarks and the maps for `warper.draw`.

        Over the face swap, which already carries the target's eyes, nose and
        mouth, jaw and chin changes alone take a shorter way: only the picture
        below the nose bridge is worked out, and lips and nose stay put.
        """
        set_sliders = {k for k, v in vars(self.sliders).items() if k != "soften" and v}
        if over_swap and set_sliders <= set(JAW_SLIDERS):
            return self._plan_jaw(frame_shape, landmarks)
        target = self._target(landmarks)
        return target, self.warper.maps(frame_shape, landmarks, target)

    def _plan_jaw(self, frame_shape, landmarks: np.ndarray):
        target = self._target(landmarks)
        p = landmarks[:, :2]
        eye_line = 0.5 * (p[R.RIGHT_EYE].mean(0) + p[R.LEFT_EYE].mean(0))
        down = p[R.CHIN] - eye_line
        length = max(float(np.hypot(*down)), 1.0)
        # 0 at the eyes and 1 at the chin; the change fades in below the cheekbones.
        t = np.clip(((p - eye_line) @ (down / length) / length - 0.25) / 0.3, 0.0, 1.0)
        weight = t * t * (3.0 - 2.0 * t)
        weight[_LIPS_AND_NOSE] = 0.0
        target = landmarks + (target - landmarks) * weight[:, None].astype(np.float32)
        top = float(p[weight > 0, 1].min()) - 0.1 * length if (weight > 0).any() else 0.0
        return target, self.warper.maps(frame_shape, landmarks, target, top=top)

    def _target(self, landmarks: np.ndarray) -> np.ndarray:
        target = landmarks.copy()
        if self.delta is not None:
            target = self.delta.target_landmarks(landmarks, self.strength)
        target[:, :2] += (self._slider_offsets(landmarks) * self.strength).astype(np.float32)
        return target
