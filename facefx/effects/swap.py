"""Neural face swap toward the reference photo, on every frame and on the CPU.

Two models are involved:

- The teacher, inswapper_128 (the model LocalFaceSwap uses), can put any face on
  any other. It takes most of a second per picture on a CPU, too slow for video.
- The student is a small network that knows only one job: this user, this target.
  `python -m facefx learn` trains it from the teacher's results. It takes a few
  milliseconds, so live video runs it on every frame and nothing lags behind.

Both turn an aligned 128 px face crop into a swapped one. Only the *change* they
make is added to the frame, so the picture keeps its own sharpness and light.
"""

from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from facefx import regions as R
from facefx.imaging import shrink
from facefx.models import FACE_EMBEDDER, SWAP_EMAP, SWAP_MODEL, SWAP_STUDENT, find_model

# Where ArcFace expects the eyes, nose tip and mouth corners in a 112 px crop.
_ARCFACE = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                     [41.5493, 92.3655], [70.7299, 92.2041]], np.float32)
_KEYPOINTS = [R.RIGHT_IRIS_CENTER, R.LEFT_IRIS_CENTER, R.NOSE_TIP, 61, 291]
PATCH = 128
_STUDENT_THREADS = 6


def align(landmarks: np.ndarray, size: int = PATCH) -> np.ndarray | None:
    """2x3 transform from the frame to the models' `size` px face crop."""
    dst = _ARCFACE + np.array([8.0 if size == PATCH else 0.0, 0.0], np.float32)
    # Plain least squares over all five points: a robust fit drops one of them
    # and picks a different one from frame to frame, which makes the crop jump.
    src = landmarks[_KEYPOINTS, :2].astype(np.float64)
    a, b = src - src.mean(0), dst - dst.mean(0)
    n = float((a ** 2).sum())
    if n < 1e-6:
        return None
    c = float((a * b).sum()) / n
    s = float((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum()) / n
    m = np.array([[c, -s], [s, c]])
    return np.column_stack([m, dst.mean(0) - m @ src.mean(0)]).astype(np.float32)


def crop_face(frame: np.ndarray, m: np.ndarray) -> np.ndarray:
    """The aligned crop, averaged rather than skipped over when the face is large."""
    f = max(1, int(1.0 / max(float(np.hypot(m[0, 0], m[1, 0])), 1e-3)))
    if f > 1:
        # Shrink only the part of the frame the crop covers.
        corners = np.array([[0, 0], [PATCH, 0], [0, PATCH], [PATCH, PATCH]], np.float32)
        inv = cv2.invertAffineTransform(m)
        pts = corners @ inv[:, :2].T + inv[:, 2]
        h, w = frame.shape[:2]
        x0, y0 = np.clip(np.floor(pts.min(0)).astype(int) - f, 0, [w - 1, h - 1])
        x1, y1 = np.clip(np.ceil(pts.max(0)).astype(int) + f, [x0 + 1, y0 + 1], [w, h])
        frame = shrink(frame[y0:y1, x0:x1], f)
        m = m.copy()
        m[:, 2] += m[:, :2] @ np.array([x0 + 0.5 * (f - 1), y0 + 0.5 * (f - 1)], np.float32)
        m[:, :2] *= f
    return cv2.warpAffine(frame, m, (PATCH, PATCH), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _to_input(patch_bgr: np.ndarray) -> np.ndarray:
    return (patch_bgr[..., ::-1].astype(np.float32) / 255.0).transpose(2, 0, 1)[None]


def _from_output(y: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(np.clip(y, 0.0, 1.0).transpose(1, 2, 0)[..., ::-1]) * 255.0


def _session(path, provider: str = "CPUExecutionProvider", threads: int = 0):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    if provider == "DmlExecutionProvider":  # DirectML does not support memory patterns
        opts.enable_mem_pattern = False
    elif threads:
        opts.intra_op_num_threads = threads
        # Waiting threads would otherwise spin and take the cores tracking needs.
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(str(path), opts, providers=[provider])


def reference_key(reference_bgr: np.ndarray) -> str:
    """Identifies the target photo a student was trained for."""
    return hashlib.sha256(reference_bgr.tobytes()).hexdigest()[:16]


class Teacher:
    """inswapper_128 with the identity of the reference photo. For stills and learning."""

    def __init__(self, reference_bgr: np.ndarray, reference_landmarks: np.ndarray, use_gpu: bool = False):
        paths = {n: find_model(n) for n in (SWAP_MODEL, SWAP_EMAP, FACE_EMBEDDER)}
        if any(p is None for p in paths.values()):
            raise FileNotFoundError("models missing; run scripts/get_swap_models.py")
        embedder = _session(paths[FACE_EMBEDDER])
        crop = cv2.warpAffine(reference_bgr, align(reference_landmarks, 112), (112, 112), flags=cv2.INTER_AREA)
        x = ((crop[..., ::-1].astype(np.float32) - 127.5) / 127.5).transpose(2, 0, 1)[None]
        emb = embedder.run(None, {embedder.get_inputs()[0].name: x})[0][0]
        latent = (emb / np.linalg.norm(emb)) @ np.load(paths[SWAP_EMAP])
        self._latent = (latent / np.linalg.norm(latent)).astype(np.float32)[None]
        self.device = "CPU"
        self._net = None
        if use_gpu:
            try:
                self._net = _session(paths[SWAP_MODEL], "DmlExecutionProvider")
                self.swap(np.full((PATCH, PATCH, 3), 128, np.uint8))
                self.device = "GPU"
            except Exception:
                self._net = None
        if self._net is None:
            self._net = _session(paths[SWAP_MODEL])

    def swap(self, patch_bgr: np.ndarray) -> np.ndarray:
        """Swap an aligned crop; returns float32 BGR, 0 to 255."""
        y = self._net.run(None, {"target": _to_input(patch_bgr), "source": self._latent})[0][0]
        if not np.isfinite(y).all():
            raise RuntimeError("the swap model returned invalid values")
        return _from_output(y)


class Student:
    """The small network made by `facefx learn`."""

    def __init__(self, path: Path, key: str | None = None):
        self._net = _session(path, threads=_STUDENT_THREADS)
        made_for = self._net.get_modelmeta().custom_metadata_map.get("reference", "")
        if key is not None and made_for != key:
            raise ValueError("this face was learned for another target photo; run: .venv\\Scripts\\python -m facefx learn")
        self._name = self._net.get_inputs()[0].name

    def swap(self, patch_bgr: np.ndarray) -> np.ndarray:
        return _from_output(self._net.run(None, {self._name: _to_input(patch_bgr)})[0][0])


class FaceSwap:
    def __init__(self, reference_bgr: np.ndarray, reference_landmarks: np.ndarray, strength: float = 1.0,
                 enabled: bool = True, skin_detail: float = 1.0, live_lips: float = 0.5, live_nose: float = 0.85,
                 live: bool = False, engine=None):
        self.enabled = enabled
        self.strength = strength
        self.skin_detail = skin_detail  # how much of your own fine skin texture stays, 0 to 1
        self.live_lips = live_lips  # 0 = swapped lips, 1 = your own lips
        self.own_eyes = False  # leave the eye openings as the camera sees them
        self.live_nose = live_nose  # the same for the nose tip and nostrils
        self.status = "off"
        self._reference = (reference_bgr, reference_landmarks)
        self._live = live
        self._engine = engine
        self._failed = False
        self._worker: ThreadPoolExecutor | None = None

    def _load(self) -> bool:
        if self._engine is None and not self._failed:
            try:
                path = find_model(SWAP_STUDENT)
                if not self._live:  # a still photo has time for the full model
                    try:
                        self._engine = Teacher(*self._reference)
                        self.status = "full model"
                        return True
                    except FileNotFoundError:
                        pass
                if path is None:
                    raise FileNotFoundError("not learned yet; run: .venv\\Scripts\\python -m facefx learn")
                self._engine = Student(path, reference_key(self._reference[0]))
                self.status = "on, every frame, on the CPU"
            except Exception as exc:
                self._failed = True
                self.status = str(exc)
                print(f"face swap not available: {exc}")
        return self._engine is not None

    def _masks(self, landmarks: np.ndarray, m: np.ndarray) -> tuple[np.ndarray, ...]:
        """In the crop: how much of the change to apply, how much live fine detail to
        take out, where the live skin texture goes back into the swapped face, and the
        eye openings."""
        pts = landmarks[:, :2] @ m[:, :2].T + m[:, 2]

        def fill(*polys, value=1.0, on=None):
            mask = np.zeros((PATCH, PATCH), np.float32) if on is None else on
            for p in polys:
                cv2.fillPoly(mask, [np.round(p * 16).astype(np.int32)], value, lineType=cv2.LINE_AA, shift=4)
            return mask

        # Fade out inside the face outline, so there is no edge at the jaw or hairline.
        area = fill(pts[R.FACE_OVAL])
        area = cv2.erode(area, _DISC7, borderType=cv2.BORDER_CONSTANT, borderValue=0)
        lips = min(max(self.live_lips, 0.0), 1.0)
        if lips > 0:
            own = cv2.dilate(fill(pts[R.LIPS_OUTER]), _DISC3)
            area *= 1.0 - lips * own
        # The network smears the nose tip and nostrils; sharpening only hardens the
        # smear. `live_nose` brings the real ones back, fading out up the bridge.
        own_nose = min(max(self.live_nose, 0.0), 1.0)
        if own_nose > 0:
            tip = fill(cv2.convexHull(pts[_NOSE_TIP].astype(np.float32))[:, 0])
            area *= 1.0 - own_nose * cv2.GaussianBlur(cv2.dilate(tip, _DISC7), (0, 0), 2.5)
        fill(pts[R.LIPS_INNER], value=0.0, on=area)  # teeth and tongue are always the live ones
        area = cv2.GaussianBlur(area, (0, 0), 1.6)

        # Brows and the lower nose change shape. The live edges there would show
        # through as ghosts, so no live fine detail is kept on the nose and only
        # part of it on the brows, whose hairs a 128 px face cannot draw. The eyes do
        # not move and need theirs: a 128 px face has no sharp iris or lashes.
        nose = pts[[R.NOSE_BASE_RIGHT, R.SUBNASALE, R.NOSE_BASE_LEFT, 195]]
        moved = cv2.GaussianBlur(cv2.dilate(fill(nose, on=fill(pts[R.RIGHT_BROW], pts[R.LEFT_BROW], value=0.45)), _DISC7), (0, 0), 1.6)
        eyes = cv2.GaussianBlur(cv2.dilate(fill(pts[R.RIGHT_EYE], pts[R.LEFT_EYE]), _DISC3), (0, 0), 1.0)
        if self.own_eyes:
            area *= 1.0 - eyes
        keep = min(max(self.skin_detail, 0.0), 1.0) * (1.0 - moved)
        mouth = cv2.GaussianBlur(cv2.dilate(fill(pts[R.LIPS_OUTER]), _DISC3), (0, 0), 1.0)
        skin = keep * (1.0 - eyes) * (1.0 - mouth)
        return area, area * (1.0 - np.maximum(keep, eyes)), skin, eyes

    @staticmethod
    def _retexture(swapped: np.ndarray, patch: np.ndarray, skin: np.ndarray) -> np.ndarray:
        """Give the smooth network output the sharpness of the skin around it.

        The student averages pores and small marks away, so the face looks out
        of focus next to the forehead and neck. On skin its own faint texture
        is replaced by the live one; everywhere its edges are sharpened a bit.
        Live texture is limited in size, so real edges do not come back as ghosts.
        """
        own = swapped - cv2.GaussianBlur(swapped, (0, 0), _TEXTURE_SIZE)
        live = patch - cv2.GaussianBlur(patch, (0, 0), _TEXTURE_SIZE)
        texture = np.clip(live, -_TEXTURE, _TEXTURE) - np.clip(own, -_TEXTURE, _TEXTURE)
        w = skin[..., None]
        return swapped + w * texture + (1.0 - w) * _SHARPEN * own

    def apply(self, out: np.ndarray, landmarks: np.ndarray) -> None:
        """Swap the face in `out` in place."""
        job = self.start(out, landmarks)
        if job is not None:
            self.finish(out, job)

    def start(self, frame: np.ndarray, landmarks: np.ndarray):
        """Set the network going on this frame's face. Returns a job for `finish`,
        which must be called for the same frame, or None when there is nothing to do."""
        if self.strength <= 0 or not self._load():
            return None
        m = align(landmarks)
        if m is None:
            return None
        patch = crop_face(frame, m)
        if self._worker is None:
            self._worker = ThreadPoolExecutor(1, thread_name_prefix="face-swap")
        result = self._worker.submit(self._engine.swap, patch)
        return result, patch, m, landmarks, self._masks(landmarks, m)

    def finish(self, out: np.ndarray, job) -> None:
        """Wait for the network and put the swapped face into `out`."""
        result, patch, m, landmarks, (area, drop, skin, eyes) = job
        live = patch.astype(np.float32)
        change = self._retexture(result.result().astype(np.float32), live, skin) - live
        # The network turns the whites of the eyes blue. There only its light and dark
        # changes are used; the color stays the camera's.
        rows = np.flatnonzero(eyes.max(axis=1) > 0)
        if len(rows):
            part = change[rows[0]:rows[-1] + 1]
            gray = cv2.cvtColor(part, cv2.COLOR_BGR2GRAY)
            part += eyes[rows[0]:rows[-1] + 1, :, None] * (gray[..., None] - part)
        change *= area[..., None]
        layers = np.dstack([change, drop]) * np.float32(self.strength)

        # Back into the frame. The change is smooth, so for a large face it is placed at half size.
        h, w = out.shape[:2]
        lo, hi = landmarks[R.FACE_OVAL, :2].min(0), landmarks[R.FACE_OVAL, :2].max(0)
        x0, y0 = np.clip(np.floor(lo).astype(int), 0, [w, h]).tolist()
        x1, y1 = np.clip(np.ceil(hi).astype(int) + 1, 0, [w, h]).tolist()
        if x1 - x0 < 8 or y1 - y0 < 8:
            return
        scale = 1.0 / max(float(np.hypot(m[0, 0], m[1, 0])), 1e-6)  # frame px per crop px
        f = 2 if scale > 2.0 else 1
        size = (-(-(x1 - x0) // f), -(-(y1 - y0) // f))
        # From a pixel of the small box to the crop.
        back = m.copy()
        back[:, 2] += m[:, :2] @ np.array([x0 + 0.5 * (f - 1), y0 + 0.5 * (f - 1)], np.float32)
        back[:, :2] *= f
        placed = cv2.warpAffine(layers, back, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        region = out[y0:y1, x0:x1]
        # live + change - drop * (live - soft), with everything but `live` worked out small.
        # Differences up to _GRAIN are camera grain, not edges, and always stay.
        soft = cv2.GaussianBlur(shrink(region, f), (0, 0), max(1.15 * scale / f, 0.4)).astype(np.float32)
        drop = np.minimum(placed[..., 3], 1.0)
        drop3 = cv2.merge([drop, drop, drop])
        add = cv2.add(placed[..., :3], cv2.multiply(soft, drop3))
        keep = 1.0 - drop3
        if f > 1:
            full = (size[0] * f, size[1] * f)
            add = cv2.resize(add, full, interpolation=cv2.INTER_LINEAR)[:y1 - y0, :x1 - x0]
            keep = cv2.resize(keep, full, interpolation=cv2.INTER_LINEAR)[:y1 - y0, :x1 - x0]
            soft = cv2.resize(soft, full, interpolation=cv2.INTER_LINEAR)[:y1 - y0, :x1 - x0]
        # A few rows at a time, so the work stays in the CPU's cache.
        for y in range(0, y1 - y0, _ROWS):
            part, k = region[y:y + _ROWS], keep[y:y + _ROWS]
            grain = cv2.subtract(part, soft[y:y + _ROWS], dtype=cv2.CV_32F)
            np.clip(grain, -_GRAIN, _GRAIN, out=grain)
            mixed = cv2.add(cv2.multiply(part, k, dtype=cv2.CV_32F), add[y:y + _ROWS])
            mixed += grain * (1.0 - k)
            np.rint(np.clip(mixed, 0, 255, out=mixed), out=mixed)
            part[:] = mixed.astype(np.uint8)


_TEXTURE = 12.0  # largest live skin detail put back, in 8-bit steps
_TEXTURE_SIZE = 2.5  # blur in crop px that separates texture from shading
_GRAIN = 4.0  # 8-bit steps
_SHARPEN = 0.6
_ROWS = 32  # rows blended at once
_NOSE_TIP = [5, 45, 275, 129, 358, 98, 327, 2, 4]  # tip, wings and nostrils
_DISC3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
_DISC7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
