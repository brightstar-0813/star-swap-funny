"""Face landmark tracking with MediaPipe Face Landmarker and hair segmentation."""

from __future__ import annotations

import contextlib
import os
import sys
import threading
import time

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from facefx.models import FACE_LANDMARKER, HAIR_SEGMENTER, model_path
from facefx.smoothing import HeadMotionFilter


@contextlib.contextmanager
def quiet_native_stderr():
    """Hide C++ log lines printed while MediaPipe creates or closes a model.

    Python exceptions still propagate; only text written to file descriptor 2
    by native code is dropped.
    """
    sys.stderr.flush()
    try:
        saved = os.dup(2)
    except OSError:  # no console attached
        yield
        return
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, 2)
        yield
    finally:
        os.dup2(saved, 2)
        os.close(devnull)
        os.close(saved)


def _to_mp_image(frame_bgr: np.ndarray) -> mp.Image:
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)


class FaceTracker:
    """Return 478 landmarks per frame as a float32 (478, 3) array in pixels.

    mode="image" treats every call independently. mode="video" uses
    MediaPipe's tracking between frames and smooths the output.
    """

    def __init__(self, mode: str = "image", min_cutoff: float = 1.0, beta: float = 0.02):
        running = vision.RunningMode.VIDEO if mode == "video" else vision.RunningMode.IMAGE
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path(FACE_LANDMARKER)),
            running_mode=running,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        with quiet_native_stderr():
            self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._video = mode == "video"
        self._last_ts = -1
        self._frames = 0
        self._filter = HeadMotionFilter(min_cutoff=min_cutoff, beta=beta) if self._video else None

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int | None = None) -> np.ndarray | None:
        image = _to_mp_image(frame_bgr)
        if self._video:
            if timestamp_ms is None:
                timestamp_ms = int(time.monotonic() * 1000)
            # VIDEO mode rejects timestamps that do not increase.
            timestamp_ms = max(int(timestamp_ms), self._last_ts + 1)
            self._last_ts = timestamp_ms
            # MediaPipe smooths video landmarks by their timestamps, which makes them
            # trail the face. Frames a second apart get almost none of that.
            self._frames += 1
            result = self._landmarker.detect_for_video(image, self._frames * 1000)
        else:
            result = self._landmarker.detect(image)

        if not result.face_landmarks:
            if self._filter is not None:
                self._filter.reset()
            return None

        h, w = frame_bgr.shape[:2]
        pts = np.array([(p.x * w, p.y * h, p.z * w) for p in result.face_landmarks[0]],
                       dtype=np.float32)
        if self._filter is not None:
            pts = self._filter(pts, self._last_ts / 1000.0)
        return pts

    def close(self) -> None:
        with quiet_native_stderr():
            self._landmarker.close()


class HairSegmenter:
    """Soft hair mask (float32, 0..1, frame size) from MediaPipe's hair segmenter.

    `scale` < 1 runs the model on a downscaled copy; the mask is resized back.
    """

    HAIR_CLASS = 1  # masks are [background, hair]

    def __init__(self, scale: float = 1.0):
        self.scale = scale
        options = vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_path=model_path(HAIR_SEGMENTER)),
            running_mode=vision.RunningMode.IMAGE,
            output_category_mask=False,
            output_confidence_masks=True,
        )
        with quiet_native_stderr():
            self._segmenter = vision.ImageSegmenter.create_from_options(options)

    def hair_mask(self, frame_bgr: np.ndarray, full_size: bool = True) -> np.ndarray:
        """Hair confidence. With full_size=False it stays at the model input scale."""
        small = frame_bgr
        if self.scale != 1.0:
            small = cv2.resize(frame_bgr, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        result = self._segmenter.segment(_to_mp_image(small))
        conf = result.confidence_masks[self.HAIR_CLASS].numpy_view()
        conf = np.ascontiguousarray(conf.reshape(conf.shape[0], conf.shape[1]), dtype=np.float32)
        h, w = frame_bgr.shape[:2]
        if full_size and conf.shape != (h, w):
            conf = cv2.resize(conf, (w, h), interpolation=cv2.INTER_LINEAR)
        return conf

    def close(self) -> None:
        with quiet_native_stderr():
            self._segmenter.close()


class AsyncHairMask:
    """Run the hair segmenter on a worker thread and keep the main loop fast.

    `update()` hands the newest frame to the worker when it is idle and returns
    the most recent finished mask, moved to follow the head: a similarity
    transform from the landmarks the mask was made with to the current ones.
    """

    def __init__(self, segmenter: HairSegmenter):
        self._seg = segmenter
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._job: tuple[np.ndarray, np.ndarray | None] | None = None
        self._result: tuple[np.ndarray, np.ndarray | None] | None = None
        self._stop = False
        self._thread = threading.Thread(target=self._run, name="hair-segmenter", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while True:
            self._wake.wait()
            with self._lock:
                job, self._job = self._job, None
                self._wake.clear()
            if self._stop:
                return
            if job is None:
                continue
            frame, landmarks = job
            try:
                mask = self._seg.hair_mask(frame, full_size=False)
            except Exception as exc:  # a failed frame just keeps the old mask
                print(f"hair segmenter error: {exc!r}")
                continue
            with self._lock:
                self._result = (mask, landmarks)

    def update(self, frame_bgr: np.ndarray, landmarks: np.ndarray | None) -> np.ndarray | None:
        with self._lock:
            if self._job is None:
                self._job = (frame_bgr.copy(), None if landmarks is None else landmarks.copy())
                self._wake.set()
            result = self._result
        if result is None:
            return None
        mask, then = result
        h, w = mask.shape
        fh, fw = frame_bgr.shape[:2]
        if abs(fw / w - fh / h) > 0.05:  # frame size changed since this mask
            return None
        if then is None or landmarks is None:
            return mask
        src = np.ascontiguousarray(then[:468, :2], dtype=np.float32)
        dst = np.ascontiguousarray(landmarks[:468, :2], dtype=np.float32)
        m, _ = cv2.estimateAffinePartial2D(src, dst)
        if m is None:
            return mask
        # The transform is in frame pixels; the mask is smaller by `s`.
        s = w / fw
        m[:, 2] *= s
        return cv2.warpAffine(mask, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

    def close(self) -> None:
        self._stop = True
        self._wake.set()
        self._thread.join(timeout=2)
