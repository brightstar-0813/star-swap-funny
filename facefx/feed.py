"""Read frames and track the face on a thread of their own.

Decoding a camera picture and finding the face take about 13 ms. Done while the
previous frame is still being edited, they cost the live loop nothing. The loop
always gets the newest frame, so a slow moment drops frames and never adds delay.
"""

from __future__ import annotations

import threading
import time

import cv2
import numpy as np


class FrameFeed:
    def __init__(self, cap, tracker, size: tuple[int, int], first: np.ndarray | None = None,
                 keep_all: bool = False, loop: bool = False):
        self._cap = cap
        self._tracker = tracker
        self._size = size  # (width, height); other sizes are resized to it
        self._first = first
        self._keep_all = keep_all  # a video file: wait for the reader, never drop a frame
        self._loop = loop
        self._ready = threading.Condition()
        self._item: tuple[np.ndarray, np.ndarray | None, float] | None = None
        self._stop = False
        self._done = False
        self._thread = threading.Thread(target=self._run, name="camera-and-tracking", daemon=True)
        self._thread.start()

    def _read(self) -> np.ndarray | None:
        if self._first is not None:
            frame, self._first = self._first, None
            return frame
        ok, frame = self._cap.read()
        if not ok and self._loop:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self._cap.read()
        return frame if ok else None

    def _run(self) -> None:
        try:
            while not self._stop:
                frame = self._read()
                if frame is None:
                    break
                if (frame.shape[1], frame.shape[0]) != self._size:
                    frame = cv2.resize(frame, self._size, interpolation=cv2.INTER_AREA)
                t = time.perf_counter()
                landmarks = self._tracker.detect(frame)
                ms = (time.perf_counter() - t) * 1000
                with self._ready:
                    while self._keep_all and self._item is not None and not self._stop:
                        self._ready.wait(0.1)
                    self._item = (frame, landmarks, ms)
                    self._ready.notify_all()
        except Exception as exc:
            print(f"camera or tracking error: {exc!r}")
        finally:
            with self._ready:
                self._done = True
                self._ready.notify_all()

    def next(self) -> tuple[np.ndarray, np.ndarray | None, float] | None:
        """The newest frame not handed out yet, its landmarks and the tracking time
        in ms. Waits for one; None when the source has ended."""
        with self._ready:
            while self._item is None and not self._done:
                self._ready.wait(0.1)
            item, self._item = self._item, None
            self._ready.notify_all()
            return item

    def close(self) -> None:
        """Stop reading. Call before releasing the capture or closing the tracker."""
        self._stop = True
        with self._ready:
            self._ready.notify_all()
        self._thread.join(timeout=5)
