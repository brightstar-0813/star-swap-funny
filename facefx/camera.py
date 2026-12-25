"""Find the real webcam: list cameras by name, skip virtual ones and black feeds.

Once OBS is installed, "OBS Virtual Camera" shows up as an ordinary webcam,
often as index 0. Reading from it while also sending to it gives a black
picture, so virtual cameras are never picked automatically.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

import cv2
import numpy as np

# Lower-case name fragments of virtual camera drivers.
VIRTUAL_NAME_PARTS = (
    "obs virtual", "obs-camera", "unity video capture", "virtual cam", "virtual camera",
    "snap camera", "manycam", "xsplit", "splitcam", "vcam", "youcam", "nvidia broadcast",
)


@dataclass
class CameraDevice:
    index: int
    name: str

    @property
    def is_virtual(self) -> bool:
        n = self.name.lower()
        return any(part in n for part in VIRTUAL_NAME_PARTS)

    def __str__(self) -> str:
        return f"{self.index}: {self.name}" + ("  (virtual, skipped)" if self.is_virtual else "")


def list_cameras(max_unnamed: int = 5) -> list[CameraDevice]:
    """Cameras in OpenCV's DirectShow index order, with names when available."""
    if sys.platform == "win32":
        try:
            from cv2_enumerate_cameras import enumerate_cameras

            found = [CameraDevice(c.index, c.name) for c in enumerate_cameras(cv2.CAP_DSHOW)]
            if found:
                return found
        except Exception as exc:  # the name lookup is a convenience; fall back to plain indexes
            print(f"(could not read camera names: {exc})")
    return [CameraDevice(i, f"camera {i}") for i in range(max_unnamed)]


def media_foundation_index(index: int) -> int | None:
    """The Media Foundation index of the camera at a DirectShow index.

    The two systems number cameras differently, so the same number can be
    another camera. Cameras are matched by name (and by position among equal
    names). None means Media Foundation does not have this camera.
    """
    try:
        from cv2_enumerate_cameras import enumerate_cameras

        dshow = [(c.index, c.name) for c in enumerate_cameras(cv2.CAP_DSHOW)]
        msmf = [(c.index, c.name) for c in enumerate_cameras(cv2.CAP_MSMF)]
    except Exception:  # no names available: the plain index is the only guess
        return index
    name = next((n for i, n in dshow if i == index), None)
    if name is None:
        return None if dshow else index
    nth = [i for i, n in dshow if n == name].index(index)
    same = [i for i, n in msmf if n == name]
    return same[nth] if nth < len(same) else None


def _configure(cap: cv2.VideoCapture, width: int, height: int, fps: int, fourcc_first: bool) -> tuple[int, int]:
    mjpg = cv2.VideoWriter_fourcc(*"MJPG")
    if fourcc_first:
        cap.set(cv2.CAP_PROP_FOURCC, mjpg)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if not fourcc_first:
        cap.set(cv2.CAP_PROP_FOURCC, mjpg)
    cap.set(cv2.CAP_PROP_FPS, fps)
    # On DirectShow, setting the frame rate can quietly go back to uncompressed
    # video, which USB 2.0 carries at only about 10 fps in 720p. Ask again, last.
    if int(cap.get(cv2.CAP_PROP_FOURCC)) != mjpg:
        cap.set(cv2.CAP_PROP_FOURCC, mjpg)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))


def video_format(cap: cv2.VideoCapture) -> str:
    """The camera's pixel format, such as "MJPG" or "YUY2"; empty when the driver does not say."""
    code = int(cap.get(cv2.CAP_PROP_FOURCC))
    text = "".join(chr((code >> 8 * i) & 0xFF) for i in range(4)) if code > 0 else ""
    return text if text.isalnum() and text.isascii() else ""


def open_camera(index: int, width: int, height: int, fps: int) -> cv2.VideoCapture:
    """Open a webcam by index at the largest size up to width x height it gives.

    Drivers differ in whether they accept the MJPG format before or after the
    frame size, and DirectShow and Media Foundation can give different sizes,
    so all four combinations are tried until one reaches the requested size.
    """
    backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF] if sys.platform == "win32" else [cv2.CAP_ANY]
    best, best_area = None, -1
    for backend in backends:
        number = media_foundation_index(index) if backend == cv2.CAP_MSMF else index
        if number is None:
            continue
        for fourcc_first in (True, False):
            cap = cv2.VideoCapture(number, backend)
            if not cap.isOpened():
                cap.release()
                break  # this backend cannot open the camera at all
            w, h = _configure(cap, width, height, fps, fourcc_first)
            if w >= width and h >= height:
                if best is not None:
                    best.release()
                return cap
            if w * h > best_area:
                if best is not None:
                    best.release()
                best, best_area = cap, w * h
            else:
                cap.release()
    return best if best is not None else cv2.VideoCapture()


def first_live_frame(cap: cv2.VideoCapture, tries: int = 30, min_brightness: float = 8.0):
    """Read until a frame that is not black arrives (cameras often start black).

    Returns (frame, None) on success, or (None, reason) when the camera gives
    no frames or only black ones.
    """
    last = None
    for _ in range(tries):
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        last = frame
        if float(np.mean(frame)) >= min_brightness:
            return frame, None
    if last is None:
        return None, "gives no picture"
    return None, "gives only a black picture (privacy shutter closed, or camera in use?)"


def pick_camera(devices: list[CameraDevice], preferred: str, width: int, height: int, fps: int,
                start_after: int | None = None, verbose: bool = True):
    """Open the first usable camera.

    `preferred` is a config value: empty, an index ("1") or part of a camera
    name ("logitech"). It is tried first. Virtual cameras are skipped unless
    named explicitly. With `start_after`, the search starts after that index
    and wraps around (used by the switch-camera key).
    Returns (capture, first frame, device) or None.
    """
    order = list(devices)
    if start_after is not None:
        pos = next((i for i, d in enumerate(order) if d.index == start_after), -1)
        order = order[pos + 1:] + order[:pos + 1]

    wanted: list[CameraDevice] = []
    if preferred:
        p = preferred.strip().lower()
        wanted = [d for d in order if (p.isdigit() and d.index == int(p)) or (not p.isdigit() and p in d.name.lower())]
        if not wanted and verbose:
            print(f"Camera {preferred!r} from config.toml not found; trying the others.")
    rest = [d for d in order if d not in wanted and not d.is_virtual]

    for dev in wanted + rest:
        cap = open_camera(dev.index, width, height, fps)
        if not cap.isOpened():
            if verbose:
                print(f"  {dev.index}: {dev.name}: cannot be opened (not present, or in use by another app)")
            cap.release()
            continue
        frame, problem = first_live_frame(cap)
        if frame is not None:
            return cap, frame, dev
        if verbose:
            print(f"  {dev.index}: {dev.name}: {problem}")
        cap.release()
    return None
