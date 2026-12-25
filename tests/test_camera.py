import numpy as np

from facefx import camera as C


class FakeCap:
    def __init__(self, frames, opened=True):
        self.frames, self.opened, self.released = list(frames), opened, False

    def isOpened(self):
        return self.opened

    def read(self):
        return (True, self.frames.pop(0)) if self.frames else (False, None)

    def release(self):
        self.released = True


BLACK = np.zeros((36, 64, 3), np.uint8)
LIVE = np.full((36, 64, 3), 120, np.uint8)


def _patch(monkeypatch, feeds):
    opened = []

    def fake_open(index, *_):
        opened.append(index)
        return FakeCap(*feeds[index]) if index in feeds else FakeCap([], opened=False)

    monkeypatch.setattr(C, "open_camera", fake_open)
    return opened


DEVICES = [C.CameraDevice(0, "OBS Virtual Camera"), C.CameraDevice(1, "Integrated Webcam"),
           C.CameraDevice(2, "Logitech C920")]


def test_virtual_names_are_recognised():
    assert DEVICES[0].is_virtual
    assert C.CameraDevice(3, "Unity Video Capture").is_virtual
    assert not DEVICES[1].is_virtual and not DEVICES[2].is_virtual


def test_obs_first_is_skipped(monkeypatch):
    opened = _patch(monkeypatch, {0: ([LIVE] * 3,), 1: ([LIVE] * 3,)})
    cap, frame, dev = C.pick_camera(DEVICES, "", 1280, 720, 30, verbose=False)
    assert dev.index == 1 and 0 not in opened


def test_black_camera_is_skipped(monkeypatch):
    _patch(monkeypatch, {1: ([BLACK] * 40,), 2: ([BLACK, LIVE],)})
    _, frame, dev = C.pick_camera(DEVICES, "", 1280, 720, 30, verbose=False)
    assert dev.index == 2 and frame.mean() > 100


def test_config_name_is_preferred(monkeypatch):
    _patch(monkeypatch, {1: ([LIVE],), 2: ([LIVE],)})
    *_, dev = C.pick_camera(DEVICES, "logitech", 1280, 720, 30, verbose=False)
    assert dev.index == 2


def test_switch_moves_to_next_and_wraps(monkeypatch):
    _patch(monkeypatch, {1: ([LIVE],), 2: ([LIVE],)})
    *_, dev = C.pick_camera(DEVICES, "", 1280, 720, 30, start_after=2, verbose=False)
    assert dev.index == 1


def test_nothing_usable_returns_none(monkeypatch):
    _patch(monkeypatch, {1: ([BLACK] * 40,)})
    assert C.pick_camera(DEVICES, "", 1280, 720, 30, verbose=False) is None


class FakeVC:
    """Stands in for cv2.VideoCapture; the size it gives depends on backend and set order."""

    def __init__(self, sizes, index, backend):
        self.sizes, self.backend, self.calls = sizes, backend, []
        self.released = False

    def isOpened(self):
        return self.backend in self.sizes

    def set(self, prop, value):
        self.calls.append(prop)
        return True

    def get(self, prop):
        import cv2
        fourcc_first = self.calls and self.calls[0] == cv2.CAP_PROP_FOURCC
        w, h = self.sizes[self.backend][0 if fourcc_first else 1]
        return w if prop == cv2.CAP_PROP_FRAME_WIDTH else h

    def release(self):
        self.released = True


def _patch_vc(monkeypatch, sizes):
    made = []

    def factory(*args):
        if not args:
            return FakeVC({}, -1, -1)
        vc = FakeVC(sizes, *args)
        made.append(vc)
        return vc

    monkeypatch.setattr(C.cv2, "VideoCapture", factory)
    monkeypatch.setattr(C, "media_foundation_index", lambda i: i)
    monkeypatch.setattr(C.sys, "platform", "win32")
    return made


def test_open_camera_tries_other_order_and_backend(monkeypatch):
    import cv2
    # DirectShow gives 640x360 either way; Media Foundation gives 720p only with size set first.
    made = _patch_vc(monkeypatch, {cv2.CAP_DSHOW: [(640, 360), (640, 360)],
                                   cv2.CAP_MSMF: [(640, 360), (1280, 720)]})
    cap = C.open_camera(0, 1280, 720, 30)
    assert cap.backend == cv2.CAP_MSMF and not cap.released
    assert sum(not m.released for m in made) == 1  # every other capture was closed


def test_open_camera_keeps_best_when_none_reach_target(monkeypatch):
    import cv2
    _patch_vc(monkeypatch, {cv2.CAP_DSHOW: [(640, 480), (640, 360)]})
    cap = C.open_camera(0, 1280, 720, 30)
    assert cap.backend == cv2.CAP_DSHOW and cap.get(cv2.CAP_PROP_FRAME_WIDTH) == 640


def test_compressed_video_survives_setting_the_frame_rate(monkeypatch):
    import cv2

    class ResetsFormat(FakeVC):
        """Like a DirectShow webcam: a new size or frame rate goes back to YUY2."""

        fourcc = cv2.VideoWriter_fourcc(*"YUY2")

        def set(self, prop, value):
            if prop == cv2.CAP_PROP_FOURCC:
                self.fourcc = value
            elif prop != cv2.CAP_PROP_BUFFERSIZE:
                self.fourcc = cv2.VideoWriter_fourcc(*"YUY2")
            return super().set(prop, value)

        def get(self, prop):
            return self.fourcc if prop == cv2.CAP_PROP_FOURCC else super().get(prop)

    monkeypatch.setattr(C.cv2, "VideoCapture", lambda *a: ResetsFormat({cv2.CAP_DSHOW: [(1280, 720)] * 2}, *a))
    monkeypatch.setattr(C.sys, "platform", "win32")
    assert C.video_format(C.open_camera(0, 1280, 720, 30)) == "MJPG"


def test_media_foundation_index_matches_by_name(monkeypatch):
    import cv2
    import cv2_enumerate_cameras as E
    from types import SimpleNamespace as Cam

    lists = {cv2.CAP_DSHOW: ["YouCam", "USB", "OBS", "USB"], cv2.CAP_MSMF: ["USB", "YouCam", "USB"]}
    monkeypatch.setattr(E, "enumerate_cameras", lambda b: [Cam(index=i, name=n) for i, n in enumerate(lists[b])])
    assert [C.media_foundation_index(i) for i in range(4)] == [1, 0, None, 2]
    assert C.media_foundation_index(9) is None


def test_open_camera_uses_the_same_camera_in_media_foundation(monkeypatch):
    import cv2
    opened = []
    sizes = {cv2.CAP_DSHOW: [(640, 360)] * 2, cv2.CAP_MSMF: [(1280, 720)] * 2}
    monkeypatch.setattr(C.cv2, "VideoCapture", lambda i, b: opened.append((i, b)) or FakeVC(sizes, i, b))
    monkeypatch.setattr(C.sys, "platform", "win32")
    monkeypatch.setattr(C, "media_foundation_index", lambda i: 1)
    C.open_camera(0, 1280, 720, 30)
    assert opened[-1] == (1, cv2.CAP_MSMF)
