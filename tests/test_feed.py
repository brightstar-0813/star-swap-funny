"""The camera-and-tracking thread, and the brow and iris fixes that need no models."""

import threading
import time

import numpy as np

from facefx.feed import FrameFeed


class Source:
    def __init__(self, count, delay=0.0):
        self.count, self.delay, self.n = count, delay, 0

    def read(self):
        if self.n >= self.count:
            return False, None
        time.sleep(self.delay)
        self.n += 1
        return True, np.full((8, 10, 3), self.n, np.uint8)

    def set(self, *_):
        self.n = 0


class Tracker:
    def detect(self, frame):
        return np.full((478, 3), float(frame[0, 0, 0]), np.float32)


def test_a_file_loses_no_frames_and_landmarks_match_their_frame():
    feed = FrameFeed(Source(20), Tracker(), (10, 8), first=np.zeros((8, 10, 3), np.uint8), keep_all=True)
    seen = []
    while (item := feed.next()) is not None:
        frame, landmarks, _ = item
        assert landmarks[0, 0] == frame[0, 0, 0]
        seen.append(int(frame[0, 0, 0]))
    feed.close()
    assert seen == list(range(21))


def test_a_slow_loop_gets_the_newest_camera_frame():
    source = Source(1000, delay=0.005)
    feed = FrameFeed(source, Tracker(), (10, 8))
    feed.next()
    time.sleep(0.2)
    behind = source.n - int(feed.next()[0][0, 0, 0])
    feed.close()
    assert behind <= 2
    assert not any(t.name == "camera-and-tracking" for t in threading.enumerate())


def test_other_frame_sizes_are_resized():
    feed = FrameFeed(Source(1), Tracker(), (20, 16), keep_all=True)
    assert feed.next()[0].shape == (16, 20, 3)
    assert feed.next() is None
    feed.close()


def test_a_tracking_error_ends_the_feed_instead_of_hanging():
    class Broken:
        def detect(self, _):
            raise RuntimeError("boom")

    feed = FrameFeed(Source(5), Broken(), (10, 8))
    assert feed.next() is None
    feed.close()
