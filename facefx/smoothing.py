"""One Euro filter (Casiez et al., 2012) applied to whole landmark arrays."""

from __future__ import annotations

import math

import numpy as np


def _alpha(dt: float, cutoff: np.ndarray | float) -> np.ndarray | float:
    tau = 1.0 / (2.0 * math.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


class OneEuroFilter:
    """Low-pass filter whose cutoff rises with speed.

    Slow movement gets heavy smoothing (no jitter); fast movement gets little
    (no lag). Units follow the input, here pixels and seconds.
    """

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.02, d_cutoff: float = 1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.reset()

    def reset(self) -> None:
        self._x: np.ndarray | None = None
        self._dx: np.ndarray | None = None
        self._t: float | None = None

    def __call__(self, x: np.ndarray, t: float) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        if self._x is None or self._t is None or x.shape != self._x.shape:
            self._x, self._dx, self._t = x.copy(), np.zeros_like(x), t
            return x
        dt = max(t - self._t, 1e-4)
        dx = (x - self._x) / dt
        dx_hat = self._dx + _alpha(dt, self.d_cutoff) * (dx - self._dx)
        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        a = _alpha(dt, cutoff)
        x_hat = self._x + a * (x - self._x)
        self._x, self._dx, self._t = x_hat.astype(np.float32), dx_hat, t
        return self._x


class HeadMotionFilter:
    """Steady face landmarks that do not trail behind the head.

    Smoothing raw positions delays them: at normal head speed the effects sat
    5 percent of the face width behind the face. Here the head's own movement
    between two frames (a 3D linear fit over all mesh points) is applied at
    once, and only what is left, expression and jitter, goes through a One
    Euro style filter. `beta` works on speeds in thousandths of a face width per second.
    """

    _MESH = 468  # the points after these are the irises, which move on their own
    _LEFT, _RIGHT = 234, 454

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.02):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.reset()

    def reset(self) -> None:
        self._x: np.ndarray | None = None

    def __call__(self, raw: np.ndarray, t: float) -> np.ndarray:
        raw = np.asarray(raw, np.float32)
        if self._x is None or raw.shape != self._x.shape:
            self._x, self._raw, self._t = raw.copy(), raw, t
            self._speed = np.zeros((len(raw), 1), np.float32)
            return raw.copy()
        dt = max(t - self._t, 1e-3)
        n = self._MESH
        width = max(float(np.linalg.norm(raw[self._LEFT, :2] - raw[self._RIGHT, :2])), 1.0)
        c0, c1 = self._raw[:n].mean(0), raw[:n].mean(0)
        a = self._raw[:n] - c0
        fit = np.linalg.solve(a.T @ a + 1e-3 * n * np.eye(3), a.T @ (raw[:n] - c1))
        moved = (self._x - c0) @ fit + c1
        # Below half a percent of the face width it is mostly tracking noise.
        gap = float(np.sqrt(((raw[:n, :2] - self._x[:n, :2]) ** 2).sum(1).mean())) / width
        moved = self._x + min(max(gap / 0.005, 0.3), 1.0) * (moved - self._x)

        rest = raw - moved
        speed = np.linalg.norm(rest[:, :2], axis=1, keepdims=True) / width / dt * 1000.0
        self._speed = self._speed + _alpha(dt, 3.0) * (speed - self._speed)
        # Slower than this is jitter; a blink or a smile is well above it.
        fast = np.maximum(np.maximum(speed, self._speed) - 180.0, 0.0)
        k = _alpha(dt, self.min_cutoff + 4.0 * self.beta * fast)
        self._x = (moved + k * rest).astype(np.float32)
        self._raw, self._t = raw, t
        return self._x.copy()
