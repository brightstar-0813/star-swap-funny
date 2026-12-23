"""Make a 1280x720 test clip from a still photo, for running live mode without a webcam.

The face drifts, tilts and zooms, and a short stretch has no face at all, so
the clip exercises tracking, smoothing and the no-face passthrough.

    python scripts/make_test_video.py [photo] [out.mp4]
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from facefx.imaging import imread  # noqa: E402


def main() -> int:
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "Original.jpg"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "outputs" / "motion.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    photo = imread(src)
    w, h, fps, n = 1280, 720, 30, 240
    bg = np.median(photo.reshape(-1, 3), axis=0)
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    base = 0.62 * h / photo.shape[0]
    for i in range(n):
        t = i / fps
        if 150 <= i < 165:  # half a second with the face out of frame
            frame = np.full((h, w, 3), bg, np.uint8)
        else:
            scale = base * (1.0 + 0.25 * math.sin(t * 0.9))
            angle = 12.0 * math.sin(t * 1.3)
            cx = w / 2 + 160 * math.sin(t * 0.7)
            cy = h / 2 + 30 * math.sin(t * 1.1)
            m = cv2.getRotationMatrix2D((photo.shape[1] / 2, photo.shape[0] / 2), angle, scale)
            m[:, 2] += [cx - photo.shape[1] / 2, cy - photo.shape[0] / 2]
            frame = cv2.warpAffine(photo, m, (w, h), flags=cv2.INTER_AREA,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=bg.tolist())
            noise = np.random.default_rng(i).normal(0, 3, frame.shape)  # webcam-like sensor noise
            frame = np.clip(frame + noise, 0, 255).astype(np.uint8)
        writer.write(frame)
    writer.release()
    print(f"Wrote {out} ({n} frames, {w}x{h} @ {fps} fps)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
