"""Landmark index tables for the 478-point MediaPipe face mesh.

"Left" and "right" are the subject's sides. See
.claude/skills/face-ar-effects/reference.md for the full tables.
"""

from __future__ import annotations

import numpy as np
from mediapipe.tasks.python.vision import FaceLandmarksConnections as _Conn


def _triangles() -> np.ndarray:
    # The tessellation lists each triangle as three consecutive edges.
    t = _Conn.FACE_LANDMARKS_TESSELATION
    return np.array(
        [(t[i].start, t[i + 1].start, t[i + 2].start) for i in range(0, len(t), 3)],
        dtype=np.int32,
    )


TRIANGLES = _triangles()  # (852, 3), indices 0..467

RIGHT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
LEFT_EYE = [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466]
RIGHT_IRIS_CENTER, RIGHT_IRIS_RING = 468, [469, 470, 471, 472]
LEFT_IRIS_CENTER, LEFT_IRIS_RING = 473, [474, 475, 476, 477]

# Lower edge in order, then upper edge reversed, so each list is a closed polygon.
RIGHT_BROW = [46, 53, 52, 65, 55, 107, 66, 105, 63, 70]
LEFT_BROW = [276, 283, 282, 295, 285, 336, 296, 334, 293, 300]

LIPS_OUTER = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291,
              409, 270, 269, 267, 0, 37, 39, 40, 185]

# Inner lip edge (the mouth opening), as a closed polygon.
LIPS_INNER = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191]

FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379,
             378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127,
             162, 21, 54, 103, 67, 109]

# Lower face, from the right-of-image ear point (454) round the chin to 234,
# then back across the cheeks just under the nose.
BEARD = FACE_OVAL[FACE_OVAL.index(454):FACE_OVAL.index(234) + 1] + [98, 2, 327]

FACE_LEFT_EDGE = 234   # widest point, image left
FACE_RIGHT_EDGE = 454  # widest point, image right
NOSE_TIP = 1
FOREHEAD_TOP = 10  # top of the mesh, below the hairline
CHIN = 152
SUBNASALE = 2
NOSE_BASE_RIGHT = 98  # outer edge of the nostril, image left
NOSE_BASE_LEFT = 327  # image right


def face_width(landmarks: np.ndarray) -> float:
    """Distance between the two widest face-oval points, in pixels."""
    return float(np.linalg.norm(landmarks[FACE_RIGHT_EDGE, :2] - landmarks[FACE_LEFT_EDGE, :2]))


def _points(connections) -> list[int]:
    return sorted({i for c in connections for i in (c.start, c.end)})


NOSE = _points(_Conn.FACE_LANDMARKS_NOSE)
LIPS_ALL = _points(_Conn.FACE_LANDMARKS_LIPS)
