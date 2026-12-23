# MediaPipe face landmark reference

Indices come from `mediapipe.tasks.python.vision.FaceLandmarksConnections` (MediaPipe 1.5). "Left" and "right" are the subject's sides. On an unmirrored webcam frame the subject's left appears on the right of the image.

## Eyes and irises

| Region | Indices |
| --- | --- |
| Right eye contour (image left) | 33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246 |
| Left eye contour (image right) | 263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466 |
| Right iris | center 468, ring 469, 470, 471, 472 |
| Left iris | center 473, ring 474, 475, 476, 477 |

Iris points exist only in the 478-point output of `face_landmarker.task`. Iris radius is the mean distance from the center to the four ring points.

## Eyebrows

| Region | Lower edge | Upper edge |
| --- | --- | --- |
| Right brow | 46, 53, 52, 65, 55 | 70, 63, 105, 66, 107 |
| Left brow | 276, 283, 282, 295, 285 | 300, 293, 334, 296, 336 |

Polygon for a brow: the lower edge in order, then the upper edge reversed.

## Lips

| Contour | Indices |
| --- | --- |
| Outer, lower half | 61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291 |
| Outer, upper half | 61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291 |
| Inner, lower half | 78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308 |
| Inner, upper half | 78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308 |

## Face oval

Clockwise from the top of the forehead:

10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109

152 is the chin. 234 and 454 are the widest points near the ears.

## Other points used

| Point | Index |
| --- | --- |
| Nose tip | 1 |
| Below the nose, above the lip (subnasale) | 2 |
| Upper lip top center | 0 |
| Lower lip bottom center | 17 |

## Tessellation

`FACE_LANDMARKS_TESSELATION` has 2556 connections. Every three consecutive connections close one triangle (`c[i].end == c[i+1].start`, and so on), giving 852 triangles over landmarks 0 to 467. The mesh has no triangles across the open mouth or the eye openings.
