"""Real-time face effects that make a webcam face match a reference photo."""

import os

# Quiet the C++ logging from MediaPipe. Must be set before mediapipe is imported.
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
# mediapipe imports matplotlib at load time; the GUI-free backend is all it needs.
os.environ.setdefault("MPLBACKEND", "Agg")
# The shape warp solves small linear systems every frame. OpenBLAS spreads
# them over all cores and spends far longer starting threads than solving
# (about 29 ms instead of 0.4 ms for one solve). Must be set before numpy loads.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
# Without this, opening a webcam through Media Foundation can take close to a
# minute. OpenCV reads it when it loads, so it is set before anything imports cv2.
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

__all__ = ["__version__"]
__version__ = "0.1.0"
