# facefx

Real-time webcam filter that makes the user look like `target.png` (an edited photo of themselves) in video calls. Python 3.12, MediaPipe 1.5 Tasks API, OpenCV, ONNX Runtime, pyvirtualcam. Live video runs on the CPU only. The machine has an i7-12700 with Intel UHD 770 graphics and no CUDA.

- Use the venv: `.venv\Scripts\python`. Run tests with `.venv\Scripts\python -m pytest`.
- Read `.claude/skills/face-ar-effects/SKILL.md` before changing anything in `facefx/`, and `.claude/skills/virtual-camera-windows/SKILL.md` before touching capture or virtual camera code.
- After any visual change, render `python -m facefx image Original.jpg --compare outputs\compare.jpg` and look at the picture. After any change on the per-frame path, run `python -m facefx bench --source outputs\motion.mp4` and keep the total under 33 ms.
- A webcam may be attached; do not open it without asking. For tests use `scripts\make_test_video.py` and `--source outputs\motion.mp4`.
- Do not install `opencv-python` next to `opencv-contrib-python` (mediapipe's dependency); both provide `cv2` and removing one breaks the other.
- The live face swap (`facefx/effects/swap.py`) is a small student network, about 6 ms on the CPU, trained by `python -m facefx learn` (`facefx/learn.py`) from the full inswapper model. The full model takes about 750 ms on the CPU: use it only for stills and learning, never in live mode, and do not bring back running it on a worker thread; its stale results looked wrong on every head movement. Live video must run on the CPU only. The InsightFace models come from `scripts\get_swap_models.py` and are for non-commercial use only.
- `models/`, `outputs/`, `build/` and `dist/` are generated and git-ignored.
- The packaged app is built with `scripts\build_app.py` (PyInstaller, one folder). File paths go through `facefx/paths.py` so they work both from source and next to FaceFX.exe. After a build, test the zip unpacked in an empty folder, not in place. Do not exclude matplotlib: mediapipe imports it at load time.
