"""Build dist/FaceFX (a folder with FaceFX.exe) and dist/FaceFX-windows.zip.

    .venv\\Scripts\\python scripts\\build_app.py

The folder runs on a Windows PC without Python. config.toml and target.png
are copied next to FaceFX.exe so they can be edited after the build.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / "dist"
APP = DIST / "FaceFX"
sys.path.insert(0, str(ROOT))


def main() -> int:
    from facefx.models import FACE_LANDMARKER, HAIR_SEGMENTER, model_path

    for name in (FACE_LANDMARKER, HAIR_SEGMENTER):
        model_path(name)  # make sure both models are on disk before bundling

    cmd = [
        sys.executable, "-m", "PyInstaller",
        "--noconfirm", "--clean", "--onedir", "--console",
        "--name", "FaceFX",
        "--distpath", str(DIST),
        "--workpath", str(ROOT / "build"),
        "--specpath", str(ROOT / "build"),
        "--paths", str(ROOT),
        # MediaPipe loads tasks/c/libmediapipe.dll through ctypes, so its
        # binaries and data must keep their package layout.
        "--collect-all", "mediapipe",
        "--collect-all", "pyvirtualcam",
        "--collect-all", "cv2_enumerate_cameras",
        "--add-data", f"{ROOT / 'models'}{';' if sys.platform == 'win32' else ':'}models",
        "--exclude-module", "pytest",
        str(ROOT / "scripts" / "facefx_app.py"),
    ]
    print(" ".join(cmd))
    subprocess.run(cmd, check=True, cwd=ROOT)

    for name in ("config.toml", "target.png", "Original.jpg"):
        shutil.copy2(ROOT / name, APP / name)
    shutil.copy2(ROOT / "scripts" / "HOW-TO-USE.txt", APP / "HOW-TO-USE.txt")
    shutil.copytree(ROOT / "looks", APP / "looks", dirs_exist_ok=True)

    zip_base = DIST / "FaceFX-windows"
    archive = shutil.make_archive(str(zip_base), "zip", root_dir=DIST, base_dir="FaceFX")
    size_mb = Path(archive).stat().st_size / 1e6
    print(f"\nBuilt {APP / 'FaceFX.exe'}")
    print(f"Zip for the other PC: {archive} ({size_mb:.0f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
