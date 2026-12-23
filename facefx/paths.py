"""Where files live, both from source and in the packaged FaceFX.exe.

APP_DIR holds the files a user may edit or look at: config.toml, target.png
and outputs/. From source it is the project root; in the packaged app it is
the folder that contains FaceFX.exe. BUNDLE_DIR holds read-only data shipped
inside the package, such as the models.
"""

from __future__ import annotations

import sys
from pathlib import Path

FROZEN = bool(getattr(sys, "frozen", False))

if FROZEN:
    APP_DIR = Path(sys.executable).resolve().parent
    BUNDLE_DIR = Path(getattr(sys, "_MEIPASS", APP_DIR))
else:
    APP_DIR = Path(__file__).resolve().parent.parent
    BUNDLE_DIR = APP_DIR

OUTPUTS_DIR = APP_DIR / "outputs"


def find_file(name: str | Path) -> Path:
    """An absolute path as given; otherwise APP_DIR first, then BUNDLE_DIR."""
    p = Path(name)
    if p.is_absolute():
        return p
    for base in (APP_DIR, BUNDLE_DIR):
        if (base / p).exists():
            return base / p
    return APP_DIR / p
