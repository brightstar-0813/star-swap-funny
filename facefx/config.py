"""Settings, loaded from config.toml with defaults for anything missing."""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path

from facefx.paths import find_file


@dataclass
class EffectConfig:
    enabled: bool = True
    strength: float = 1.0
    color: str = ""  # "#RRGGBB" overrides the color sampled from the reference


@dataclass
class PictureConfig:
    """Whole-picture adjustments, applied after the effects. 0 leaves the picture as it is."""

    brightness: float = 0.0  # -1 to 1
    contrast: float = 0.0  # -1 to 1
    warmth: float = 0.0  # -1 (cooler, bluer) to 1 (warmer)
    saturation: float = 0.0  # -1 (gray) to 1 (twice the color)
    skin_detail: float = 0.0  # -1 (smooth skin) to 1 (sharper skin)


PICTURE_KEYS = ("brightness", "contrast", "warmth", "saturation", "skin_detail")


@dataclass
class Config:
    reference: str = "target.png"
    source: str = "Original.jpg"  # neutral photo of the user as they are, for the shape morph
    camera: str = ""  # webcam index or part of its name; empty picks the first real one
    eyes: EffectConfig = field(default_factory=lambda: EffectConfig(strength=1.0))
    beard: EffectConfig = field(default_factory=lambda: EffectConfig(strength=1.4))
    brows: EffectConfig = field(default_factory=lambda: EffectConfig(strength=0.6))
    marks: EffectConfig = field(default_factory=lambda: EffectConfig(strength=0.8))
    hair: EffectConfig = field(default_factory=lambda: EffectConfig(strength=1.3))
    shape: EffectConfig = field(default_factory=lambda: EffectConfig(strength=1.0))
    skin: EffectConfig = field(default_factory=lambda: EffectConfig(strength=0.7))
    contour: EffectConfig = field(default_factory=lambda: EffectConfig(strength=0.8))
    lip_color: EffectConfig = field(default_factory=lambda: EffectConfig(strength=0.6))
    sculpt: EffectConfig = field(default_factory=lambda: EffectConfig(strength=1.0))
    # Off here so looks saved before the swap existed load unchanged; config.toml turns it on.
    swap: EffectConfig = field(default_factory=lambda: EffectConfig(enabled=False, strength=1.0))
    skin_detail: float = 1.0  # own fine skin texture kept by the swap, 0 to 1
    live_lips: float = 0.5  # 0 = swapped lips, 1 = own lips
    live_nose: float = 0.85  # 0 = swapped nose tip (soft), 1 = own nose tip (sharp)
    crease: float = 0.8
    socket: float = 0.7
    bridge: float = 0.7
    cheeks: float = 0.4
    picture: PictureConfig = field(default_factory=PictureConfig)
    eye_open: float = 0.15
    nose_width: float = -0.1
    face_width: float = -0.05
    lips: float = 0.0
    eye_size: float = 0.0
    nose_length: float = 0.05
    mouth_width: float = 0.03
    chin_length: float = 0.06
    brow_height: float = -0.18
    eye_tilt: float = -0.06
    cheekbones: float = -0.08
    face_length: float = 0.0
    upper_lid: float = 0.1
    lower_lid: float = 0.0
    inner_corner: float = 0.12
    eye_spacing: float = 0.0
    brow_arch: float = 0.1
    brow_inner: float = -0.05
    brow_thickness: float = 0.0
    bridge_width: float = -0.15
    nostril_width: float = -0.1
    tip_width: float = -0.1
    tip_height: float = 0.03
    upper_lip: float = -0.05
    lower_lip: float = 0.0
    mouth_corners: float = 0.0
    philtrum: float = 0.0
    chin_width: float = -0.06
    jaw_angle: float = 0.04
    forehead: float = 0.0
    temples: float = 0.0
    soften: int = 4  # mesh rings the skin around a moved feature follows (0 to 8)
    smoothing_min_cutoff: float = 1.0
    smoothing_beta: float = 0.02

    @property
    def source_path(self) -> Path:
        return find_file(self.source)

    @property
    def reference_path(self) -> Path:
        return find_file(self.reference)


EFFECT_NAMES = ("eyes", "beard", "brows", "marks", "hair", "shape", "skin", "contour", "lip_color", "sculpt",
                "swap")
COLOR_EFFECTS = ("eyes", "hair", "beard", "lip_color", "skin")  # effects with a `color` setting
SHAPE_SLIDERS = ("eye_open", "eye_size", "eye_tilt", "upper_lid", "lower_lid", "inner_corner", "eye_spacing",
                 "brow_height", "brow_arch", "brow_inner", "brow_thickness",
                 "nose_width", "nose_length", "bridge_width", "nostril_width", "tip_width", "tip_height",
                 "mouth_width", "lips", "upper_lip", "lower_lip", "mouth_corners", "philtrum",
                 "face_width", "cheekbones", "jaw_angle", "chin_width", "chin_length", "face_length",
                 "forehead", "temples")
SCULPT_KEYS = ("crease", "socket", "bridge", "cheeks")  # in the [sculpt] section
SWAP_KEYS = ("skin_detail", "live_lips", "live_nose")  # in the [swap] section


def load_config(path: str | Path | None = None) -> Config:
    cfg = Config()
    path = Path(path) if path else find_file("config.toml")
    if not path.exists():
        return cfg
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    cfg.reference = data.get("reference", cfg.reference)
    cfg.camera = str(data.get("camera", cfg.camera))
    cfg.source = data.get("source", cfg.source)
    for name in EFFECT_NAMES:
        section = data.get(name, {})
        effect = getattr(cfg, name)
        for f in fields(EffectConfig):
            if f.name in section:
                setattr(effect, f.name, type(getattr(effect, f.name))(section[f.name]))
    for name in SHAPE_SLIDERS:
        if name in data.get("shape", {}):
            setattr(cfg, name, float(data["shape"][name]))
    if "soften" in data.get("shape", {}):
        cfg.soften = max(0, min(8, int(data["shape"]["soften"])))
    for name in SCULPT_KEYS:
        if name in data.get("sculpt", {}):
            setattr(cfg, name, float(data["sculpt"][name]))
    for name in SWAP_KEYS:
        if name in data.get("swap", {}):
            setattr(cfg, name, float(data["swap"][name]))
    picture = data.get("picture", {})
    for key in PICTURE_KEYS:
        if key in picture:
            setattr(cfg.picture, key, float(picture[key]))
    smoothing = data.get("smoothing", {})
    cfg.smoothing_min_cutoff = float(smoothing.get("min_cutoff", cfg.smoothing_min_cutoff))
    cfg.smoothing_beta = float(smoothing.get("beta", cfg.smoothing_beta))
    return cfg


def _toml_value(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        text = f"{round(value, 3):g}"
        return text if any(c in text for c in ".e") else text + ".0"
    if isinstance(value, int):
        return str(value)
    return '"' + str(value).replace("\\", "\\\\").replace('"', '\\"') + '"'


def config_sections(cfg: Config) -> dict[str, dict[str, object]]:
    """The values the control panel can change, grouped by config.toml section."""
    out: dict[str, dict[str, object]] = {}
    for name in EFFECT_NAMES:
        effect = getattr(cfg, name)
        out[name] = {"enabled": effect.enabled, "strength": float(effect.strength)}
        if name in COLOR_EFFECTS:
            out[name]["color"] = effect.color
    for name in SHAPE_SLIDERS:
        out["shape"][name] = float(getattr(cfg, name))
    out["shape"]["soften"] = int(cfg.soften)
    for name in SCULPT_KEYS:
        out["sculpt"][name] = float(getattr(cfg, name))
    for name in SWAP_KEYS:
        out["swap"][name] = float(getattr(cfg, name))
    out["picture"] = {key: float(getattr(cfg.picture, key)) for key in PICTURE_KEYS}
    return out


_SECTION = re.compile(r"^\s*\[([A-Za-z0-9_]+)\]")
_KEY = re.compile(r'^(\s*)([A-Za-z0-9_]+)(\s*=\s*)("(?:[^"\\]|\\.)*"|[^#\s]+)(.*)$')


def save_config(cfg: Config, path: str | Path | None = None) -> Path:
    """Write the panel's values into config.toml, keeping its comments and layout.

    Keys that already exist are changed in place; missing keys and sections
    are added. Everything else in the file is left as it is.
    """
    path = Path(path) if path else find_file("config.toml")
    wanted = config_sections(cfg)
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    section = ""
    done: set[tuple[str, str]] = set()
    last_line: dict[str, int] = {}  # section -> index of its last key line
    for i, line in enumerate(lines):
        m = _SECTION.match(line)
        if m:
            section = m.group(1)
            last_line[section] = i
            continue
        m = _KEY.match(line)
        if not m:
            continue
        last_line[section] = i
        key = m.group(2)
        if section in wanted and key in wanted[section]:
            lines[i] = m.group(1) + key + m.group(3) + _toml_value(wanted[section][key]) + m.group(5)
            done.add((section, key))
    # Add what was missing, from the bottom up so earlier indexes stay valid.
    inserts: list[tuple[int, str]] = []
    for sec, values in wanted.items():
        missing = [k for k in values if (sec, k) not in done]
        if not missing:
            continue
        new = [f"{k} = {_toml_value(values[k])}" for k in missing]
        if sec in last_line:
            inserts += [(last_line[sec] + 1, line) for line in reversed(new)]
        else:
            lines += ["", f"[{sec}]", *new]
    for idx, line in sorted(inserts, key=lambda t: t[0], reverse=True):
        lines.insert(idx, line)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
