"""Saving settings back to config.toml."""

from pathlib import Path

from facefx.config import load_config, save_config

ROOT = Path(__file__).resolve().parent.parent


def test_save_changes_values_and_keeps_comments(tmp_path):
    path = tmp_path / "config.toml"
    original = (ROOT / "config.toml").read_text(encoding="utf-8")
    path.write_text(original, encoding="utf-8")
    cfg = load_config(path)
    cfg.beard.strength = 2.35
    cfg.eyes.enabled = False
    cfg.hair.color = "#c9ac74"
    cfg.chin_length = 0.12
    save_config(cfg, path)

    back = load_config(path)
    assert back.beard.strength == 2.35
    assert back.eyes.enabled is False
    assert back.hair.color == "#c9ac74"
    assert back.chin_length == 0.12
    assert back.eye_open == cfg.eye_open
    text = path.read_text(encoding="utf-8")
    comments = [line for line in original.splitlines() if line.lstrip().startswith("#")]
    assert all(c in text for c in comments)
    assert len(text.splitlines()) == len(original.splitlines())


def test_save_adds_missing_keys_and_sections(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('reference = "target.png"\n\n[beard]\nstrength = 1.0\n', encoding="utf-8")
    cfg = load_config(path)
    cfg.nose_length = -0.05
    save_config(cfg, path)
    back = load_config(path)
    assert back.nose_length == -0.05
    assert back.beard.strength == 1.0
    assert back.reference == "target.png"
