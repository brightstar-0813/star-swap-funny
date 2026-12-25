"""Command line: still images, live webcam with virtual camera, and benchmarks."""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from facefx.camera import first_live_frame, list_cameras, open_camera, pick_camera, video_format
from facefx.config import EFFECT_NAMES, load_config
from facefx.paths import FROZEN, OUTPUTS_DIR
from facefx.imaging import imread, imwrite

OBS_HELP = """\
Virtual camera not available ({error}).
To use the effect in Zoom, Meet, Teams or Discord:
  1. Install OBS Studio (free): https://obsproject.com
  2. Open OBS, click "Start Virtual Camera", then "Stop Virtual Camera", and close OBS.
  3. Run this command again and pick "OBS Virtual Camera" in your call app.
Continuing with the preview window only."""

KEYS_HELP_LINES = ("keys: 1 eyes  2 beard  3 brows  4 marks  5 hair  6 shape  7 skin  8 contour  9 lips  0 sculpt  w swap",
                   "space before/after  [ ] strength  p panel  c next camera  s snapshot  q quit")
KEYS_HELP = "  ".join(KEYS_HELP_LINES)
KEY_EFFECTS = {ord(key): name for key, name in zip("1234567890w", EFFECT_NAMES)}


def _build_pipeline(args, mode: str):
    from facefx.pipeline import FacePipeline

    cfg = load_config(args.config)
    if getattr(args, "only", None):
        wanted = {s.strip() for s in args.only.split(",")}
        for name in EFFECT_NAMES:
            getattr(cfg, name).enabled = name in wanted
    print(f"Building reference from {cfg.reference_path.name} ...")
    return FacePipeline(cfg, mode=mode)


def _label(img: np.ndarray, text: str) -> np.ndarray:
    out = img.copy()
    cv2.putText(out, text, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (0, 0, 0), 8, cv2.LINE_AA)
    cv2.putText(out, text, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (255, 255, 255), 3, cv2.LINE_AA)
    return out


def _fit_height(img: np.ndarray, height: int) -> np.ndarray:
    scale = height / img.shape[0]
    return cv2.resize(img, (round(img.shape[1] * scale), height), interpolation=cv2.INTER_AREA)


def cmd_image(args) -> int:
    pipeline = _build_pipeline(args, mode="image")
    src = imread(args.input)
    out = pipeline.process(src)
    imwrite(args.output, out)
    print(f"Wrote {args.output}  ({pipeline.timings.get('total', 0):.0f} ms)")
    if args.compare:
        h = 900
        panels = [_label(_fit_height(src, h), "original"), _label(_fit_height(out, h), "result"),
                  _label(_fit_height(pipeline.reference.image, h), "target")]
        imwrite(args.compare, np.hstack(panels))
        print(f"Wrote {args.compare}")
    pipeline.close()
    return 0


def cmd_reference(args) -> int:
    from facefx.reference import build_reference, debug_view

    cfg = load_config(args.config)
    ref = build_reference(cfg.reference_path)
    imwrite(args.output, debug_view(ref))
    print(f"Wrote {args.output}")
    if ref.iris_profile is not None:
        print("iris LAB by radius:", "  ".join(f"{r:.2f}:{np.round(v, 1)}" for r, v in
                                               zip(ref.iris_profile.radii, ref.iris_profile.lab)))
    print(f"skin LAB: {None if ref.skin_lab is None else np.round(ref.skin_lab, 1)}")
    print(f"hair LAB mean: {None if ref.hair_mean is None else np.round(ref.hair_mean, 1)}"
          f"  std: {None if ref.hair_std is None else np.round(ref.hair_std, 1)}")
    for name, tex in ref.textures.items():
        print(f"{name}: {len(tex.tri_ids)} mesh triangles")
    return 0


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class StillImage:
    """A photo that behaves like a video source repeating the same frame."""

    def __init__(self, path: str, width: int, height: int):
        img = imread(path)
        if img is not None and (img.shape[1] > width or img.shape[0] > height):
            # Shrink to fit the requested size, as a webcam frame would be.
            scale = min(width / img.shape[1], height / img.shape[0])
            img = cv2.resize(img, (round(img.shape[1] * scale), round(img.shape[0] * scale)),
                             interpolation=cv2.INTER_AREA)
        self.frame = img

    def isOpened(self) -> bool:  # noqa: N802 (OpenCV's name)
        return self.frame is not None

    def read(self):
        return (True, self.frame.copy()) if self.frame is not None else (False, None)

    def set(self, *_args) -> bool:
        return True

    def release(self) -> None:
        pass


def open_source(source: str, width: int, height: int, fps: int) -> tuple[cv2.VideoCapture, bool]:
    """Open a webcam index, a video file or a photo. Returns (capture, is_file)."""
    if source.isdigit():
        return open_camera(int(source), width, height, fps), False
    if Path(source).suffix.lower() in IMAGE_SUFFIXES:
        return StillImage(source, width, height), True
    return cv2.VideoCapture(source), True


def _open_virtual_cam(width: int, height: int, fps: int):
    try:
        import pyvirtualcam

        cam = pyvirtualcam.Camera(width=width, height=height, fps=fps, fmt=pyvirtualcam.PixelFormat.BGR)
        print(f"Virtual camera started: {cam.device}. Select it in your call app.")
        return cam
    except Exception as exc:  # no driver installed, or device busy
        print(OBS_HELP.format(error=exc))
        return None


_hud_text: tuple[tuple, np.ndarray] | None = None  # the drawn text, redrawn only when it changes


def _hud(frame: np.ndarray, pipeline, fps: float, camera: str) -> np.ndarray:
    global _hud_text
    out = frame.copy()
    status = "BYPASS (all effects off)" if pipeline.bypass else "  ".join(
        f"{n}:{'on' if e.enabled else 'off'}" for n, e in pipeline.effects.items())
    lines = [f"{fps:3.0f} fps  strength {pipeline.master:.1f}  {camera}", status, *KEYS_HELP_LINES]
    scale = max(0.4, min(0.6, out.shape[1] / 1280 * 0.55))
    step = int(36 * scale) + 6
    # Dark translucent strip behind the text keeps it readable on any background.
    strip_h = step * len(lines) + 8
    strip = out[:strip_h]
    key = (tuple(lines), strip.shape)
    if _hud_text is None or _hud_text[0] != key:
        drawn = np.zeros_like(strip)
        for i, text in enumerate(lines):
            cv2.putText(drawn, text, (8, step + i * step), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1,
                        cv2.LINE_AA)
        _hud_text = (key, drawn)
    strip[:] = cv2.max(cv2.convertScaleAbs(strip, alpha=0.35), _hud_text[1])
    return out


def _find_camera(args, cfg_camera: str, start_after: int | None = None, verbose: bool = True):
    devices = list_cameras()
    if verbose:
        print("Cameras on this PC:")
        for d in devices:
            print(f"  {d}")
    return pick_camera(devices, cfg_camera, args.width, args.height, args.fps,
                       start_after=start_after, verbose=verbose)


def cmd_live(args) -> int:
    cfg_camera = load_config(args.config).camera
    device = None
    if args.source == "auto":
        print("Looking for a webcam ...")
        found = _find_camera(args, cfg_camera)
        if found is None:
            print("\nNo usable webcam found. Close other apps that use it (Camera, Teams, Zoom, browser tabs),\n"
                  "open the privacy shutter if the camera has one, and check Windows Settings >\n"
                  "Privacy & security > Camera > 'Let desktop apps access your camera'.")
            return 1
        cap, frame, device = found
        is_file = False
        print(f"Using webcam {device.index}: {device.name}  (press c in the preview to switch)")
    else:
        cap, is_file = open_source(args.source, args.width, args.height, args.fps)
        if not cap.isOpened():
            print(f"Cannot open video source {args.source!r}. Close other apps using the webcam or try --source 1.")
            return 1
        if is_file:
            ok, frame = cap.read()
            problem = None if ok else "gives no picture"
        else:
            frame, problem = first_live_frame(cap)
        if frame is None:
            print(f"The video source {args.source!r} {problem}.")
            return 1
    h, w = frame.shape[:2]
    codec = "" if is_file else video_format(cap)
    print(f"Capturing {w}x{h}" + (f", {codec}" if codec else ""))
    if not is_file and (w < args.width or h < args.height):
        print(f"  This camera gives at most {w}x{h} (asked for {args.width}x{args.height}), so the picture\n"
              "  is soft. Good light on your face from the front helps the most.")
    pipeline = _build_pipeline(args, mode="video")
    cam = _open_virtual_cam(w, h, args.fps) if args.virtual_cam else None
    show = not args.no_preview
    if not show and cam is None:
        print("Nothing to output: no preview and no virtual camera.")
        return 1
    print(KEYS_HELP)
    panel = None
    if show and not args.no_panel:
        try:
            from facefx.panel import ControlPanel

            panel = ControlPanel(pipeline)
            print("Control panel opened (press p in the preview to bring it back if you close it).")
        except Exception as exc:  # no Tk in this Python, or no display
            print(f"Control panel not available: {exc}")
    still = isinstance(cap, StillImage)
    out_size = (w, h)  # the virtual camera keeps this size even after a camera switch
    cam_label = f"cam {device.index}: {device.name}" if device else str(args.source)

    from facefx.feed import FrameFeed

    def start_feed(first: np.ndarray) -> FrameFeed:
        return FrameFeed(cap, pipeline.tracker, out_size, first=first, keep_all=is_file, loop=is_file and args.loop)

    feed = start_feed(frame)
    fps, last = 0.0, time.perf_counter()
    snaps = OUTPUTS_DIR
    try:
        while True:
            item = feed.next()
            if item is None:
                break
            out = pipeline.edit(*item)
            if cam is not None:
                cam.send(out)
                if is_file:
                    cam.sleep_until_next_frame()
            elif still:  # a photo would otherwise spin the CPU; cap it at 30 fps
                time.sleep(max(0.0, 1 / 30 - (time.perf_counter() - last)))

            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - last, 1e-6)) if fps else 1.0 / max(now - last, 1e-6)
            last = now

            if show:
                preview = cv2.flip(out, 1) if args.mirror else out
                cv2.imshow("facefx (preview)", _hud(preview, pipeline, fps, cam_label))
                key = cv2.waitKey(1) & 0xFF
                if panel is not None:
                    panel.update()
                if key in (ord("q"), 27):
                    break
                if key != 0xFF and panel is not None:
                    panel.after_key = True
                if key in KEY_EFFECTS:
                    name = KEY_EFFECTS[key]
                    print(f"{name}: {'on' if pipeline.toggle(name) else 'off'}")
                elif key == ord(" "):
                    pipeline.bypass = not pipeline.bypass
                elif key == ord("["):
                    pipeline.master = max(0.0, round(pipeline.master - 0.1, 1))
                elif key == ord("]"):
                    pipeline.master = min(1.5, round(pipeline.master + 0.1, 1))
                elif key == ord("c") and device is not None:
                    print("Switching camera ...")
                    feed.close()
                    cap.release()
                    found = _find_camera(args, "", start_after=device.index, verbose=False)
                    if found is None:  # nothing else works; go back to the old one
                        found = _find_camera(args, str(device.index), verbose=False)
                    if found is None:
                        print("No usable camera left.")
                        break
                    cap, frame, device = found
                    feed = start_feed(frame)
                    cam_label = f"cam {device.index}: {device.name}"
                    print(f"Using webcam {device.index}: {device.name}")
                elif key == ord("p") and panel is not None:
                    panel.show()
                elif key == ord("s"):
                    path = snaps / time.strftime("snap_%Y%m%d_%H%M%S.jpg")
                    imwrite(path, out)
                    print(f"Saved {path}")
                if panel is not None and getattr(panel, "after_key", False):
                    panel.after_key = False
                    panel.sync()  # show what the key changed
                if cv2.getWindowProperty("facefx (preview)", cv2.WND_PROP_VISIBLE) < 1:
                    break
    except KeyboardInterrupt:
        pass
    finally:
        feed.close()
        cap.release()
        if cam is not None:
            cam.close()
        if panel is not None:
            panel.close()
        cv2.destroyAllWindows()
        pipeline.close()
    return 0


def cmd_video(args) -> int:
    cap = cv2.VideoCapture(args.input)
    if not cap.isOpened():
        print(f"Cannot open {args.input!r}")
        return 1
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    pipeline = _build_pipeline(args, mode="video")
    writer = None
    n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        out = pipeline.process(frame, int(n * 1000 / fps))
        if args.side_by_side:
            out = np.hstack([frame, out])
        if writer is None:
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                     (out.shape[1], out.shape[0]))
        writer.write(out)
        n += 1
    cap.release()
    pipeline.close()
    if writer is None:
        print("The video had no frames.")
        return 1
    writer.release()
    print(f"Wrote {args.output} ({n} frames)")
    return 0


def cmd_cameras(args) -> int:
    print("Cameras on this PC (the number is what --source and config.toml 'camera' take):")
    devices = list_cameras()
    for d in devices:
        print(f"  {d}")
    if not devices:
        print("  none found")
    return 0


def cmd_learn(args) -> int:
    from facefx.learn import learn, record

    cfg = load_config(args.config)
    clips = [Path(c) for c in args.clip]
    missing = [c for c in clips if not c.exists()]
    if missing:
        print(f"Cannot find {missing[0]}")
        return 1
    if not clips and not args.photo_only:
        found = _find_camera(args, args.source or cfg.camera)
        if found is None:
            print("No usable webcam found.")
            return 1
        cap, _, device = found
        print(f"Recording from {device.name}. Follow the text in the window, about 70 seconds. The clip stays on this PC.")
        clip = OUTPUTS_DIR / "learn.avi"
        try:
            finished = record(cap, clip)
        finally:
            cap.release()
        if not finished:
            print("Stopped; nothing was learned.")
            return 1
        clips = [clip]
    return learn(cfg, clips, args.pictures, args.minutes)


def cmd_bench(args) -> int:
    cap, _ = open_source(args.source, args.width, args.height, 30)
    if not cap.isOpened():
        print(f"Cannot open {args.source!r}")
        return 1
    pipeline = _build_pipeline(args, mode="video")
    stats: dict[str, list[float]] = {}
    n, ts = 0, 0
    while n < args.frames:
        ok, frame = cap.read()
        if not ok:
            break
        ts += 33
        pipeline.process(frame, ts)
        if n >= 5:  # skip warm-up
            for k, v in pipeline.timings.items():
                stats.setdefault(k, []).append(v)
        n += 1
    cap.release()
    pipeline.close()
    if not stats:
        print("No frames processed.")
        return 1
    print(f"{n} frames at {frame.shape[1]}x{frame.shape[0]}")
    for k, v in stats.items():
        print(f"  {k:10s} mean {np.mean(v):6.1f} ms   p95 {np.percentile(v, 95):6.1f} ms")
    total = np.mean(stats.get("total", [0]))
    print(f"  => about {1000 / max(total, 1e-6):.0f} fps of processing headroom")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="facefx", description="Live face effects driven by a reference photo.")
    parser.add_argument("--config", help="path to config.toml (default: the one next to the app)")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("image", help="apply the effects to a still photo")
    p.add_argument("input")
    p.add_argument("-o", "--output", default=str(OUTPUTS_DIR / "result.jpg"))
    p.add_argument("--compare", help="also write an original | result | target panel here")
    p.add_argument("--only", help="comma-separated effects to enable, e.g. eyes,beard")
    p.set_defaults(func=cmd_image)

    p = sub.add_parser("video", help="apply the effects to a video file")
    p.add_argument("input")
    p.add_argument("-o", "--output", default=str(OUTPUTS_DIR / "result.mp4"))
    p.add_argument("--side-by-side", action="store_true", help="write original and result next to each other")
    p.add_argument("--only", help="comma-separated effects to enable")
    p.set_defaults(func=cmd_video)

    p = sub.add_parser("cameras", help="list the webcams on this PC")
    p.set_defaults(func=cmd_cameras)

    p = sub.add_parser("reference", help="save a debug view of what is taken from the reference photo")
    p.add_argument("-o", "--output", default=str(OUTPUTS_DIR / "reference_debug.jpg"))
    p.set_defaults(func=cmd_reference)

    p = sub.add_parser("learn", help="teach the live face swap your face (once, about 25 minutes)")
    p.add_argument("--clip", action="append", default=[], help="video of you to learn from instead of the webcam")
    p.add_argument("--photo-only", action="store_true", help="learn from the source photo alone")
    p.add_argument("--source", default="", help="webcam number or part of its name")
    p.add_argument("--pictures", type=int, default=500, help="how many pictures the full model swaps")
    p.add_argument("--minutes", type=float, default=15.0, help="training time")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=int, default=30)
    p.set_defaults(func=cmd_learn)

    for name, func, helptext in (("live", cmd_live, "run on the webcam"),
                                 ("bench", cmd_bench, "measure per-frame cost")):
        p = sub.add_parser(name, help=helptext)
        p.add_argument("--source", default="auto" if name == "live" else "0",
                       help="webcam index, video file or photo" + (" (default: first working webcam)" if name == "live" else ""))
        p.add_argument("--width", type=int, default=1280)
        p.add_argument("--height", type=int, default=720)
        p.add_argument("--only", help="comma-separated effects to enable")
        p.set_defaults(func=func)
        if name == "live":
            p.add_argument("--fps", type=int, default=30)
            p.add_argument("--virtual-cam", action="store_true", help="send frames to OBS Virtual Camera")
            p.add_argument("--no-preview", action="store_true")
            p.add_argument("--mirror", action="store_true", help="mirror the preview window only")
            p.add_argument("--loop", action="store_true", help="loop a video file source")
            p.add_argument("--no-panel", action="store_true", help="do not open the control panel window")
        else:
            p.add_argument("--frames", type=int, default=200)

    if argv is None:
        argv = sys.argv[1:]
    double_clicked = FROZEN and not argv
    if double_clicked:
        argv = ["live", "--virtual-cam"]
    args = parser.parse_args(argv)
    try:
        code = args.func(args)
    except Exception as exc:
        if not FROZEN:
            raise
        import traceback

        traceback.print_exc()
        print(f"\nFaceFX stopped because of an error: {exc}")
        code = 1
    if code == 0:
        # MediaPipe prints C++ log lines when its objects are freed at exit.
        sys.stdout.flush()
        sys.stderr.flush()
        try:
            os.dup2(os.open(os.devnull, os.O_WRONLY), 2)
        except OSError:
            pass
    if FROZEN and (double_clicked or code != 0):
        # A double-clicked console window closes at exit; keep messages readable.
        try:
            input("\nPress Enter to close this window.")
        except EOFError:
            pass
    return code
