"""Train the small live face swap network for one user and one target photo.

    python -m facefx learn                # record from the webcam, then train
    python -m facefx learn --clip me.mp4  # train from a clip you already have

Steps: record the user, let the slow teacher model swap a varied set of frames,
train a small network to give the same result, save it to models/. Everything
stays on this PC. Needs PyTorch (requirements-learn.txt); live video does not.
"""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from facefx import regions as R
from facefx.effects.swap import PATCH, Teacher, align, crop_face, reference_key
from facefx.imaging import imread
from facefx.models import MODELS_DIR, SWAP_STUDENT
from facefx.shape import ShapeWarper
from facefx.tracker import FaceTracker

STEPS = (("Look at the camera, relax your face", 5), ("Blink slowly a few times", 6),
         ("Turn your head slowly LEFT, then RIGHT", 12), ("Look UP, then DOWN, slowly", 9),
         ("Tilt your head to each side", 7), ("Talk: count from 1 to 15", 12),
         ("Smile, laugh, raise your eyebrows", 7), ("Look around with your eyes only", 6),
         ("Move closer, then further away", 6))


# ----- pictures of the user -------------------------------------------------

def record(cap, path: Path) -> bool:
    """Guided recording. Returns False if the user stopped it."""
    writer, title = None, "facefx learn (q = stop)"
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        for i, (text, seconds) in enumerate(STEPS):
            end = time.monotonic() + seconds
            while (left := end - time.monotonic()) > 0:
                ok, frame = cap.read()
                if not ok:
                    continue
                if writer is None:
                    size = (frame.shape[1], frame.shape[0])
                    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, size)
                writer.write(frame)
                view = cv2.flip(frame, 1)
                cv2.rectangle(view, (0, 0), (view.shape[1], 64), (0, 0, 0), -1)
                cv2.putText(view, text, (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(view, f"step {i + 1} of {len(STEPS)}, {left:.0f} s", (10, 53),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 220, 255), 1, cv2.LINE_AA)
                cv2.imshow(title, view)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    return False
    finally:
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()
    return writer is not None


def _signature(landmarks: np.ndarray) -> np.ndarray:
    """Pose and expression as one vector, without position, size and tilt."""
    m = align(landmarks)
    return ((landmarks[:468, :2] @ m[:, :2].T + m[:, 2]) / PATCH).ravel()


def varied_crops(clip: Path, count: int) -> list[np.ndarray]:
    """Aligned crops from a clip, chosen to differ as much as possible."""
    cap, tracker = cv2.VideoCapture(str(clip)), FaceTracker(mode="video")
    crops, signs, n = [], [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        lm = tracker.detect(frame, n * 33)
        n += 1
        if lm is None or n % 2:
            continue
        crops.append(crop_face(frame, align(lm)))
        signs.append(_signature(lm))
    cap.release()
    tracker.close()
    if len(crops) <= count:
        return crops
    # Farthest-point selection for two thirds, evenly spread frames for the rest.
    s = np.stack(signs)
    picked = [0]
    dist = np.linalg.norm(s - s[0], axis=1)
    for _ in range(count * 2 // 3):
        picked.append(int(dist.argmax()))
        dist = np.minimum(dist, np.linalg.norm(s - s[picked[-1]], axis=1))
    picked += np.linspace(0, len(crops) - 1, count - len(picked)).astype(int).tolist()
    return [crops[i] for i in sorted(set(picked))]


def photo_crops(photo: np.ndarray, count: int, seed: int = 0) -> list[np.ndarray]:
    """Crops of one photo with the head turned and the face moving, made by warping it."""
    tracker = FaceTracker()
    lm = tracker.detect(photo)
    tracker.close()
    if lm is None:
        return []
    f = R.face_width(lm) / 260.0  # large photos only cost time here
    if f > 1:
        photo = cv2.resize(photo, None, fx=1 / f, fy=1 / f, interpolation=cv2.INTER_AREA)
        lm = lm / f
    rng, fw, warper, out = np.random.default_rng(seed), R.face_width(lm), ShapeWarper(), []
    for i in range(count):
        yaw, pitch = np.radians(rng.uniform(-17, 17)), np.radians(rng.uniform(-13, 13))
        blink, jaw, smile = (rng.random(3) * (rng.random(3) < (0.4, 0.45, 0.35))).tolist()
        if i == 0:
            yaw = pitch = blink = jaw = smile = 0.0
        t = lm.copy()
        for eye in (R.RIGHT_EYE, R.LEFT_EYE):
            low = lm[eye[1:8], 1].mean()
            for k in eye[9:]:
                t[k, 1] += 0.9 * blink * max(low - lm[k, 1], 0)
        chin = [152, 148, 377, 176, 400, 200, 199, 175]
        t[R.LIPS_OUTER[1:10] + R.LIPS_INNER[1:10] + chin, 1] += 0.09 * jaw * fw
        for corner, side in ((61, -1), (291, 1)):
            t[corner, :2] += smile * fw * np.array([0.04 * side, -0.035])
        c = t[:468].mean(0)
        x, y, z = (t - c).T
        x, z = x * np.cos(yaw) + z * np.sin(yaw), z * np.cos(yaw) - x * np.sin(yaw)
        y, z = y * np.cos(pitch) - z * np.sin(pitch), z * np.cos(pitch) + y * np.sin(pitch)
        t = (np.stack([x, y, z], 1) + c).astype(np.float32)
        out.append(crop_face(warper.warp(photo.copy(), lm, t), align(t)))
    return out


# ----- training ---------------------------------------------------------------

def _build_net():
    import torch
    from torch import nn

    def block(i, o, stride=1):
        return nn.Sequential(nn.Conv2d(i, o, 3, stride, 1), nn.LeakyReLU(0.1, inplace=True),
                             nn.Conv2d(o, o, 3, 1, 1), nn.LeakyReLU(0.1, inplace=True))

    class Net(nn.Module):
        """U-Net over half-size cells; predicts the change, so it starts at "no swap"."""

        def __init__(self, c=(32, 64, 112, 176)):
            super().__init__()
            self.fold, self.unfold = nn.PixelUnshuffle(2), nn.PixelShuffle(2)
            self.d0, self.d1 = block(12, c[0]), block(c[0], c[1], 2)
            self.d2, self.d3 = block(c[1], c[2], 2), block(c[2], c[3], 2)
            self.u2, self.u1, self.u0 = block(c[3] + c[2], c[2]), block(c[2] + c[1], c[1]), block(c[1] + c[0], c[0])
            self.up = nn.Upsample(scale_factor=2, mode="nearest")
            self.out = nn.Conv2d(c[0], 12, 3, 1, 1)
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)

        def forward(self, x):
            a = self.d0(self.fold(x) * 2 - 1)
            b = self.d1(a)
            c = self.d2(b)
            y = self.u2(torch.cat([self.up(self.d3(c)), c], 1))
            y = self.u1(torch.cat([self.up(y), b], 1))
            y = self.u0(torch.cat([self.up(y), a], 1))
            return x + self.unfold(self.out(y))

    return Net()


def _batch(x, y, size: int, rng):
    """Random pairs, with the same small shift and lighting change on both pictures."""
    import torch
    import torch.nn.functional as F

    i = torch.from_numpy(rng.integers(0, len(x), size))
    a, b = x[i], y[i]
    ang, sc = rng.normal(0, 0.05, size), np.exp(rng.normal(0, 0.03, size))
    t = np.zeros((size, 2, 3), np.float32)
    t[:, 0, 0] = t[:, 1, 1] = np.cos(ang) * sc
    t[:, 1, 0] = np.sin(ang) * sc
    t[:, 0, 1] = -t[:, 1, 0]
    t[:, :, 2] = rng.normal(0, 0.025, (size, 2))
    grid = F.affine_grid(torch.from_numpy(t), a.shape, align_corners=False)
    ab = F.grid_sample(torch.cat([a, b], 1), grid, padding_mode="border", align_corners=False)

    def per(low, high, ch=1):
        return torch.from_numpy(rng.uniform(low, high, (size, ch, 1, 1)).astype(np.float32))

    # Exposure, white balance, contrast.
    gain = per(0.6, 1.45) * per(0.85, 1.15, 3)
    ab = ab.clamp(1e-3, 1) ** per(0.75, 1.3) * torch.cat([gain, gain], 1)
    # Light from one side.
    ramp = torch.linspace(-1, 1, PATCH).view(1, 1, 1, -1) * per(-0.2, 0.2) \
        + torch.linspace(-1, 1, PATCH).view(1, 1, -1, 1) * per(-0.15, 0.15)
    ab = (ab * (1 + ramp)).clamp(0, 1)
    a, b = ab[:, :3], ab[:, 3:]
    # Only the input gets webcam noise and softness.
    if rng.random() < 0.4:
        a = F.interpolate(F.interpolate(a, scale_factor=float(rng.uniform(0.45, 0.9)), mode="bilinear"),
                          (PATCH, PATCH), mode="bilinear")
    return (a + torch.randn_like(a) * per(0, 0.025)).clamp(0, 1), b


def train(inputs: list[np.ndarray], targets: list[np.ndarray], out: Path, key: str, minutes: float,
          start: Path | None = None, seed: int = 0) -> float:
    """Train on (crop, swapped crop) pairs and write the ONNX file. Returns the validation error (0 to 255)."""
    import torch

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    def tensor(imgs):
        return torch.from_numpy(np.stack(imgs)[..., ::-1].astype(np.float32).transpose(0, 3, 1, 2) / 255.0)

    x, y = tensor(inputs), tensor(targets)
    order = rng.permutation(len(x))
    held = order[:max(1, len(x) // 12)]
    kept = order[len(held):]
    xv, yv, x, y = x[held], y[held], x[kept], y[kept]

    # The middle of the crop is the face; the corners are never shown.
    yy, xx = np.mgrid[0:PATCH, 0:PATCH].astype(np.float32)
    face = np.exp(-(((xx - 64) / 44) ** 4 + ((yy - 68) / 56) ** 4))
    weight = torch.from_numpy(0.1 + face).view(1, 1, PATCH, PATCH)

    net = _build_net()
    if start is not None and start.exists():
        net.load_state_dict(torch.load(start, weights_only=True))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    average = {k: v.clone() for k, v in net.state_dict().items()}
    begin, limit, step, shown = time.monotonic(), minutes * 60, 0, 0.0
    while (done := (time.monotonic() - begin) / limit) < 1:
        for g in opt.param_groups:
            g["lr"] = 2e-3 * min(1.0, (step + 1) / 100) * (0.5 + 0.5 * np.cos(np.pi * done)) + 2e-5
        a, b = _batch(x, y, 12, rng)
        p = net(a)
        diff = (p - b).abs() * weight
        # Edges matter as much as colors, or lids and brows come out soft.
        dx = ((p[..., 1:] - p[..., :-1]) - (b[..., 1:] - b[..., :-1])).abs() * weight[..., 1:]
        dy = ((p[..., 1:, :] - p[..., :-1, :]) - (b[..., 1:, :] - b[..., :-1, :])).abs() * weight[..., 1:, :]
        loss = diff.mean() + dx.mean() + dy.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        step += 1
        d = min(0.998, step / (step + 20))
        with torch.no_grad():
            for k, v in net.state_dict().items():
                average[k].lerp_(v, 1 - d)
        if time.monotonic() - shown > 30:
            shown = time.monotonic()
            print(f"  {100 * done:3.0f} %  step {step}  loss {loss.item():.4f}", flush=True)

    net.load_state_dict(average)
    net.eval()
    with torch.no_grad():
        error = float(((net(xv) - yv).abs() * weight).sum() / (weight.sum() * 3 * len(xv)) * 255)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), out.with_suffix(".pt"))
    tmp = out.with_suffix(".part.onnx")
    torch.onnx.export(net, (torch.zeros(1, 3, PATCH, PATCH),), str(tmp), input_names=["face"],
                      output_names=["swapped"], opset_version=17, dynamo=False)
    import onnx

    model = onnx.load(str(tmp))
    onnx.helper.set_model_props(model, {"reference": key})
    onnx.save(model, str(tmp))
    tmp.replace(out)
    return error


def learn(cfg, clips: list[Path], count: int = 500, minutes: float = 15.0) -> int:
    """Everything after the recording."""
    try:
        import torch  # noqa: F401
    except ImportError:
        print("Learning needs PyTorch: .venv\\Scripts\\python -m pip install -r requirements-learn.txt")
        return 1
    reference = imread(cfg.reference_path)
    tracker = FaceTracker()
    ref_lm = tracker.detect(reference)
    tracker.close()
    if ref_lm is None:
        print(f"No face found in {cfg.reference_path}")
        return 1

    crops = [c for clip in clips for c in varied_crops(clip, count)]
    print(f"{len(crops)} different pictures of you from the recording")
    if clips and len(crops) < 60:
        print("That is too few. Record again with your face clearly visible.")
        return 1
    crops += photo_crops(imread(cfg.source_path), count // 4 if clips else count)

    teacher = Teacher(reference, ref_lm, use_gpu=True)  # only here; live video stays on the CPU
    print(f"Swapping {len(crops)} pictures with the full model ({teacher.device}) ...", flush=True)
    targets, t = [], time.monotonic()
    for i, c in enumerate(crops):
        targets.append(teacher.swap(c).round().astype(np.uint8))
        if i % 50 == 49:
            left = (time.monotonic() - t) / (i + 1) * (len(crops) - i - 1)
            print(f"  {i + 1} of {len(crops)}, about {left / 60:.0f} min left", flush=True)
    del teacher
    np.savez(MODELS_DIR / "learn_pairs.npz", inputs=np.stack(crops), targets=np.stack(targets))

    print(f"Training for {minutes:g} minutes ...", flush=True)
    out = MODELS_DIR / SWAP_STUDENT
    error = train(crops, targets, out, reference_key(reference), minutes, start=out.with_suffix(".pt"))
    print(f"Saved {out}. Average difference from the full model on unseen pictures: {error:.1f} of 255.")
    print("Start the filter: double-click Start-FaceFX.bat, or run .venv\\Scripts\\python -m facefx live --virtual-cam")
    return 0
