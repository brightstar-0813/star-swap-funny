# facefx: wear the target look on a video call

facefx changes your webcam image in real time so you look like `target.png`. A neural face swap changes the eyes, brows, nose, mouth and skin, and the other effects finish the look: green-hazel eyes, a fuller stubble beard, brown hair and the target's lighter skin tone on face and neck. A control panel adjusts all of it live. The result goes to a virtual webcam you can pick in Zoom, Google Meet, Teams or Discord.

![original, result, target](docs/compare.jpg)

It is built on free software: MediaPipe face landmarks and hair segmentation (Apache 2.0), OpenCV and NumPy, ONNX Runtime, pyvirtualcam, and OBS Studio for the virtual camera driver. The MediaPipe models download on first run (about 4.5 MB). The face swap models (InsightFace) are a separate step, see Setup, and are licensed for **non-commercial research use only**.

## How it works

Each frame, MediaPipe finds 478 face points, including the irises. The effects then edit only the parts that should change:

| Effect | Key | What it does |
| --- | --- | --- |
| swap | w | Neural face swap toward the target photo. See below |
| eyes | 1 | Recolors the iris with the target's color, ring by ring, keeping the pupil and catchlights. On a webcam-sized eye it is only a soft tint. Off gives your own eyes, also with the swap on |
| beard | 2 | Warps the stubble and mustache from the target photo onto your face along the face mesh |
| brows | 3 | Single hairs, even density and the target's brown on the eyebrows |
| marks | 4 | Moles and freckles from the target |
| hair | 5 | Recolors the hair and eyebrows to the target's brown |
| shape | 6 | Moves the face points toward the target's proportions, plus the 31 sliders in `[shape]` for eyes, brows, nose, mouth and face outline |
| skin | 7 | Shifts the skin color of the face, neck and ears toward the target's. Skin is found by its hue, so shaded skin under the jaw changes along with the lit face and no mask edge shows at the jaw line |
| contour | 8 | Copies the target's light and shadow around the eyes (lid crease, sockets) and along the nose |
| lip_color | 9 | Moves the lip color toward the target's lips, or a color you pick |
| sculpt | 0 | Shading for depth that a flat warp cannot add: an upper eyelid crease, shadow in the eye sockets, a light nose bridge with darker sides, hollows under the cheekbones |

The swap runs on the CPU on every frame, so nothing lags behind your movements. The full swap model (inswapper_128, the one LocalFaceSwap uses) takes about 750 ms per picture on a CPU, far too slow for video. So it is used as a teacher: `python -m facefx learn` trains a small network, for your face and this target photo only, to give the same result in about 6 ms. The network works on a 128-pixel face, and facefx adds only the change it makes to the live picture, which keeps your own sharpness and light. The inside of the mouth is always live. `skin_detail` sets how much of your own skin texture stays (1 = as sharp as your forehead and neck, lower = smoother skin and fewer spots), `live_lips` how much of your own lips, and `live_nose` how much of your own nose tip (the small network draws it blurry).

After the effects, the `[picture]` settings can change brightness, contrast, warmth and color saturation of the whole picture, and make the skin smoother or sharper. They are off (0) by default.

The brows and marks are stored as "how much darker than the bare skin" maps, so they follow your face and keep your own lighting. The beard has two layers measured on the target: a shadow over the whole beard area and the hairs on top, each moving your skin toward the target's beard colors. Iris and hair colors are taken relative to skin tone, so they look the same under warmer or cooler light.

The shape effect compares the face points of `Original.jpg` (your plain photo) with those of `target.png`. For these two photos the difference is small: the face outline moves by about 1 percent of the face width and at most 2 percent. Most of what makes the target look different is color and shading, which the skin and contour effects copy. The `[shape]` sliders are hand-set values on top of that, not measured from the photos; set any of them to 0 to leave that feature as it is. Each slider moves a small group of face points, and the points around it follow part of the way, the way soft tissue does (`soften`, in mesh rings; 0 turns it off). That keeps the skin next to a changed feature from creasing. The `[sculpt]` section sets the depth shading.

The `looks` folder has three starting points: `Natural swap` (the defaults in `config.toml`), and two without the swap: `European` (lower, straighter brows, deeper upper lids, a narrower nose, flatter cheekbones and a longer chin, made by warping and shading) and `Target only` (the target's colors, beard and shading with no shape or depth changes).

## Setup (Windows)

1. With Python 3.12 installed, create the environment once:

   ```
   python -m venv .venv
   .venv\Scripts\python -m pip install -r requirements.txt
   ```

2. Teach the face swap your face, once per target photo. Get the full model and PyTorch (about 850 MB and 200 MB to download), then record and train:

   ```
   .venv\Scripts\python scripts\get_swap_models.py
   .venv\Scripts\python -m pip install -r requirements-learn.txt
   .venv\Scripts\python -m facefx learn
   ```

   If you have LocalFaceSwap, add the path of its `models` folder to the first command to copy from there instead. `learn` records you for about 70 seconds with instructions on screen, then works for about 25 minutes. Use the webcam and the light you use in calls. The recording stays on this PC, in `outputs/learn.avi`; the pictures cut from it are in `models/learn_pairs.npz`. Both can be deleted afterwards. Running `learn` again continues from the last result. `--clip me.mp4` learns from a video you already have. Until this is done, live video runs without the swap.

3. Install OBS Studio from https://obsproject.com (free). Open it once, click **Start Virtual Camera**, then **Stop Virtual Camera**, and close OBS. This registers the "OBS Virtual Camera" device. Leave OBS closed afterwards.

## Run it on another PC (no Python needed)

```
.venv\Scripts\python scripts\build_app.py
```

This builds `dist\FaceFX\FaceFX.exe` and `dist\FaceFX-windows.zip` (about 140 MB; the learned face swap adds 5 MB). Copy the zip to the other Windows PC, unzip it, and double-click `FaceFX.exe`. It finds the first working webcam, opens the preview, and sends to OBS Virtual Camera if OBS is installed. `HOW-TO-USE.txt` in the zip covers the rest. `config.toml` and `target.png` sit next to the exe and can be edited there.

## Use it in a call

1. Close other apps that use your webcam.
2. Double-click `Start-FaceFX.bat`, or run:

   ```
   .venv\Scripts\python -m facefx live --virtual-cam
   ```

3. In the call app's video settings, choose **OBS Virtual Camera**. In a browser call, reload the page if it is not listed.

A preview window shows what your friend sees, and a "FaceFX controls" window opens next to it. The control panel has six tabs:

| Tab | Controls |
| --- | --- |
| Face swap | Swap on or off and its strength, how much of your own skin texture and lips stays |
| Colors and skin | Eye, hair and beard color and strength, eyebrow hairs, skin tone and skin color, the target's shading, moles, lip color |
| Eyes and brows | Eye opening, size, tilt, upper and lower lid height, inner corner, spacing; brow height, arch, inner ends, thickness; eyelid crease and eye socket depth |
| Nose and mouth | Nose width, bridge width, nostril width, tip width, length, tip lift, bridge shading; mouth width, lip fullness, upper and lower lip, corners, distance to the nose |
| Face | Lower face width, jaw corners, chin width and length, cheekbones, temples, forehead height, face length, cheek hollows; all shape and depth changes on or off, and how far the skin around a change follows it |
| Picture and looks | Brightness, contrast, warmth, saturation, smooth or sharp skin; saved looks |

Below the tabs, "All effects" scales everything, and "Before / after" switches it all off and on. Eye, hair, beard and lip colors come from a list of presets or a color picker (the picker pauses the video while it is open). "Save as look..." stores the current settings under a name in the `looks` folder, and picking a saved look switches to it at once, so you can change between looks during a call. Changes show on the next frame. "Save to config.toml" keeps them for next time, "Undo changes" goes back to the last saved settings. `--no-panel` starts without it.

The preview window also takes these keys:

| Key | Action |
| --- | --- |
| 1 to 9, 0 | Turn eyes, beard, brows, marks, hair, shape, skin, contour, lip color, sculpt on or off |
| w | Face swap on or off |
| space | Before/after: switch all effects off and on (good for the reveal) |
| `[` `]` | Weaker / stronger, for all effects |
| c | Switch to the next camera |
| p | Show the control panel again after closing it |
| s | Save a snapshot to `outputs/` |
| q or Esc | Quit |

The app skips virtual cameras such as OBS Virtual Camera and cameras that only give a black picture. `python -m facefx cameras` lists the webcams, and `camera = "..."` in config.toml picks one by number or name. Useful options: `--source 1` for a specific webcam, `--source photo.jpg` to try the effects and the panel on a photo, `--mirror` to mirror only the preview, `--only eyes,beard` to start with some effects, `--width 960 --height 540` if it runs slowly.

## Other commands

```
.venv\Scripts\python -m facefx image Original.jpg --compare outputs\compare.jpg   # still photo
.venv\Scripts\python -m facefx video clip.mp4 -o outputs\clip_fx.mp4 --side-by-side
.venv\Scripts\python -m facefx reference        # shows what is taken from target.png
.venv\Scripts\python -m facefx bench --source 0 # frame time on your webcam
.venv\Scripts\python scripts\make_test_video.py # test clip for when no webcam is attached
.venv\Scripts\python -m pytest
```

## Changing the look

Edit `config.toml`. Each effect has `enabled` and `strength`. Strength 1 gives the same amount of change as in the reference photo; above 1 the change is exaggerated (2 is twice as much). In the looks without the swap the beard is at 1.4 and the hair at 1.3, because on a 640x360 webcam the reference's own amount of change is hard to see. The `[shape]` section has the face shape sliders as fractions (0.1 is 10 percent), each with a comment saying which way it moves. `[sculpt]` has `crease`, `socket`, `bridge` and `cheeks`, from 0 to 1.5. `[picture]` has `brightness`, `contrast`, `warmth`, `saturation` and `skin_detail`, each from -1 to 1. The control panel is the easier way to set all of these. `scripts/make_webcam_like.py` makes a soft, low-resolution test frame for tuning this. Eyes, hair, beard and lip_color also take `color = "#RRGGBB"` to use a fixed color instead of the target's. To copy a different look, set `reference` to another front-facing photo. A photo of yourself edited to the look you want works best, because it is what the masks and color sampling are tuned for.

## Speed

Measured with `bench` on an i7-12700, CPU only, at 1280x720: 22 to 29 ms per frame with the default swap look, a third of it for finding the face. Live video finds the face in the next picture while the current one is being edited, so finding the face adds no time per picture: about 27 ms per picture on a real webcam recording, preview window included. In the looks without the swap, the shape warp takes 6 ms and beard, brows, marks, contour and sculpt 8 ms. In live video the shape slider offsets are worked out every second frame and reused in between, placed on the current head position. The hair model runs on a background thread. A 640x360 webcam is processed at its own size, which is about a quarter of the work.

`facefx/__init__.py` limits OpenBLAS to one thread. The shape warp solves a small linear system every frame, and with OpenBLAS's default thread pool that one solve took about 29 ms instead of 0.4 ms.

## Limits

- The swap knows only what it was taught. Expressions, head angles, glasses or light that were not in the recording can look soft or wrong; record again to add them. It works for one person and one target photo.
- The swap ends at the face outline. The jaw line, hair, ears and head shape stay yours.
- The swap was tested on photos, synthetic clips and two real webcam frames, not on a recording of a real call.
- The beard and brows are added by darkening, so they cannot cover a beard you already have or make hair lighter than your skin.
- Hair strands at the edge are recolored by how much darker they are than the background behind them. In front of a dark background they stay their own color.
- Only tested on a frontal photo and a synthetic clip with tilt and zoom. Large head turns are untested; expect the beard to look stretched near the jaw edge on the far side.
- Very bright eye colors look like colored contact lenses, because dark irises have little texture to work with.
- Lifting black hair to a light color looks flat. Dark and medium browns look natural.
- The shape sliders move whole features, so very large values (above about 0.3) bend nearby skin and look warped.
