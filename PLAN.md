# Plan: live "target look" filter for video calls

Goal: in a live call, make my webcam face look like `target.png` (an edited photo of me) while I talk and move. The target differs from `Original.jpg` in five visible ways:

| Feature | Original | Target |
| --- | --- | --- |
| Eyes | dark brown | green-hazel |
| Beard | almost none | short stubble beard with mustache |
| Eyebrows | black, thinner | brown, fuller |
| Hair | black | dark brown with lighter strands |
| Skin | plain | a few moles and freckles |

## Approach

Landmark-driven effects on the real frame, with everything taken from `target.png` at startup. Each feature is a separate effect that can be toggled and scaled during the call.

I chose this over a neural face swap (Deep-Live-Cam, FaceFusion with inswapper_128). Those need a CUDA GPU for real-time output, which this machine does not have. The inswapper weights are also licensed for non-commercial research only, and at 128 px they do not keep small details such as iris color reliably.

| Part | Tool | License |
| --- | --- | --- |
| Face and iris landmarks | MediaPipe Face Landmarker (478 points) | Apache 2.0 |
| Hair mask | MediaPipe hair segmenter | Apache 2.0 |
| Image processing | OpenCV, NumPy | Apache 2.0, BSD |
| Virtual webcam | pyvirtualcam + OBS Virtual Camera | GPL 2 |

## Steps

1. [x] Research agent skills (skills.sh, anthropics/skills). Nothing exists for OpenCV, MediaPipe or virtual cameras, so the project defines its own in `.claude/skills/`: `face-ar-effects` and `virtual-camera-windows`.
2. [x] Environment: Python 3.12 venv, mediapipe 1.5 (with opencv-contrib-python), pyvirtualcam, pytest. Models in `models/`.
3. [x] Core: tracker with One Euro smoothing, mesh warper, region tables, model downloader.
4. [x] Reference builder: read `target.png` once and extract iris color, hair color, and beard and brow detail maps.
5. [x] Effects: iris recolor, beard and mustache transfer, brow transfer, hair recolor.
6. [x] CLI: `image` (still photo plus comparison panel), `live` (webcam, preview, hotkeys, virtual camera), `bench`.
7. [x] Tests and checks: pytest, run on `Original.jpg` and compare with `target.png`, frame-time benchmark on a synthetic motion clip.
8. [x] README with setup and call instructions.
9. [x] Packaged app (PyInstaller, one folder) for a PC with a webcam; camera selection that skips virtual cameras.
10. [x] Stronger defaults after the first real webcam test (640x360): strength above 1 exaggerates.
11. [x] Second real test said the face still did not read like the target, and the eyes and hair looked painted. Measured the face points of Original.jpg against target.png: the proportions are nearly the same (outline about 1 percent of face width apart). Added a shape warp (measured difference plus hand-set sliders for eye opening, nose width, jaw width, lips), a skin tone shift, and the target's eye and nose shading. Softened the eyes, tied brow color to hair color, and removed the copper band at the hairline and the doubled moles in the beard.
12. [x] Control panel (Tk window next to the preview) with sliders for every effect and face feature, color presets and a picker, save to config.toml and undo. Added eye size, nose length, mouth width and chin length sliders.
13. [x] Third real test said the beard looked fake and the eyes and hair awkward. The beard is now a measured shadow layer plus hairs, each moving the skin toward the target's beard colors, sampled softer to match a webcam. The irises have a dark rim and lid shadow, and the edge pixels are no longer lifted into a pale ring. Stray hair strands are recolored through an edge matte, and hair chroma follows lightness.
14. [x] Fourth real test: "looks like covering fake skin", and a request for more controls. The skin tone lift stopped at the jaw (the shaded neck failed the color test), so the face read as a mask; skin is now found by hue with jaw-based zones and the lift covers neck and ears. The shape warp resamples with cubic interpolation, keeping fine skin texture. New controls: eye tilt, eyebrow height, cheekbones, face length, beard color, lip color, picture brightness, contrast, warmth, saturation and smooth or sharp skin, and saved looks.

15. [x] Fifth request: the face still did not read as European, and finer controls that change the layout naturally. Added 19 fine shape sliders (upper and lower lid, inner eye corner, eye spacing, brow arch, inner brow ends, brow thickness, bridge, nostril and tip width, tip lift, upper and lower lip, mouth corners, distance from nose to mouth, chin width, jaw corners, forehead, temples) with a soft-tissue falloff so the skin around a moved feature follows it. Added the sculpt effect (eyelid crease, eye socket depth, nose bridge, cheek hollows). The defaults are now a "European" look picked by eye: lower and straighter brows, deeper upper lid, narrower nose and bridge, flatter cheekbones, longer chin. The `looks` folder ships it as `European` next to `Target only`. The control panel moved to five tabs and is smaller than before (820 x 402). Frame time stayed at 32 ms: offsets are reused every other live frame, and the skin and hair shrink, the contour factor and the sculpt drawing got faster.

## Results

- `python -m facefx image Original.jpg` gives a result close to the target on eye color, beard, mustache, brows, hair color and moles. See `outputs/compare.jpg`.
- 56 tests pass (`python -m pytest`).
- Frame time on this machine at 1280x720: 32 ms mean, 38 ms p95, measured on the synthetic motion clip. A 640x360 webcam is processed at its own size.
- Changes made during the build: the hair model is the small dedicated hair segmenter on a background thread (the multiclass model took about 100 ms a frame). Iris and hair colors are applied relative to skin tone, because copied as-is the target's gray-green iris looked blue under warmer light.
- Tested by the user on a second PC with a 640x360 webcam and OBS. The shape, skin and contour effects have not been seen on that webcam yet.

