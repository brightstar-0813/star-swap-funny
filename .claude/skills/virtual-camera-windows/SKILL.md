---
name: virtual-camera-windows
description: Send processed frames to Zoom, Google Meet, Teams, Discord or a browser call on Windows through a virtual webcam (pyvirtualcam with the OBS or Unity Capture backend), and fix it when the camera does not show up. Use when working on facefx live mode, the --virtual-cam option, webcam capture, or when the user asks how to use the effect in a call.
---

# Virtual camera on Windows

`pyvirtualcam` does not ship a camera driver. It writes frames into a driver that another program installed. On Windows it supports two:

| Backend | Install | Name shown in call apps |
| --- | --- | --- |
| `obs` | A current OBS Studio release (free, GPL) | OBS Virtual Camera |
| `unitycapture` | Unity Capture driver, registered with its install script | Unity Video Capture |

OBS is the usual choice. After installing it, open OBS once, click Start Virtual Camera, click Stop Virtual Camera, and close OBS. This registers the camera device. Leave OBS closed while facefx runs, because only one program can feed the device at a time.

## Code rules

- Open the camera with `pyvirtualcam.Camera(width, height, fps, fmt=PixelFormat.BGR)` so OpenCV frames go in without a color conversion.
- The frame size sent must match the size the camera was opened with. Open it after reading the first webcam frame.
- A webcam source paces the loop by itself. Only for a video file source, call `cam.sleep_until_next_frame()` after `cam.send()`; with a webcam it adds lag.
- If opening fails, print the install steps above and keep running with the preview window only. Do not crash.
- Never draw the HUD (fps, toggles) into frames sent to the virtual camera. Draw it on a copy for the preview.
- The control panel (`facefx/panel.py`) is a Tk window on the main thread. The loop calls `panel.update()` (non-blocking `root.update()`) right after `cv2.waitKey`. Never call `root.mainloop()` and never move Tk or `cv2.imshow` to another thread. A modal dialog (the color picker) pauses frames to the virtual camera while it is open.

## Webcam capture rules

- Never capture from a virtual camera while sending to one. Once OBS is installed, "OBS Virtual Camera" is an ordinary DirectShow device and is often index 0; reading it gives black frames (seen on a real user PC: black preview at 640x360). `facefx/camera.py` lists devices by name with `cv2_enumerate_cameras` (same order as OpenCV's DirectShow indexes) and skips virtual ones.
- Treat a camera that returns only near-black frames for about a second as unusable and try the next one.

- Open integer sources with `cv2.CAP_DSHOW`. The default MSMF backend can take several seconds to open on Windows.
- Request MJPG at 1280x720 and 30 fps. Many USB webcams only reach 30 fps at 720p in MJPG. Set the format last: on DirectShow, setting the frame rate afterwards silently returns to YUY2 (measured on a USB 2.0 camera: 9.8 fps instead of 23.7) while the driver still reports 30 fps.
- Set `CAP_PROP_BUFFERSIZE` to 1 so the loop processes the newest frame and latency stays low.
- A string source is a video file. Use it for testing without a webcam.

## Using it in a call

1. Close any app that is already using the real webcam (Camera app, Teams in the background), because the script needs it.
2. Start `python -m facefx live --virtual-cam`.
3. In the call app, open video settings and pick "OBS Virtual Camera". Browsers list devices when the page loads, so reload the Meet tab if the camera is missing.
4. The call app may mirror your self-view. The other person sees the unmirrored image, which is normal.

## Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| `'obs' backend: OBS Virtual Camera device not found! Did you install OBS?` | OBS is not installed, or its virtual camera was never started. Install OBS and do the start/stop step once. |
| Preview is black | FaceFX is reading a virtual camera or a covered one. Press c to switch, or set `camera` in config.toml. |
| Call app shows a still OBS logo or black frame | facefx is not running, or OBS itself holds the device. Close OBS. |
| Webcam fails to open | Another app holds it, or the index is wrong. Try `--source 1`. |
| Low fps | Lower capture to 960x540 with `--width 960 --height 540`, or turn off effects you do not need in config.toml. |
