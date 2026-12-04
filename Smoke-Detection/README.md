# Smoke-Detection

Professional Python application for detecting vehicle smoke in CCTV streams and uploaded videos. It uses the existing local YOLO checkpoints, GPU inference, temporary video testing, encrypted camera credentials, SQLite event storage, CSV exports, and an administrator dashboard.

## Requirements

- Windows 10 or 11
- Python 3.10
- NVIDIA GPU and a working NVIDIA driver
- Internet access on the first Florence-2 model load

The verified environment uses PyTorch 2.14.0 with CUDA 13.0 (`cu130`). The `requirements.txt` file requests that GPU build.

Florence-2 also requires `einops`, `timm`, and `accelerate`; all three are included because the existing colour-classification model imports or uses them while loading.

`lap` is included because the configured vehicle tracker uses it for track assignment.

## Optional runtime settings

The application uses `cuda:0` by default, which selects the first NVIDIA GPU. You can adjust the GPU device or processing values for the current PowerShell window before starting the dashboard:

```powershell
$env:SMOKE_DETECTION_DEVICE = "cuda:0"
$env:SMOKE_DETECTION_SMOKE_CONFIDENCE = "0.50"
$env:SMOKE_DETECTION_VEHICLE_CONFIDENCE = "0.25"
$env:SMOKE_DETECTION_ANALYSIS_FPS = "5"
$env:SMOKE_DETECTION_PRECISION = "fp32"        # fp32 (default, matches CPU), tf32, or fp16
$env:SMOKE_DETECTION_CONFIRM_HITS = "2"        # smoke must appear in 2 ...
$env:SMOKE_DETECTION_CONFIRM_WINDOW = "3"      # ... of the last 3 analyzed frames; set HITS=1 to turn off
$env:SMOKE_DETECTION_PREVIEW_FPS = "10"
$env:SMOKE_DETECTION_EVENT_COOLDOWN_SECONDS = "10"  # one event per vehicle (or per plume with no vehicle) per 10 s, live and video
```

All values are validated when the dashboard starts. The Settings page shows the active values.

### GPU precision

There is no “75%” or “80%” precision setting. GPUs offer a few fixed number formats:

| Mode | What it is | Effect with `smoke_detector.pt` (measured) |
|---|---|---|
| `fp32` | Full 32-bit float, strict. App default. | Identical to CPU. About 28 ms per frame on an RTX 4050 laptop GPU. |
| `tf32` | 32-bit range, 10-bit mantissa on tensor cores. PyTorch’s default for GPU convolutions. | Scores move by up to 0.004. |
| `fp16` | Half precision. | Scores move by up to 0.011. Fastest. |

None of the modes added or removed a detection at the 0.50 threshold in 1,098 test frames. FP32 is fast enough for 5 analyzed frames per second per camera, so there is no reason to give up accuracy. To check your own clips:

```powershell
python tools/compare_devices.py path\to\clip.mp4 --save-diffs diffs
```

It prints, per mode, how many frames contain smoke, how many detections differ from the CPU, and how far scores move. Frames that differ are saved with both sets of boxes drawn.

## Camera settings for stable streams

The app now reads every camera on its own thread over RTSP/TCP, so the application no longer causes broken or lagging feeds. If the picture is also distorted in the camera’s own web page, the damage happens before the app receives it. On Hikvision cameras (Configuration → Video/Audio → Video):

- **Video encoding:** H.264. Turn **H.264+ / H.265+ (Smart Codec) off**. Smart codecs stretch the time between key frames to several seconds, so a single lost packet smears the picture until the next key frame.
- **I-frame interval:** equal to the frame rate up to twice it (25–50 at 25 FPS). Shorter intervals recover from damage faster.
- **Bitrate type:** Constant, with a realistic maximum (about 4096 Kbps for 1080p, 2048 Kbps for 720p).
- **Resolution:** the smoke model looks at 640-pixel images, so a 4 MP main stream adds network load without helping smoke detection. Use 1080p, or the sub-stream (`rtsp://<ip>:554/Streaming/Channels/102`) when bandwidth is tight. Plate reading benefits from more pixels, so prefer 1080p when plates matter.
- **Network:** check the cable, PoE switch port, and any wireless bridge, and avoid many clients (NVR, browsers, this app) pulling the main stream at once.

Each camera tile on Live monitoring shows the received frame rate and the achieved AI rate. If the received rate is well below the camera’s configured rate, frames are being lost on the network or in the camera.

## Improving the model for CCTV

The checkpoint was trained on public images, mostly close-up and vivid smoke. Its validation scores (precision 0.89, recall 0.82) come from the same kind of images, so they do not describe distant CCTV footage. For CCTV:

1. **Collect false alarms.** Every saved event now includes its camera frame (`data/snapshots/`, viewable under Detection events). Add false-alarm frames to the training set as background images with empty label files; about 10% of the dataset is a common starting point.
2. **Label real CCTV smoke.** Even a few hundred labelled frames from your own cameras, at their real distance and angle, matter more than many more close-ups.
3. **Train for small objects.** Use a stronger scale augmentation (for example `scale=0.9`), and try `imgsz=960` or `1280` for both training and inference (`SMOKE_DETECTION_IMAGE_SIZE`). Measure the speed with `tools/compare_devices.py --imgsz 960`.
4. **Validate on CCTV.** Keep a held-out set of frames from your own cameras and choose the confidence threshold from its precision–recall curve instead of using 0.50 by default.

## Tests

```powershell
pip install pytest
python -m pytest tests -q
```

The GPU tests need CUDA. Set `SMOKE_DETECTION_TEST_VIDEO` to a clip with visible smoke and `SMOKE_DETECTION_TEST_TRAFFIC_VIDEO` to a clip with vehicles to run the detection, tracking, and processed-video checks; without them, those tests are skipped.

## Create the project environment

Open PowerShell in this folder and run:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Check that PyTorch can see the NVIDIA GPU:

```powershell
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'GPU not available')"
```

The first value should be `True`. If it is `False`, check the NVIDIA driver and reinstall the CUDA-enabled PyTorch build shown in `requirements.txt`.

## Configure protected settings

The dashboard requires an administrator username, a hashed administrator password, and a Fernet key for saved camera credentials. Do not put real values in source files.

Run the secure local setup helper once. It prompts for your password without displaying it, saves only a password hash, and generates the camera encryption key:

```powershell
python setup_security.py
```

Close PowerShell and open a new one after the helper finishes. The new terminal will receive the saved Windows user environment settings.

## Start the dashboard

With the virtual environment active and the settings configured, from this folder:

```powershell
streamlit run app.py
```

`app.py` starts the dashboard together with the smooth live video route, and Streamlit reads `.streamlit/config.toml` from the folder it is started in. `streamlit run dashboard.py` also works, but the live tiles then refresh only twice a second.

Open the local address Streamlit prints, sign in, and add the real camera stream addresses. Enter camera usernames and passwords in their own protected fields, never in the stream address.

## Email alerts

Open **Settings** in the dashboard and complete **Email detection alerts** when you are ready. Enter your recipient email address, SMTP server details, sender email, and SMTP app password. The password is encrypted locally with the key created by `setup_security.py`; it is never shown in the dashboard.

For a Gmail address, use `smtp.gmail.com`, port `587`, STARTTLS, and a Google App Password. Save the settings, send the built-in test email, then enable alerts. Each saved CCTV detection sends an email with its camera name, UTC time, smoke type and confidence, vehicle association and track ID, plus its plate result.

## Model files

The project uses these existing copied checkpoints in `models`:

- `smoke_detector.pt` — smoke detection
- `vehicle_detector.pt` — vehicle detection and tracking
- `plate_detector.pt` — locates license-plate regions on associated vehicles

The smoke colour classifier uses the existing Florence-2 model identifier (`microsoft/Florence-2-base`). Its files download to `models/florence2_cache` the first time it is used. It classifies black, blue, white, and grey smoke when the available evidence supports a classification; otherwise it reports uncertainty or unavailability.

## How live monitoring works

1. You add real CCTV stream settings in the Cameras page.
2. You start monitoring from Live monitoring.
3. The application loads the smoke and vehicle checkpoints once on the GPU.
4. Each enabled camera has its own tracker state. Smoke is associated with a vehicle only when the geometric evidence is sufficient.
5. The Live monitoring page plays each camera at its own frame rate, about half a second behind live, so the boxes can be placed on every frame (see the main README).
6. Real CCTV events are saved in `data/events.sqlite3`, then appear in Detection events and Reports.

Uploaded video tests are temporary. They are processed and shown in the dashboard but are not saved as CCTV events.

## Plate information

The system uses `plate_detector.pt` to locate the plate region on an associated vehicle, then uses the approved EasyOCR component on the GPU to read the plate text. EasyOCR downloads its required OCR weights into `models/easyocr_cache` the first time it is used.

Plate text is saved only when OCR returns a usable result. When the plate is too small, blurry, obstructed, or not readable, the event reports its plate location status without inventing text.

## Important limitations

Smoke-to-vehicle association is an evidence-based geometric estimate. A smoke detection alone does not prove which vehicle emitted it. Review the association status and score for each event.


## Double-click startup on this laptop

Use `Run Dashboard.bat` (or the **Run Smoke Detection** desktop shortcut).
It uses `.venv310`, loads your saved Windows user security settings, and opens
http://localhost:8501 automatically. Keep its console open while using the app;
press Ctrl+C to stop. If the dashboard is already running, the launcher opens it.

This laptop uses `requirements-local.txt`, which selects CUDA 12.6 wheels for
its current NVIDIA driver. To rebuild the environment:

```powershell
py -3.10 -m venv .venv310
.\.venv310\Scripts\python.exe -m pip install -r requirements-local.txt
```

Initial generated login details are stored locally in `data/LOGIN.txt`.
Keep that file private. Run `setup_security.py` to choose a new password;
then restart the dashboard. The helper also replaces the camera encryption key,
so saved camera and email passwords may need to be entered again.
