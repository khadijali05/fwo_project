# FWO Smoke Detection

FWO is a Python dashboard for detecting smoke from vehicles in CCTV streams and uploaded videos. It includes vehicle and license plate detection, camera monitoring, event storage, reports, and email alerts.

The application lives in [`Smoke-Detection/`](Smoke-Detection/). Its detailed setup guide is [`Smoke-Detection/README.md`](Smoke-Detection/README.md).

## Quick start

Use Windows 10 or 11, Python 3.10, and an NVIDIA GPU with a working driver. In PowerShell:

```powershell
cd Smoke-Detection
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python setup_security.py
streamlit run app.py
```

Run the last command from inside `Smoke-Detection`. `app.py` serves the dashboard plus the smooth live video, and the folder's `.streamlit/config.toml` is only read from there. On Windows, `Run Dashboard.bat` does all of this.

The first model load downloads Florence-2 and EasyOCR files. The YOLO detector weights are included under `Smoke-Detection/models/`.

## Keep credentials private

Run `setup_security.py` to configure the administrator password and camera encryption key. Enter camera and email credentials in the dashboard; do not commit secrets or local data files.


## How your smoke detection pipeline works

Think of the app like a security guard watching a video: it receives pictures, checks some of them for smoke and vehicles, tries to connect any smoke to a vehicle, and saves an alert.

```text
Camera
  ↓
Read a frame
  ↓
Choose frames for AI analysis
  ├── Smoke model: “Do I see smoke?”
  └── Vehicle model + tracker: “Do I see a vehicle, and have I seen it before?”
                ↓
       Compare smoke and vehicle positions
                ↓
      Estimate whether they are connected
                ↓
  Describe smoke colour and, if possible, read a plate
                ↓
 Save a live event → update dashboard → optionally send email
```

The uploaded-video path follows a similar process, but it has different event rules.

## 1. Starting the app and loading models

When you click **Run Dashboard**, the launcher starts Streamlit using the app’s Python environment. After login, the app creates its camera, event, email, and AI services.

Before live monitoring starts, it checks that:

- CUDA is available for GPU processing.
- The required model files exist.
- Camera credential encryption is configured when saved credentials need it.

The smoke checkpoint is **`smoke_detector.pt`** in `Smoke-Detection/models/`, alongside the vehicle and plate checkpoints. The loader checks that the smoke checkpoint contains the expected `smoke` class. These models are loaded when monitoring starts, not separately for every frame.

[Launcher](Smoke-Detection/run_dashboard.py) · [Service setup and monitor startup](Smoke-Detection/backend/connector_files.py#L66) · [Readiness checks](Smoke-Detection/backend/pre_checks.py#L36) · [Model paths and loading](Smoke-Detection/backend/detection_pipeline.py#L69)

The app also loads Florence-2, which helps describe smoke colour, and the plate detector plus EasyOCR, which can read plates. Florence-2 is **not** the model deciding whether smoke exists. It is used after the smoke detector finds something. Loading these supporting models can add startup time; if a required model cannot load, monitoring may fail to start.

## 2. Getting video from the camera

Camera details are stored in the app’s camera database. Saved usernames and passwords are encrypted. RTSP feeds are opened over **TCP** (`OPENCV_FFMPEG_CAPTURE_OPTIONS=rtsp_transport;tcp`, set by the app unless you set it yourself), so lost network packets are re-sent instead of turning into grey blocks. HTTP snapshot addresses (for example Hikvision `http://<ip>/ISAPI/Streaming/channels/101/picture`) are polled as one JPEG per request.

Each camera has its own **frame-reader thread** that pulls frames at the camera’s own frame rate and keeps only the newest one. The AI worker takes that newest frame whenever it is free. This matters: the camera keeps sending video while the AI is busy, and when frames were only read between AI steps the connection backed up. The feed then fell further and further behind live and eventually broke up or disconnected. In a local test with a 25 FPS H.264 stream, the old read-then-process loop was 27 seconds behind after 70 seconds and then overran the stream buffer; with the reader thread every frame was decoded and the AI always saw the current frame.

If the camera read fails three times in a row, or no frame arrives for several read timeouts, the worker reconnects. A reconnect starts fresh tracking and smoke-confirmation history.

The app cannot restore image information that the camera or network already lost. If the camera’s own web page also shows a distorted picture, fix that at the camera first; see *Camera settings for stable streams* in [`Smoke-Detection/README.md`](Smoke-Detection/README.md).

[Camera transport and frame reader](Smoke-Detection/backend/camera_transport.py) · [Camera worker and reconnect logic](Smoke-Detection/backend/cctv_monitor.py)

## 3. Why the AI does not inspect every frame

Live AI analysis runs about **5 times per second per camera** (`SMOKE_DETECTION_ANALYSIS_FPS`), timed by the clock rather than by counting frames. Counting frames failed for cameras that report a nonsense frame rate such as 90000.

A brief puff of smoke or a fast-moving motorcycle can still fall between analyzed frames and be missed.

### Smooth live video, with boxes that stay on the vehicles

The Live monitoring page plays every frame the camera sends, at the camera's own pace. To keep the boxes on moving vehicles, the picture is shown **slightly behind live, usually about half a second**. By then the analyses just before and just after a frame are both finished, so its boxes are placed between the two: a vehicle seen in both moves smoothly from one box to the next. Each tile's status line shows the current delay; it grows on its own when the AI slows down.

Frames are timed by the stream's own timestamps, not by when the computer happened to read them, so a busy moment on the PC does not make the video jump. The browser reads each camera from `/live-stream/<camera>` on the dashboard's own port and draws the pictures from a small buffer.

This needs the dashboard started with `app.py` (`Run Dashboard.bat` does). Started with `streamlit run dashboard.py`, the page still works but redraws the tiles only twice a second. When nobody has the page open, pictures are prepared only at the preview rate (`SMOKE_DETECTION_PREVIEW_FPS`, 10 per second), which saves processing.

Keep `Smoke-Detection/.streamlit/config.toml`. It stops Streamlit from running a full Python garbage collection after every page refresh. With the AI models loaded, each of those collections froze the whole app for more than 0.1 s, several times a second: the video stuttered and the AI analyzed fewer frames.

[Live video](Smoke-Detection/backend/live_view.py) · [Box interpolation](Smoke-Detection/backend/overlay.py) · [Stream timestamps](Smoke-Detection/backend/camera_transport.py) · [Analysis timing](Smoke-Detection/backend/cctv_monitor.py) · [Settings](Smoke-Detection/backend/settings.py)

## 4. How `smoke_detector.pt` decides something looks like smoke

For each selected frame, the smoke model looks for patterns it learned during training. It returns a box around a possible object, its class, and a **confidence score**.

The current live settings are:

| Setting | Current behavior |
|---|---|
| Smoke model | `smoke_detector.pt` only |
| Smoke confidence | `0.50` |
| Smoke IoU | `0.60` |
| Image size | `640` |
| Device | `cuda:0` |
| GPU precision | Strict FP32: TF32 is turned off so GPU results match the CPU (`SMOKE_DETECTION_PRECISION`) |
| Confirmation | Smoke must appear in 2 of the last 3 analyzed frames before it becomes an event |

A **0.50 confidence threshold** means predictions with a lower model score are discarded. It does **not** mean “there is a 50% real-world chance this is smoke.” Lowering the threshold tends to show more possible detections, including more false alarms. Raising it tends to hide weaker detections, including some real ones.

**IoU** is used when the model proposes overlapping boxes. It helps decide when overlapping proposals should be treated as duplicate boxes. The detector internally handles its model input at 640 pixels; the returned box is then used to draw on the camera image.

The smoke call uses the shared IoU setting, currently `0.60`, and only returns the checkpoint’s `smoke` class.

**Confirmation.** A smoke box seen in only one analyzed frame is drawn as an amber “Smoke?” box and is not saved. It becomes a red, confirmed box once smoke overlaps the same area in at least 2 of the last 3 analyzed frames (`SMOKE_DETECTION_CONFIRM_HITS` / `SMOKE_DETECTION_CONFIRM_WINDOW`). That removes one-frame flickers from reflections, glare, and passing objects, and adds at most about 0.4 s before an event.

**CPU versus GPU.** PyTorch runs GPU convolutions in TF32 by default: float32 range, but only a 10-bit mantissa. The app now turns that off. Measured on 1,098 frames with this checkpoint, strict GPU FP32 gives the same scores as the CPU to five decimal places, TF32 moves scores by at most 0.004, and even FP16 moves them by at most 0.011, with no detection appearing or disappearing at 0.50. FP32 takes about 28 ms per frame on an RTX 4050 laptop GPU, well inside the 200 ms budget at 5 FPS. Numeric precision therefore does not explain large differences in false positives. Run `python tools/compare_devices.py <clip>` on your own clips to check them.

[Smoke inference and precision](Smoke-Detection/backend/detection_pipeline.py) · [Confirmation](Smoke-Detection/backend/smoke_confirmation.py) · [Current settings](Smoke-Detection/backend/settings.py#L42)

## 5. How vehicles are found and given IDs

A separate model looks for the supported vehicle labels: `car`, `motorcycle`, `bus`, and `truck`. The tracker then compares detections across analyzed frames and tries to keep the same ID on the same moving vehicle.

An ID is only the tracker’s temporary guess that two boxes belong to the same vehicle. It is not a permanent identity. The ID can disappear or change if the vehicle is obscured, the image is damaged, the detector misses it, or the camera reconnects.

The tracker uses the configured vehicle confidence (`0.25`) as the score needed to start or confirm a track, and still requests weaker boxes down to `0.10` so it can keep an existing track alive through partial occlusion. Live monitoring and video testing create the tracker the same way. Small, distant, partly hidden motorcycles are still harder for a model to recognize.

Finally, the model-load check only requires **at least one** supported vehicle class. A “ready” message does not prove that this checkpoint has a `motorcycle` class. Its label must also be spelled `motorcycle`; a different name such as `motorbike` is not in the supported-label list.

[Vehicle tracker thresholds](Smoke-Detection/backend/tracking_id.py) · [Vehicle labels and model validation](Smoke-Detection/backend/detection_pipeline.py)

## 6. How the app guesses which vehicle is associated with smoke

The app does not understand exhaust or prove which object created the smoke. It makes a **position-and-timing guess**:

1. It remembers recent vehicle tracks.
2. It expands each vehicle box by 150 pixels horizontally and 100 pixels vertically.
3. It checks how much of the smoke box overlaps that expanded area and how close the boxes are.
4. It gives less weight to older vehicle sightings.

The spatial score is 70% overlap and 30% closeness. The older the vehicle sighting, the more its score decays.

- **Associated:** best score is at least `0.40`, and it beats the next-best vehicle by at least `0.10`.
- **Uncertain:** best score is at least `0.22`, but it does not meet the stronger association rule.
- **Unassociated:** no candidate reaches `0.22`.

That means smoke near two vehicles can be uncertain, and smoke close to a vehicle can be incorrectly associated even if it came from somewhere else.

[Association rules and scoring](Smoke-Detection/backend/smoke_vehicle_match.py#L18)

## 7. How smoke colour and license plates are handled

After a smoke box is found, the colour classifier looks only at that crop:

- A pixel-based check estimates black, white, grey, and blue shares.
- Florence-2 writes a caption that can support or disagree with that estimate.
- A colour needs at least a 30% pixel share to be selected.
- If Florence-2 and the pixel check disagree, the colour is marked uncertain.

This describes the crop’s appearance; it does not prove that the object is smoke. The pixel share is not a calibrated probability.

Plate reading is attempted only if the smoke was associated with a vehicle. The plate detector searches inside the vehicle crop; EasyOCR then tries to read the plate text. If there is no associated vehicle, the plate is marked “not checked.” A missed plate does not cancel a smoke event.

[Smoke-colour classification](Smoke-Detection/backend/color_classifier.py#L148) · [Plate detection and reading](Smoke-Detection/backend/plate_reader.py#L92)

## 8. When an alert is saved or sent

In **live monitoring**, every smoke result gets an association status, including uncertain and unassociated results. The app builds an event containing the camera, time, smoke score and box, association result, colour result, and any plate result. It saves that event in SQLite first.

The slow steps after a detection (Florence-2 caption, plate OCR, saving, email) run on a separate event thread, so they never pause a camera’s video or AI. A failed email does not undo the saved event.

Each event also saves the full camera frame that triggered it, in `data/snapshots/`. Open **Detection events → Review event frames** to see it with the smoke box drawn. False alarms found this way are the most valuable images to add to the training set as negative examples.

The live cooldown is **10 seconds per vehicle** (the associated track, or the closest candidate). Smoke with no vehicle candidate cools down per camera, so one lingering plume no longer creates an event on every analyzed frame.

[Event queue and cooldown](Smoke-Detection/backend/cctv_monitor.py) · [Saving events and snapshots](Smoke-Detection/backend/event_store.py) · [Email alerts](Smoke-Detection/backend/email_alert.py)

## 9. How uploaded-video testing differs

Uploaded video keeps its original frame dimensions and is analyzed at about **5 frames per second** by default. It uses the smoke detector, vehicle tracker, association, colour classifier, and plate reader.

It applies the same 2-of-3 smoke confirmation and the same cooldown as live monitoring, measured in video time, so the event count matches what live monitoring would save for that footage. Every frame of the processed video has boxes: on analyzed frames they are exactly what the models found, and on the frames in between they are placed between the two neighbouring analyses, so they follow moving vehicles. Results belong to that video session; they are not saved as CCTV events in the live SQLite event database.

The processed video is written as H.264 MP4 (VP8 WebM as a fallback) so it plays in the browser, and it can be downloaded from the page.

[Uploaded-video processing](Smoke-Detection/backend/video_processor.py) · [Video page](Smoke-Detection/dashboard.py)

## 10. Why common things happen

- **Smoke is missed:** it may appear between analyzed frames, be too small or far away, score below `0.50`, last for only one analyzed frame, or not resemble the training examples. The training images are mostly close-up, vivid smoke; distant CCTV smoke needs CCTV examples in the training set.
- **False alarms on real CCTV:** usually scene content that the training set never showed as “not smoke” (haze, dust, sky, glare, white vehicles). Review the saved event frames and add the false alarms to the training set as background images.
- **A motorcycle has no box or ID:** the motorcycle may be small, distant, or partly hidden, or score below the vehicle confidence of `0.25`.
- **A box is slightly off a fast vehicle:** between two analyses a box moves in a straight line, so a vehicle that turns or brakes hard within that fifth of a second can sit a little off its box. If boxes trail every vehicle, check that the dashboard was started with `app.py`.
- **The image turns grey, blocky, or smeared:** the camera or network lost data. Check whether the camera’s own web page shows the same damage, then adjust the camera’s stream settings.
- **Several cameras slow one another down:** each camera reads on its own thread, but the detectors are shared and take turns. The Live monitoring page shows each camera’s received frame rate, achieved AI rate, and display delay.
- **Live video takes several seconds to appear:** the decoder has to wait for the camera's next complete picture (I-frame). Set the camera's I-frame interval as described in [`Smoke-Detection/README.md`](Smoke-Detection/README.md).

One visual detail: OpenCV’s colour tuples are **BGR**, not RGB. The code’s vehicle-box colour `(220, 150, 40)` therefore appears blue/cyan, not amber; the smoke-box colour `(40, 60, 230)` appears red.

In one sentence: **`smoke_detector.pt` looks for smoke; another model looks for vehicles; a tracker gives vehicles temporary IDs; geometry guesses whether smoke is near one of them; then the app adds colour and plate details, saves a live event, and may email it.**
