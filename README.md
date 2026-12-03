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
streamlit run dashboard.py
```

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

Camera details are stored in the app’s camera database. Saved usernames and passwords are encrypted. For RTSP feeds, the app requests TCP transport; for HTTP snapshot cameras, it repeatedly fetches and decodes a JPEG image.

A camera worker reads frames continuously. If the camera read fails three times in a row, the worker disconnects and tries to reconnect. The app also retries if it cannot open the stream.

**Important:** The unreliable grey-frame rejection was removed. A frame that the decoder returns successfully is now passed to the preview and may be passed to the AI. The remaining frame check only requires an image with three colour channels and non-empty dimensions. It does not determine whether the picture looks healthy.

So if a camera sends a grey or blocky image but the decoder still says “read succeeded,” the app can display and analyze it. The app cannot restore image information that the camera or decoder lost.

[Camera transport](Smoke-Detection/backend/camera_transport.py) · [Frame-reading loop and reconnect logic](Smoke-Detection/backend/cctv_monitor.py#L163) · [Basic frame-shape check](Smoke-Detection/backend/detection_pipeline.py#L171)

## 3. Why the AI does not inspect every frame

The preview updates around **10 times per second**, while live AI analysis is configured for about **5 frames per second per camera**. The app calculates a stride from the camera’s frame rate and analyzes only frames that land on that stride.

For example, with a 25 FPS stream, it analyzes roughly every fifth frame. That saves GPU work, but a brief puff of smoke or a fast-moving motorcycle might appear between analyzed frames and be missed.

The boxes are drawn over the latest preview image using the latest AI results. They are **not recalculated on every preview update**, so a box can briefly appear behind a moving object or remain visible until the next analysis clears or updates it.

[Analysis rate and frame selection](Smoke-Detection/backend/settings.py#L42) · [Frame stride and preview updates](Smoke-Detection/backend/cctv_monitor.py#L193)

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
| GPU precision | Half precision is not explicitly enabled by this pipeline |

A **0.50 confidence threshold** means predictions with a lower model score are discarded. It does **not** mean “there is a 50% real-world chance this is smoke.” Lowering the threshold tends to show more possible detections, including more false alarms. Raising it tends to hide weaker detections, including some real ones.

**IoU** is used when the model proposes overlapping boxes. It helps decide when overlapping proposals should be treated as duplicate boxes. The detector internally handles its model input at 640 pixels; the returned box is then used to draw on the camera image.

The smoke call uses the shared IoU setting, currently `0.60`. Also, the prediction call does not explicitly limit results to only a particular class ID. The checkpoint must contain the expected `smoke` class to load. If it has other classes too, the code could return those as smoke detections as well because the prediction call does not filter by class ID.

[Smoke inference and class handling](Smoke-Detection/backend/detection_pipeline.py#L147) · [Current settings](Smoke-Detection/backend/settings.py#L42)

## 5. How vehicles are found and given IDs

A separate model looks for the supported vehicle labels: `car`, `motorcycle`, `bus`, and `truck`. The tracker then compares detections across analyzed frames and tries to keep the same ID on the same moving vehicle.

An ID is only the tracker’s temporary guess that two boxes belong to the same vehicle. It is not a permanent identity. The ID can disappear or change if the vehicle is obscured, the image is damaged, the detector misses it, or the camera reconnects.

**There is a mismatch between the settings and the live tracker.** The settings show vehicle confidence `0.25` and IoU `0.60`, but live monitoring and video testing create the tracker without passing those values. The tracker therefore uses its own defaults: confidence `0.15` and IoU `0.45`.

There is another tracker threshold that matters for motorcycles: the tracker’s “start a new ID” threshold is at least `0.50`. A motorcycle might be detected with a score above `0.15` but below `0.50`; the tracker can see that box but may not start a new track for it. Small, distant, partly hidden motorcycles are also harder for a model to recognize.

Finally, the model-load check only requires **at least one** supported vehicle class. A “ready” message does not prove that this checkpoint has a `motorcycle` class. Its label must also be spelled `motorcycle`; a different name such as `motorbike` is not in the supported-label list.

[Vehicle tracker defaults and thresholds](Smoke-Detection/backend/tracking_id.py#L27) · [Vehicle labels and model validation](Smoke-Detection/backend/detection_pipeline.py#L11)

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

There is also a possible tracking issue in the live code: when smoke is detected, the app replays up to ten recent frames to help make the match. The tracker had already processed those frames once, so replaying them can update its history a second time and may affect IDs or associations.

[Association rules and scoring](Smoke-Detection/backend/smoke_vehicle_match.py#L18) · [Recent-frame replay](Smoke-Detection/backend/cctv_monitor.py#L223)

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

If email alerts are enabled, the app then tries to send an email. A failed email does not undo the saved event. Email sending happens in the camera worker, so a slow SMTP server can briefly delay that camera’s work.

The live cooldown is **10 seconds per confirmed vehicle track ID**. Events without a confirmed ID do not get that per-vehicle cooldown, so the same visible smoke could be saved repeatedly across analyzed frames.

The bell in the dashboard is only a **count summary**—today’s saved events and overall saved events. It is not itself a browser pop-up notification. The Workspace “Detection rate” is currently a placeholder, shown as a dash.

[Event creation and cooldown](Smoke-Detection/backend/cctv_monitor.py#L235) · [Saving events](Smoke-Detection/backend/event_store.py#L118) · [Email alerts](Smoke-Detection/backend/email_alert.py#L136) · [Bell summary](Smoke-Detection/dashboard.py#L1391)

## 9. How uploaded-video testing differs

Uploaded video keeps its original frame dimensions and is analyzed at about **5 frames per second** by default. It uses the smoke detector, vehicle tracker, association, colour classifier, and plate reader.

Its event rules are stricter than live monitoring:

- It reports only smoke that is confidently associated with a vehicle.
- It reports a vehicle track only once, with at least one second between reports.
- It avoids reporting highly similar plate strings more than once.
- Its results belong to that video session; they are not saved as CCTV events in the live SQLite event database.

So the same smoke might appear in the live feed as an unassociated event but not appear in uploaded-video results.

[Uploaded-video processing](Smoke-Detection/backend/video_processor.py#L79) · [Video-page tracker setup](Smoke-Detection/dashboard.py#L1046)

## 10. Why common things happen

- **Smoke is missed:** it may appear between analyzed frames, be too small or obscured, score below `0.30`, or not resemble the training examples.
- **A motorcycle has no box or ID:** the model may not have that class, the motorcycle may be small or partly hidden, or the tracker may not start an ID because its new-track threshold is `0.50`.
- **A box seems to lag:** the preview updates more frequently than AI analysis, so the app reuses the last analysis result between checks.
- **The image turns grey or blocky:** the current code no longer rejects visibly corrupted frames. If the camera decoder returns one successfully, it can reach the preview and AI. The drawn boxes are added to a copy of the frame; drawing them is not what turns the original camera image grey.
- **CPU and GPU results differ slightly:** the CUDA and CPU can produce slightly different floating-point results, so predictions close to the confidence cutoff may be kept on one device and dropped on another.
- **Several cameras slow one another down:** each camera reads on its own worker, but AI processing is protected by a shared lock. They take turns using the shared inference path.

One visual detail: OpenCV’s colour tuples are **BGR**, not RGB. The code’s vehicle-box colour `(220, 150, 40)` therefore appears blue/cyan, not amber; the smoke-box colour `(40, 60, 230)` appears red.

In one sentence: **`smoke_detector.pt` looks for smoke; another model looks for vehicles; a tracker gives vehicles temporary IDs; geometry guesses whether smoke is near one of them; then the app adds colour and plate details, saves a live event, and may email it.**
