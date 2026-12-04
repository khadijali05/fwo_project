"""Streamlit dashboard for Smoke Detection."""

from __future__ import annotations

import os
import hashlib
import smtplib
from datetime import date, datetime, time, timezone
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from backend import live_view
from backend.authentication import (
    AdministratorAuthenticator,
    AuthenticationConfigurationError,
)
from backend.camera_manager import CameraConfigurationError
from backend.connector_files import ApplicationServices
from backend.email_alert import EmailAlertConfigurationError
from backend.finding_error import configure_error_logging
from backend.plate_reader import plate_text_label
from backend.pre_checks import PreChecks
from backend.smoke_confirmation import SmokeConfirmer
from backend.smoke_vehicle_match import SmokeVehicleMatcher
from backend.video_processor import VideoSession


PROJECT_ROOT = Path(__file__).resolve().parent
PAGE_NAMES = (
    "Overview",
    "Live monitoring",
    "Video testing",
    "Detection events",
    "Cameras",
    "Reports",
    "Settings",
)

st.set_page_config(
    page_title="Smoke Detection | Monitoring Console",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="expanded",
)

APP_LOGGER = configure_error_logging(PROJECT_ROOT)

st.markdown(
    """
    <style>
      :root { color-scheme: dark; }
      .stApp { background: #0b1220; }
      [data-testid="stSidebar"] { background: #101a2b; border-right: 1px solid #223149; }
      .block-container { padding-top: 2rem; max-width: 1500px; }
      .hero { padding: 1.5rem 1.7rem; border: 1px solid #263750; border-radius: 16px;
              background: linear-gradient(120deg, #14233a, #101a2b); margin-bottom: 1.25rem; }
      .eyebrow { color: #7dd3fc; font-size: .75rem; letter-spacing: .16em; font-weight: 700; }
      .hero h1 { margin: .45rem 0; color: #f2f6fc; font-size: 2rem; }
      .hero p { margin: 0; color: #a8b6c9; font-size: 1rem; }
      footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)


LIVE_PLAYER_HTML = """
<div class="live-player">
  <canvas role="img" aria-label="Live camera video"></canvas>
  <div class="live-note">Waiting for video</div>
</div>
"""

LIVE_PLAYER_CSS = """
.live-player { position: relative; width: 100%; aspect-ratio: 16 / 9; background: #05070a;
               border-radius: 6px; overflow: hidden; }
.live-player canvas { width: 100%; height: 100%; object-fit: contain; display: block; }
.live-note { position: absolute; inset: 0; display: flex; align-items: center; justify-content: center;
             color: #9aa4b2; font-size: 0.85rem; text-align: center; padding: 0 1rem; }
"""

# Reads the camera's picture stream (see backend/live_view.py). Pictures are decoded in
# the background and drawn at the pace the camera sent them, from a buffer just deep
# enough to cover recent delivery hiccups, so playback stays even.
LIVE_PLAYER_JS = """
export default function (component) {
  const { data, parentElement } = component;
  const root = parentElement.querySelector(".live-player");
  const canvas = root.querySelector("canvas");
  const context = canvas.getContext("2d");
  const note = root.querySelector(".live-note");
  if (root.stopLiveVideo) root.stopLiveVideo();

  const HEADER_BYTES = 16;     // JPEG length, picture number, camera time in ms
  const MARGIN_MS = 60;        // buffer kept on top of the slowest recent delivery
  const CATCH_UP = 0.03;       // when less buffer is needed, play 3% faster until it is used up
  const MAX_QUEUED = 60;
  let stopped = false;
  let controller = null;
  let epoch = "";
  let after = "";
  let problem = "";
  let offset = null;           // a picture is drawn at its camera time + offset
  const lateness = [];         // recent (arrival time - camera time)
  const queue = [];            // pictures waiting for their moment, oldest first
  let lastDrawnAt = performance.now();
  let lastTick = null;
  const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
  const showNote = (text) => {
    if (note.textContent !== text) note.textContent = text;
    note.style.display = text ? "flex" : "none";
  };
  const discard = (entry) => {
    entry.dropped = true;
    if (entry.bitmap) entry.bitmap.close();
  };
  const join = (a, b) => {
    const out = new Uint8Array(a.length + b.length);
    out.set(a);
    out.set(b, a.length);
    return out;
  };

  function receive(sentAt, jpeg) {
    lateness.push(performance.now() - sentAt);
    if (lateness.length > 75) lateness.shift();
    const wanted = Math.max(...lateness) + MARGIN_MS;
    if (offset === null || wanted > offset) offset = wanted;
    const entry = { sentAt, bitmap: null, dropped: false };
    queue.push(entry);
    while (queue.length > MAX_QUEUED) discard(queue.shift());
    createImageBitmap(new Blob([jpeg], { type: "image/jpeg" })).then(
      (bitmap) => (entry.dropped || stopped ? bitmap.close() : (entry.bitmap = bitmap)),
      () => (entry.dropped = true)
    );
  }

  function tick(now) {
    if (stopped) return;
    if (offset !== null && lastTick !== null && lateness.length) {
      const wanted = Math.max(...lateness) + MARGIN_MS;
      if (wanted < offset) offset = Math.max(wanted, offset - (now - lastTick) * CATCH_UP);
    }
    lastTick = now;
    let next = null;
    while (offset !== null && queue.length && queue[0].sentAt + offset <= now) {
      const entry = queue[0];
      if (entry.dropped) { queue.shift(); continue; }
      if (!entry.bitmap) break;  // still decoding: draw it on the next tick
      queue.shift();
      if (next) discard(next);   // running late: skip to the newest picture that is due
      next = entry;
    }
    if (next) {
      if (canvas.width !== next.bitmap.width || canvas.height !== next.bitmap.height) {
        canvas.width = next.bitmap.width;
        canvas.height = next.bitmap.height;
      }
      context.drawImage(next.bitmap, 0, 0);
      next.bitmap.close();
      lastDrawnAt = now;
      canvas.style.opacity = "1";
      showNote("");
    } else if (now - lastDrawnAt > 3000) {
      canvas.style.opacity = "0.35";
      showNote(problem || "No video from this camera right now");
    }
    requestAnimationFrame(tick);
  }

  async function readPictures(reader, streamEpoch) {
    let pending = new Uint8Array(0);
    while (!stopped) {
      const { value, done } = await reader.read();
      if (done) return;
      pending = pending.length ? join(pending, value) : value;
      while (pending.length >= HEADER_BYTES) {
        const header = new DataView(pending.buffer, pending.byteOffset, HEADER_BYTES);
        const size = header.getUint32(0, true);
        if (pending.length < HEADER_BYTES + size) break;
        receive(header.getFloat64(8, true), pending.subarray(HEADER_BYTES, HEADER_BYTES + size));
        after = streamEpoch + ":" + header.getUint32(4, true);
        pending = pending.subarray(HEADER_BYTES + size);
      }
    }
  }

  async function run() {
    while (!stopped) {
      if (document.visibilityState === "hidden") {
        await sleep(300);
        continue;
      }
      controller = new AbortController();
      try {
        const query = new URLSearchParams({ token: data.token, after });
        const response = await fetch(data.url + "?" + query.toString(), {
          cache: "no-store",
          signal: controller.signal,
        });
        if (response.status !== 200 || !response.body) {
          problem = response.status === 403 ? "Reload the page to see live video" : "Waiting for video";
          await sleep(1000);
          continue;
        }
        problem = "";
        const streamEpoch = response.headers.get("X-Epoch") || "";
        if (streamEpoch !== epoch) {  // the monitor was restarted: start a fresh timeline
          epoch = streamEpoch;
          offset = null;
          lateness.length = 0;
          while (queue.length) discard(queue.shift());
        }
        await readPictures(response.body.getReader(), streamEpoch);
      } catch (error) {
        if (stopped) break;
        if (error.name !== "AbortError") {
          problem = "Reconnecting";
          await sleep(1000);
        }
      }
    }
  }

  const onVisibility = () => {
    if (document.visibilityState === "hidden" && controller) controller.abort();
  };
  document.addEventListener("visibilitychange", onVisibility);
  requestAnimationFrame(tick);
  run();
  const stop = () => {
    stopped = true;
    document.removeEventListener("visibilitychange", onVisibility);
    if (controller) controller.abort();
    while (queue.length) discard(queue.shift());
  };
  root.stopLiveVideo = stop;
  return stop;
}
"""

LIVE_PLAYER = st.components.v2.component(
    "smoke_live_player", html=LIVE_PLAYER_HTML, css=LIVE_PLAYER_CSS, js=LIVE_PLAYER_JS
)


@st.cache_resource
def get_services() -> ApplicationServices:
    """Keep one set of shared services across Streamlit reruns."""
    return ApplicationServices(PROJECT_ROOT)


def _utc_bounds(start_day: date | None, end_day: date | None) -> tuple[str | None, str | None]:
    start = (
        datetime.combine(start_day, time.min, tzinfo=timezone.utc).isoformat(timespec="seconds")
        if start_day
        else None
    )
    end = (
        datetime.combine(end_day, time.max, tzinfo=timezone.utc).isoformat(timespec="seconds")
        if end_day
        else None
    )
    return start, end


def _show_login() -> None:
    st.markdown(
        """
        <section class="hero">
          <div class="eyebrow">ADMINISTRATOR ACCESS</div>
          <h1>Smoke Detection Console</h1>
          <p>Sign in to manage cameras and review monitoring events.</p>
        </section>
        """,
        unsafe_allow_html=True,
    )
    try:
        authenticator = AdministratorAuthenticator.from_environment()
    except AuthenticationConfigurationError as exc:
        st.error(str(exc))
        st.info(
            "Set SMOKE_DETECTION_ADMIN_USERNAME and SMOKE_DETECTION_ADMIN_PASSWORD_HASH "
            "in the environment before launching the dashboard. The password hash can be "
            "created with AdministratorAuthenticator.hash_password()."
        )
        return

    with st.form("admin_login"):
        username = st.text_input("Administrator username")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Sign in", type="primary", width="stretch")
    if submitted:
        result = authenticator.authenticate(username, password)
        if result.authenticated:
            st.session_state["authenticated"] = True
            st.rerun()
        st.error(result.message)


def _overview(services: ApplicationServices) -> None:
    cameras = services.camera_manager.list_cameras()
    event_count = services.event_store.list_events(page=1, page_size=1).total_records
    active_count = sum(camera.enabled for camera in cameras)
    st.subheader("Overview")
    first, second, third = st.columns(3)
    first.metric("Configured cameras", len(cameras))
    second.metric("Enabled cameras", active_count)
    third.metric("Saved CCTV events", event_count)
    if not cameras and event_count == 0:
        st.info("No cameras or detection events are configured yet. Add a camera to begin setup.")
    elif services.monitor is None:
        st.info("Live monitoring is stopped. Start it from Live monitoring when you are ready.")


def _camera_page(services: ApplicationServices) -> None:
    st.subheader("Camera management")
    st.caption("Camera credentials are encrypted in the local database when a protection key is configured.")
    with st.expander("Add a camera", expanded=not services.camera_manager.list_cameras()):
        with st.form("add_camera", clear_on_submit=True):
            display_name = st.text_input("Camera name", placeholder="Northbound gate 1")
            stream_url = st.text_input("Stream address", placeholder="rtsp://camera-address/stream")
            username = st.text_input("Camera username (optional)")
            password = st.text_input("Camera password (optional)", type="password")
            enabled = st.checkbox("Enable this camera", value=True)
            submitted = st.form_submit_button("Save camera", type="primary")
        if submitted:
            try:
                camera = services.camera_manager.add_camera(
                    display_name,
                    stream_url,
                    username=username or None,
                    password=password or None,
                    enabled=enabled,
                )
                st.success(f"Saved {camera.display_name}.")
                st.rerun()
            except (CameraConfigurationError, ValueError) as exc:
                st.error(str(exc))

    cameras = services.camera_manager.list_cameras()
    if not cameras:
        st.info("No cameras have been added.")
        return
    for camera in cameras:
        with st.container(border=True):
            info, controls = st.columns([4, 2])
            with info:
                st.markdown(f"**{camera.display_name}**")
                st.caption(
                    f"Status: {camera.status.replace('_', ' ').title()} · "
                    f"{'Enabled' if camera.enabled else 'Disabled'} · Stream address saved"
                )
            with controls:
                left, right = st.columns(2)
                if left.button("Test stream", key=f"test_{camera.camera_id}", width="stretch"):
                    try:
                        result = services.camera_manager.test_connection(camera.camera_id)
                        if result.status == "connected":
                            st.success(result.message)
                        else:
                            st.warning(result.message)
                    except CameraConfigurationError as exc:
                        st.error(str(exc))
                if right.button(
                    "Disable" if camera.enabled else "Enable",
                    key=f"toggle_{camera.camera_id}",
                    width="stretch",
                ):
                    services.camera_manager.set_enabled(camera.camera_id, not camera.enabled)
                    if services.monitor is not None:
                        services.monitor.refresh()
                    st.rerun()
            with st.expander("Edit camera"):
                st.caption("Leave the credential fields empty to keep the currently saved credentials.")
                with st.form(f"edit_{camera.camera_id}"):
                    edited_name = st.text_input("Camera name", value=camera.display_name)
                    edited_url = st.text_input("Stream address", value=camera.stream_url)
                    replace_credentials = st.checkbox("Replace saved credentials", value=False)
                    edited_username = st.text_input("New camera username", disabled=not replace_credentials)
                    edited_password = st.text_input(
                        "New camera password",
                        type="password",
                        disabled=not replace_credentials,
                    )
                    save_changes = st.form_submit_button("Save changes", type="primary")
                if save_changes:
                    try:
                        services.camera_manager.update_camera(
                            camera.camera_id,
                            display_name=edited_name,
                            stream_url=edited_url,
                            username=edited_username or None,
                            password=edited_password or None,
                            replace_credentials=replace_credentials,
                        )
                        if services.monitor is not None:
                            services.monitor.refresh()
                        st.success("Camera changes were saved.")
                        st.rerun()
                    except (CameraConfigurationError, ValueError) as exc:
                        st.error(str(exc))
                    except KeyError:
                        st.error("The camera no longer exists. Refresh the page and try again.")
                with st.popover("Remove", width="stretch"):
                    st.warning(f"Remove {camera.display_name} from this project?")
                    if st.button("Confirm removal", key=f"remove_{camera.camera_id}", type="primary"):
                        services.camera_manager.remove_camera(camera.camera_id)
                        if services.monitor is not None:
                            services.monitor.refresh()
                        st.rerun()


def _live_page(services: ApplicationServices) -> None:
    st.subheader("Live monitoring")
    st.caption("Live monitoring uses the configured CCTV streams and the existing project checkpoints.")
    preflight = PreChecks(PROJECT_ROOT, services.runtime_settings, services.camera_manager).run()
    if preflight.ready:
        st.success("System checks passed. Live monitoring can start.")
    else:
        st.error("Live monitoring cannot start until the required checks pass.")
    st.dataframe(
        pd.DataFrame(
            [
                {"Component": check.component, "Status": check.status.title(), "Details": check.message}
                for check in preflight.checks
            ]
        ),
        width="stretch",
        hide_index=True,
    )
    left, right = st.columns(2)
    with left:
        if st.button(
            "Start live monitoring",
            type="primary",
            width="stretch",
            disabled=not preflight.ready,
        ):
            try:
                monitor = services.start_monitor()
                monitor.refresh()
                st.success("Monitoring workers have been started for enabled cameras.")
            except Exception as exc:
                st.error(f"Monitoring could not start: {exc}")
    with right:
        if st.button("Stop live monitoring", width="stretch"):
            services.close()
            st.info("Live monitoring has stopped.")

    live_view.attach_monitor(services.monitor)
    if services.monitor is None:
        st.info("Monitoring is stopped. No CCTV stream is being read.")
        return
    if st.button("Reconnect stopped cameras"):
        services.monitor.refresh()
    if live_view.routes_enabled():
        _smooth_live_views(services)
    else:
        st.caption("Started with dashboard.py, so live video refreshes twice a second. Start with app.py "
                   "(Run Dashboard.bat does) for smooth video.")
        _live_views(services)


LIVE_LEGEND = (
    "Red boxes: smoke confirmed across several analyzed frames. Amber 'Smoke?' boxes: seen once, "
    "not yet confirmed and not saved as an event. Blue boxes: tracked vehicles."
)


def _live_token() -> str:
    """This session's key for the live video streams; signing out revokes it."""
    token = st.session_state.get("live_token")
    if token is None or not live_view.token_valid(token):
        token = st.session_state["live_token"] = live_view.issue_token()
    return token


def _smooth_live_views(services: ApplicationServices) -> None:
    """Camera tiles that play at the camera's frame rate; only the status lines refresh."""
    views = services.monitor.current_views() if services.monitor is not None else ()
    if not views:
        st.info("There are no cameras configured.")
        return
    token = _live_token()
    columns = st.columns(2 if len(views) > 1 else 1)
    for index, view in enumerate(views):
        camera_id = view.camera.camera_id
        with columns[index % len(columns)].container(border=True):
            st.markdown(f"**{view.camera.display_name}**")
            if view.camera.enabled:
                LIVE_PLAYER(data={"url": f"/live-stream/{camera_id}", "token": token}, key=f"live-{camera_id}")
            _camera_status(services, camera_id)
    st.caption(LIVE_LEGEND)


@st.fragment(run_every=1.0)
def _camera_status(services: ApplicationServices, camera_id: str) -> None:
    monitor = services.monitor
    if monitor is None:
        return
    view = next((item for item in monitor.current_views() if item.camera.camera_id == camera_id), None)
    if view is None:
        return
    status = view.status.replace("_", " ").title()
    detail = view.health or view.message
    st.caption(f"{status} · {detail}" if detail else status)


@st.fragment(run_every=0.5)
def _live_views(services: ApplicationServices) -> None:
    """Redraw only the camera tiles twice a second; the rest of the page stays put."""
    monitor = services.monitor
    if monitor is None:
        st.info("Monitoring is stopped. No CCTV stream is being read.")
        return
    views = monitor.current_views()
    if not views:
        st.info("There are no cameras configured.")
        return
    columns = st.columns(2 if len(views) > 1 else 1)
    for index, view in enumerate(views):
        with columns[index % len(columns)].container(border=True):
            st.markdown(f"**{view.camera.display_name}** · {view.status.replace('_', ' ').title()}")
            if view.latest_frame_jpeg:
                st.image(view.latest_frame_jpeg, width="stretch")
            elif view.message:
                st.caption(view.message)
            else:
                st.caption("Waiting for the first frame from this camera.")
            if view.health:
                st.caption(view.health)
    st.caption(LIVE_LEGEND)


def _events_page(services: ApplicationServices) -> None:
    st.subheader("Detection events")
    cameras = services.camera_manager.list_cameras()
    camera_options = {"All cameras": None, **{camera.display_name: camera.camera_id for camera in cameras}}
    selected_camera = st.selectbox("Camera", list(camera_options))
    first_filter, second_filter = st.columns(2)
    with first_filter:
        smoke_options = {
            "All smoke types": None,
            "Black smoke": "black_smoke",
            "Blue smoke": "blue_smoke",
            "White smoke": "white_smoke",
            "Grey smoke": "grey_smoke",
        }
        selected_smoke = st.selectbox("Smoke type", list(smoke_options))
        start_day = st.date_input("Start date (UTC)", value=None, key="event_start")
    with second_filter:
        association_options = {
            "All association states": None,
            "Associated": "associated",
            "Uncertain": "uncertain",
            "Unassociated": "unassociated",
        }
        selected_association = st.selectbox("Vehicle association", list(association_options))
        end_day = st.date_input("End date (UTC)", value=None, key="event_end")
    search = st.text_input("Search camera name, smoke type, or vehicle track ID")
    start_utc, end_utc = _utc_bounds(start_day, end_day)
    result = services.event_store.list_events(
        camera_id=camera_options[selected_camera],
        start_utc=start_utc,
        end_utc=end_utc,
        smoke_classification=smoke_options[selected_smoke],
        association_status=association_options[selected_association],
        search=search or None,
        page=1,
        page_size=500,
    )
    st.caption(f"{result.total_records} matching event(s). Showing up to 500 at a time.")
    if not result.records:
        st.info("No saved CCTV events match these filters.")
        return
    rows = [
        {
            "Time (UTC)": item["timestamp_utc"],
            "Camera": item["camera_name"],
            "Vehicle track ID": item["vehicle_track_id"],
            "Vehicle association": item["association_status"],
            "Smoke type": item["smoke_classification"] or "Unclassified",
            "Classification": item["classification_status"],
            "Plate location": item["plate_status"].replace("_", " ").title(),
            "Plate text": plate_text_label(item["license_plate"], item["plate_status"]),
            "Detector score": item["smoke_detector_score"],
        }
        for item in result.records
    ]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    _event_snapshot_viewer(services, result.records)
    csv_data = services.event_store.export_csv(
        camera_id=camera_options[selected_camera],
        start_utc=start_utc,
        end_utc=end_utc,
        smoke_classification=smoke_options[selected_smoke],
        association_status=association_options[selected_association],
        search=search or None,
    )
    st.download_button(
        "Download matching events (CSV)",
        data=csv_data,
        file_name="smoke_detection_events.csv",
        mime="text/csv",
    )


def _event_snapshot_viewer(services: ApplicationServices, records) -> None:
    """Show the saved frame for one event with its smoke box drawn on it."""
    with_snapshots = [record for record in records if services.event_store.snapshot_path(record)]
    with st.expander(f"Review event frames ({len(with_snapshots)} saved)"):
        if not with_snapshots:
            st.caption("Events saved from now on include the camera frame that triggered them.")
            return
        labels = {
            f"{record['timestamp_utc']} · {record['camera_name']} · score {record['smoke_detector_score']:.2f}"
            f" · {record['event_id'][:8]}": record
            for record in with_snapshots
        }
        record = labels[st.selectbox("Event", list(labels))]
        path = services.event_store.snapshot_path(record)
        frame = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR) if path else None
        if frame is None:
            st.warning("The saved frame could not be opened.")
            return
        x1, y1, x2, y2 = record["smoke_box"]
        cv2.rectangle(frame, (x1, y1), (x2, y2), (40, 60, 230), 3)
        if record.get("plate_box"):
            px1, py1, px2, py2 = record["plate_box"]
            cv2.rectangle(frame, (px1, py1), (px2, py2), (60, 200, 60), 2)
        st.image(frame, channels="BGR", width="stretch")
        st.caption(
            f"Saved frame: {path}. If this is a false alarm, copy the image into your training set as a "
            "background (negative) example with an empty label file."
        )


def _video_page(services: ApplicationServices) -> None:
    st.subheader("Video testing")
    st.caption("Uploaded clips are processed in a temporary session. Their results are not saved as CCTV events.")
    upload = st.file_uploader(
        "Choose a video file",
        type=("mp4", "avi", "mov", "mkv"),
        help="Supported formats: MP4, AVI, MOV, and MKV.",
    )
    if upload is None:
        old_session = st.session_state.pop("video_session", None)
        if old_session is not None:
            old_session.close()
        st.session_state.pop("video_result", None)
        st.session_state.pop("video_digest", None)
        st.info("Upload a clip to start a temporary analysis session.")
        return

    video_bytes = upload.getvalue()
    digest = hashlib.sha256(video_bytes).hexdigest()
    if st.session_state.get("video_digest") != digest:
        old_session = st.session_state.get("video_session")
        if old_session is not None:
            old_session.close()
        st.session_state["video_session"] = VideoSession(video_bytes, upload.name)
        st.session_state["video_digest"] = digest
        st.session_state.pop("video_result", None)

    st.caption(f"Selected file: {upload.name} · {len(video_bytes) / (1024 * 1024):.1f} MB")
    if st.button("Process video", type="primary"):
        progress = st.progress(0.0, text="Preparing the existing models…")
        try:
            settings = services.runtime_settings
            services.detection_pipeline.load()
            services.color_classifier.load()
            try:
                services.plate_reader.load()
            except Exception as exc:  # process without plates; each event then says plates were unavailable
                st.warning(f"Plate reading is unavailable ({type(exc).__name__}); the video is processed without it.")
            tracker = services.detection_pipeline.create_vehicle_tracker(settings.tracker_algorithm)

            def update_progress(item: object) -> None:
                value = getattr(item, "progress", None)
                if value is not None:
                    progress.progress(min(1.0, max(0.0, value)), text="Processing video…")

            result = st.session_state["video_session"].process(
                services.detection_pipeline,
                tracker,
                SmokeVehicleMatcher(),
                services.color_classifier,
                services.plate_reader,
                analysis_fps=settings.analysis_fps,
                confirmer=SmokeConfirmer(settings.confirm_hits, settings.confirm_window),
                event_cooldown_seconds=settings.event_cooldown_seconds,
                progress_callback=update_progress,
            )
            st.session_state["video_result"] = result
            progress.progress(1.0, text="Video processing complete.")
        except Exception as exc:
            st.error(f"Video processing could not complete: {exc}")

    result = st.session_state.get("video_result")
    if result is None:
        st.info("Choose Process video to run the existing detectors on this clip.")
        return

    metrics = st.columns(3)
    metrics[0].metric("Frames read", result.frames_read)
    metrics[1].metric("Frames analyzed", result.frames_analyzed)
    metrics[2].metric("Smoke events", len(result.events))
    st.caption(
        "As in live monitoring, repeat detections of the same vehicle, or of smoke with no vehicle, "
        f"within {services.runtime_settings.event_cooldown_seconds:g} seconds count as one event. "
        "The processed video still shows a box on every analyzed frame."
    )
    if result.issues:
        for issue in result.issues:
            st.warning(issue)
    st.video(result.output_path)
    output_path = Path(result.output_path)
    if output_path.is_file():
        st.download_button(
            "Download processed video",
            data=output_path.read_bytes(),
            file_name=f"processed{output_path.suffix}",
            mime="video/webm" if output_path.suffix == ".webm" else "video/mp4",
        )
    if not result.events:
        st.info("No smoke events were returned for this video processing run.")
        return
    rows = [
        {
            "Video time (seconds)": round(event.timestamp_seconds, 2),
            "Smoke type": event.colour.label or "Unclassified",
            "Classification": event.colour.status,
            "Vehicle association": event.association_status,
            "Vehicle track ID": event.vehicle_track_id,
            "Plate location": event.plate.status.replace("_", " ").title(),
            "Plate text": plate_text_label(event.plate.text, event.plate.status),
            "Detector score": event.smoke_detector_score,
        }
        for event in result.events
    ]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def _reports_page(services: ApplicationServices) -> None:
    st.subheader("Reports")
    cameras = services.camera_manager.list_cameras()
    camera_options = {"All cameras": None, **{camera.display_name: camera.camera_id for camera in cameras}}
    selected_camera = st.selectbox("Report camera", list(camera_options))
    date_range = st.date_input("Report period (UTC)", value=(), key="report_period")
    start_day = date_range[0] if len(date_range) > 0 else None
    end_day = date_range[1] if len(date_range) > 1 else start_day
    start_utc, end_utc = _utc_bounds(start_day, end_day)
    report = services.report_generator.generate(
        start_utc=start_utc,
        end_utc=end_utc,
        camera_id=camera_options[selected_camera],
    )
    st.metric("Matching CCTV events", report.total_events)
    if report.total_events == 0:
        st.info("There are no saved CCTV events in this period.")
        return
    st.caption(f"First event: {report.first_event_utc} · Last event: {report.last_event_utc}")
    one, two, three = st.columns(3)
    with one:
        st.markdown("**Smoke types**")
        st.dataframe(pd.DataFrame(report.smoke_type_counts.items(), columns=["Type", "Events"]), hide_index=True)
    with two:
        st.markdown("**Cameras**")
        st.dataframe(pd.DataFrame(report.camera_counts.items(), columns=["Camera", "Events"]), hide_index=True)
    with three:
        st.markdown("**Vehicle association**")
        st.dataframe(pd.DataFrame(report.association_counts.items(), columns=["Status", "Events"]), hide_index=True)
    st.caption(f"Classification unavailable for {report.classification_unavailable} event(s).")


def _settings_page(services: ApplicationServices) -> None:
    st.subheader("Settings")
    st.markdown("**Project folder**")
    st.code(str(PROJECT_ROOT), language=None)
    st.markdown("**Administrator login**")
    st.write("Set `SMOKE_DETECTION_ADMIN_USERNAME` and `SMOKE_DETECTION_ADMIN_PASSWORD_HASH` before launching.")
    st.markdown("**Camera credential protection**")
    if os.environ.get("SMOKE_DETECTION_CAMERA_KEY"):
        st.success("A camera credential encryption key is configured for this process.")
    else:
        st.warning("SMOKE_DETECTION_CAMERA_KEY is not set. Cameras without saved credentials can still be configured.")
    st.markdown("**Model files**")
    for filename in ("smoke_detector.pt", "vehicle_detector.pt", "plate_detector.pt"):
        model_path = PROJECT_ROOT / "models" / filename
        st.write(f"{'Available' if model_path.is_file() else 'Missing'} · `{filename}`")
    st.markdown("**Active GPU settings**")
    st.write(f"Device: `{services.runtime_settings.device}`")
    st.write(
        "Smoke confidence: "
        f"`{services.runtime_settings.smoke_confidence:.2f}` · "
        "Vehicle confidence: "
        f"`{services.runtime_settings.vehicle_confidence:.2f}` · "
        "Analysis speed: "
        f"`{services.runtime_settings.analysis_fps:g} FPS`"
    )
    st.write(
        f"GPU precision: `{services.runtime_settings.precision}` · "
        f"Smoke confirmation: `{services.runtime_settings.confirm_hits} of "
        f"{services.runtime_settings.confirm_window}` analyzed frames · "
        f"Event cooldown: `{services.runtime_settings.event_cooldown_seconds:g} s`"
    )
    st.divider()
    st.markdown("### Email detection alerts")
    st.caption(
        "When enabled, every saved CCTV detection sends this report: camera, UTC time, smoke type, "
        "detector confidence, vehicle association, track ID, and plate result."
    )
    alert_settings = services.email_alerts.get_settings()
    if not os.environ.get("SMOKE_DETECTION_CAMERA_KEY"):
        st.warning("Run setup_security.py before saving an SMTP app password for alerts.")
    with st.form("email_alert_settings"):
        alert_enabled = st.checkbox("Send email for each saved CCTV detection", value=alert_settings.enabled)
        recipients = st.text_input(
            "Alert recipient email address(es)",
            value=", ".join(alert_settings.recipient_addresses),
            placeholder="you@example.com, colleague@example.com",
        )
        smtp_host = st.text_input("SMTP server", value=alert_settings.smtp_host, placeholder="smtp.gmail.com")
        smtp_port = st.number_input("SMTP port", min_value=1, max_value=65535, value=alert_settings.smtp_port)
        use_starttls = st.checkbox("Use STARTTLS encryption", value=alert_settings.use_starttls)
        sender_address = st.text_input("Sender email address", value=alert_settings.sender_address)
        smtp_username = st.text_input("SMTP username", value=alert_settings.username)
        replace_password = st.checkbox("Set or replace SMTP app password", value=False)
        smtp_password = st.text_input(
            "SMTP app password",
            type="password",
            disabled=not replace_password,
            help="For Gmail, create an App Password in your Google Account; do not use your normal email password.",
        )
        saved = st.form_submit_button("Save email alert settings", type="primary")
    if saved:
        try:
            services.email_alerts.save_settings(
                enabled=alert_enabled,
                recipient_addresses=recipients,
                smtp_host=smtp_host,
                smtp_port=int(smtp_port),
                use_starttls=use_starttls,
                sender_address=sender_address,
                username=smtp_username,
                password=smtp_password or None,
                replace_password=replace_password,
            )
            st.success("Email alert settings were saved.")
            st.rerun()
        except EmailAlertConfigurationError as exc:
            st.error(str(exc))
    if alert_settings.password_configured:
        st.caption("An encrypted SMTP app password is saved for this project.")
    if st.button("Send test email", disabled=not alert_settings.password_configured):
        try:
            services.email_alerts.send_test()
            st.success("Test email sent.")
        except (EmailAlertConfigurationError, OSError, smtplib.SMTPException) as exc:
            st.error(f"Test email could not be sent: {type(exc).__name__}.")


if not st.session_state.get("authenticated", False):
    _show_login()
    st.stop()

try:
    app_services = get_services()
except Exception as exc:
    APP_LOGGER.error("Project services could not start: %s", type(exc).__name__)
    st.error(f"Project services could not start: {exc}")
    st.stop()

with st.sidebar:
    st.markdown("### SMOKE DETECTION")
    st.caption("Monitoring and analysis console")
    page = st.radio("Workspace", PAGE_NAMES, label_visibility="collapsed")
    st.divider()
    if st.button("Sign out", width="stretch"):
        st.session_state["authenticated"] = False
        live_view.revoke_token(st.session_state.pop("live_token", None))
        st.rerun()

st.markdown(
    """
    <section class="hero">
      <div class="eyebrow">VEHICLE EMISSIONS MONITORING</div>
      <h1>Smoke Detection Console</h1>
      <p>Review smoke detections from configured CCTV cameras.</p>
    </section>
    """,
    unsafe_allow_html=True,
)

try:
    if page == "Overview":
        _overview(app_services)
    elif page == "Live monitoring":
        _live_page(app_services)
    elif page == "Video testing":
        _video_page(app_services)
    elif page == "Detection events":
        _events_page(app_services)
    elif page == "Cameras":
        _camera_page(app_services)
    elif page == "Reports":
        _reports_page(app_services)
    elif page == "Settings":
        _settings_page(app_services)
except Exception as exc:
    APP_LOGGER.error("Dashboard section failed: page=%s error_type=%s", page, type(exc).__name__)
    st.error(f"This section could not load: {exc}")
