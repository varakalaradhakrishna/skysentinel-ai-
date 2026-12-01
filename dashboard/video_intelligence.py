"""
Page 3: Video Intelligence (Video Upload, Frame Extraction, YOLO + BLIP Analysis)
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Optional

import streamlit as st

from config import MONITORING_ZONES, SAMPLE_VIDEOS_DIR, ensure_directories
from dashboard.ui_helpers import get_vision_analyzer, safe_image_path
from database.db_manager import DBManager
from modules.pipeline import process_video_session
from modules.video_processor import VideoProcessor


def render(db: DBManager, session_id: Optional[str]) -> None:
    st.title("Video Intelligence")
    st.caption(
        "Upload a patrol video or process a sample clip through OpenCV frame extraction, "
        "YOLOv8n object detection, BLIP vision-language captioning, and SQLite indexing."
    )
    ensure_directories()

    col_cfg, col_input = st.columns([1, 1.3])

    with col_input:
        source_mode = st.radio(
            "Video Input Source",
            ["Upload Video File (.mp4 / .avi / .mov)", "Use Sample Patrol Video"],
            horizontal=True,
        )
        target_video: Optional[Path] = None

        if source_mode.startswith("Upload"):
            uploaded = st.file_uploader(
                "Upload Drone / Surveillance Video",
                type=["mp4", "avi", "mov", "mkv"],
            )
            if uploaded is not None:
                save_path = SAMPLE_VIDEOS_DIR / uploaded.name
                save_path.write_bytes(uploaded.getbuffer())
                target_video = save_path
                st.success(f"Saved upload: {uploaded.name}")
        else:
            existing = sorted(SAMPLE_VIDEOS_DIR.glob("*.mp4"))
            if not existing:
                if st.button("Generate Sample Synthetic Patrol Video"):
                    created = VideoProcessor.create_synthetic_patrol_video()
                    st.success(f"Generated {created.name}")
                    st.rerun()
            else:
                chosen = st.selectbox("Select Sample Video", [p.name for p in existing])
                target_video = SAMPLE_VIDEOS_DIR / chosen

        if target_video and target_video.exists():
            try:
                meta = VideoProcessor.inspect_video(target_video)
                st.info(
                    f"Video Metadata — Resolution: {meta['width']}x{meta['height']} | "
                    f"FPS: {meta['fps']} | Frames: {meta['total_frames']} | "
                    f"Duration: {meta['duration_sec']}s"
                )
            except Exception as exc:
                st.error(f"Invalid video file: {exc}")
                target_video = None

    with col_cfg:
        session_name = st.text_input(
            "Monitoring Session Name",
            value=f"Video Analysis {datetime.now().strftime('%H:%M:%S')}",
        )
        c1, c2 = st.columns(2)
        with c1:
            sample_interval = st.number_input("Sample Interval (sec)", min_value=0.5, max_value=30.0, value=1.0, step=0.5)
            patrol_hour = st.selectbox("Simulated Start Hour", [10, 14, 0, 2, 18], index=0)
        with c2:
            max_frames = st.number_input("Max Frames to Process", min_value=1, max_value=120, value=10, step=1)
            default_zone = st.selectbox("Primary Patrol Zone", list(MONITORING_ZONES.keys()))

        run_vlm = st.checkbox("Run BLIP Vision-Language Captioning", value=True)
        inject_anomaly = st.checkbox("Inject Simulated Drone Telemetry Anomaly", value=False)

    if st.button("Process Video & Index Frames", type="primary", disabled=(target_video is None)):
        if target_video is not None:
            progress = st.progress(0.0, text="Starting OpenCV & AI pipeline...")
            try:
                va = get_vision_analyzer()
                start_ts = datetime.now().replace(
                    hour=int(patrol_hour), minute=0, second=0, microsecond=0
                ).isoformat(timespec="seconds")

                def _cb(cur: int, total: int, msg: str) -> None:
                    progress.progress(cur / max(1, total), text=msg)

                result = process_video_session(
                    video_path=target_video,
                    db=db,
                    session_name=session_name,
                    start_timestamp=start_ts,
                    sample_interval_sec=float(sample_interval),
                    max_frames=int(max_frames),
                    run_vlm=run_vlm,
                    zone_sequence=[default_zone] * int(max_frames),
                    inject_telemetry_anomaly=inject_anomaly,
                    vision_analyzer=va,
                    progress_callback=_cb,
                )
                progress.progress(1.0, text="Complete!")
                st.session_state["selected_session_id"] = result["session_id"]
                st.success(
                    f"Indexed {result['frames_indexed']} frames | "
                    f"Logged {result['events_logged']} events | "
                    f"Triggered {result['alerts_triggered']} alerts | "
                    f"Mode: {', '.join(result['processing_modes'])}"
                )
                st.markdown(f"**One-Sentence Summary:** {result['summary_text']}")
            except Exception as exc:
                st.error(f"Video processing failed: {exc}")

    st.divider()
    st.subheader("Processed Frame Previews (Active Session)")
    frames = db.search_frames(session_id=session_id, limit=12)
    if not frames:
        st.info("No processed frames yet in this session.")
        return

    cols = st.columns(3)
    for idx, frm in enumerate(frames):
        with cols[idx % 3]:
            img = safe_image_path(frm.get("annotated_path")) or safe_image_path(frm.get("image_path"))
            if img:
                st.image(img, use_container_width=True)
            st.markdown(f"**{frm['frame_id']}** · `{frm['timestamp']}`")
            st.caption(f"Mode: `{frm['processing_mode']}` | Zone: {frm.get('location', 'Unknown')}")
            st.write(frm.get("vlm_caption") or "No caption")
