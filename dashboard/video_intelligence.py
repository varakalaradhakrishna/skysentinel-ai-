"""
Page 3: Video Intelligence (Video Upload, Frame Extraction, YOLO + BLIP Analysis)
"""

from __future__ import annotations

import html
from datetime import datetime
from pathlib import Path
from typing import Optional

import streamlit as st

from config import (
    MONITORING_ZONES,
    SAMPLE_VIDEOS_DIR,
    YOLO_FAST_MODEL_PATH,
    ensure_directories,
)
from dashboard.ui_helpers import (
    get_vision_analyzer,
    render_page_header,
    render_section_header,
    safe_image_path,
)
from database.db_manager import DBManager
from modules.object_detector import ObjectDetector
from modules.pipeline import process_video_session
from modules.video_processor import VideoProcessor
from modules.vision_analyzer import VisionAnalyzer


def render(db: DBManager, session_id: Optional[str]) -> None:
    render_page_header(
        title="Video Intelligence",
        subtitle="Ingest patrol video, extract deduplicated frames with OpenCV, and run YOLO11s tiled + BLIP VLM analysis.",
        eyebrow="COMPUTER VISION // INGESTION PIPELINE",
        badges=[("OPENCV", "sim"), ("YOLO11S + TILED + BLIP", "ok")],
    )
    ensure_directories()

    col_input, col_cfg = st.columns([1.2, 1.0], gap="large")

    with col_input:
        render_section_header("1. Video Source", "Upload surveillance footage or select a sample clip")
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
                st.success(f"Loaded upload: {uploaded.name}")
        else:
            existing = sorted(SAMPLE_VIDEOS_DIR.glob("*.mp4"))
            if not existing:
                if st.button("Generate Sample Synthetic Patrol Video", use_container_width=True):
                    created = VideoProcessor.create_synthetic_patrol_video()
                    st.success(f"Generated {created.name}")
                    st.rerun()
            else:
                chosen = st.selectbox("Select Sample Video", [p.name for p in existing])
                target_video = SAMPLE_VIDEOS_DIR / chosen

        if target_video and target_video.exists():
            try:
                meta = VideoProcessor.inspect_video(target_video)
                st.markdown(
                    f"""
                    <div class="sky-card" style="padding:0.75rem 1rem;">
                        <div class="sky-kpi-label" style="color:#22d3ee;">Stream Metadata</div>
                        <div style="font-size:0.86rem;color:#e2e8f0;margin-top:0.2rem;">
                            <b>Resolution:</b> {meta['width']}×{meta['height']} &nbsp;|&nbsp;
                            <b>FPS:</b> {meta['fps']} &nbsp;|&nbsp;
                            <b>Frames:</b> {meta['total_frames']} &nbsp;|&nbsp;
                            <b>Duration:</b> {meta['duration_sec']}s
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            except Exception as exc:
                st.error(f"Invalid video file: {exc}")
                target_video = None

    with col_cfg:
        render_section_header("2. Pipeline Parameters", "Sampling stride, zone context & AI options")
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

        accuracy_mode = st.selectbox(
            "Detection Accuracy Profile",
            [
                "High Accuracy (YOLO11s + 2x2 Tiled + Night CLAHE)",
                "Fast CPU (YOLOv8n Single-Pass)",
            ],
            index=0,
        )
        conf_threshold = st.slider(
            "Detection Confidence Threshold",
            min_value=0.20,
            max_value=0.75,
            value=0.35,
            step=0.05,
        )

        opt1, opt2 = st.columns(2)
        with opt1:
            run_vlm = st.checkbox("Enable BLIP VLM Captioning", value=True)
        with opt2:
            inject_anomaly = st.checkbox("Inject Telemetry Anomaly", value=False)

        run_btn = st.button(
            "🚀 Process Video & Index Frames",
            type="primary",
            disabled=(target_video is None),
            use_container_width=True,
        )

    if run_btn and target_video is not None:
        progress = st.progress(0.0, text="Initializing OpenCV & AI pipeline...")
        try:
            if accuracy_mode.startswith("High Accuracy"):
                va = get_vision_analyzer()
                va.detector.confidence_threshold = float(conf_threshold)
                va.detector.tiled_inference = True
                va.detector.low_light_boost = True
            else:
                fast_det = ObjectDetector(
                    model_path=YOLO_FAST_MODEL_PATH,
                    confidence_threshold=float(conf_threshold),
                    tiled_inference=False,
                    low_light_boost=False,
                )
                va = VisionAnalyzer(detector=fast_det)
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
            st.markdown(
                f"""
                <div class="sky-summary-banner">
                    <div class="sky-kpi-label" style="color:#22d3ee;">Generated 1-Sentence Video Summary</div>
                    <div style="font-size:0.98rem;color:#f8fafc;">{html.escape(result['summary_text'])}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        except Exception as exc:
            st.error(f"Video processing failed: {exc}")

    render_section_header("Processed Frame Gallery", "Latest indexed frames in the selected session")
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
            caption_txt = html.escape(frm.get("vlm_caption") or "No caption")
            st.markdown(
                f"""
                <div class="sky-frame-meta">
                    <div style="display:flex;justify-content:space-between;align-items:center;">
                        <code style="color:#67e8f9;font-size:0.8rem;">{html.escape(frm['frame_id'])}</code>
                        <span class="sim-tag">{html.escape(frm.get('location', 'Unknown'))}</span>
                    </div>
                    <div style="font-size:0.74rem;color:#64748b;margin:0.25rem 0;">
                        {html.escape(frm['timestamp'])} · {html.escape(frm['processing_mode'])}
                    </div>
                    <div style="font-size:0.83rem;color:#e2e8f0;line-height:1.4;">{caption_txt}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
