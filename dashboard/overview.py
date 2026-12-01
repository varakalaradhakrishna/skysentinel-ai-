"""
Page 1: Command Center (Overview) for SkySentinel AI.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd
import plotly.express as px
import streamlit as st

from config import PROPERTY_NAME
from dashboard.ui_helpers import get_vision_analyzer, render_kpi_card, style_plotly_dark
from database.db_manager import DBManager
from modules.pipeline import process_video_session, seed_simulated_day_shift
from modules.video_processor import VideoProcessor
from modules.vision_analyzer import VisionAnalyzer


def render(db: DBManager, session_id: Optional[str]) -> None:
    st.title("Command Center")
    st.caption(f"Property: {PROPERTY_NAME}")

    frames = db.search_frames(session_id=session_id, limit=5000)
    events = db.get_events(session_id=session_id)
    alerts = db.get_alerts(session_id=session_id)
    telemetry = db.get_telemetry(session_id=session_id)

    high_alerts = sum(1 for a in alerts if a["severity"] == "High")
    anom_tel = sum(1 for t in telemetry if t.get("is_anomalous"))

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Indexed Frames", len(frames), "SQLite frame-by-frame index")
    with c2:
        render_kpi_card("Logged Events", len(events), "Objects + context observations")
    with c3:
        render_kpi_card("Security Alerts", len(alerts), f"{high_alerts} High severity")
    with c4:
        render_kpi_card("Telemetry Points", len(telemetry), f"{anom_tel} anomalous [SIMULATED]")

    # Grounded One-Sentence Summary Banner
    sess = db.get_session(session_id) if session_id else None
    summary_text = (
        sess.get("summary_text")
        if sess and sess.get("summary_text")
        else VisionAnalyzer.build_one_sentence_summary(
            events=events, alerts=alerts, total_frames=len(frames)
        )
    )
    st.markdown(
        f"""
        <div class="sky-card">
            <div class="sky-kpi-label">Session Intelligence Summary</div>
            <div style="font-size:1.02rem;color:#f1f5f9;">{summary_text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Quick Actions for Demo / Interview Walkthrough
    qa1, qa2 = st.columns(2)
    with qa1:
        if st.button("Load Simulated 24h Property Shift", use_container_width=True):
            with st.spinner("Generating simulated 24h telemetry, scenario frames, alerts, and investigations..."):
                new_sid = seed_simulated_day_shift(db=db, auto_investigate=True)
                st.session_state["selected_session_id"] = new_sid
                st.success(f"Created simulated shift session: {new_sid}")
                st.rerun()
    with qa2:
        if st.button("Run Real AI Pipeline on Sample Patrol Video", use_container_width=True):
            with st.spinner("Creating synthetic patrol video and running OpenCV + YOLOv8n + BLIP..."):
                vid = VideoProcessor.create_synthetic_patrol_video()
                va = get_vision_analyzer()
                res = process_video_session(
                    video_path=vid,
                    db=db,
                    session_name="Sample Patrol Video (Live AI)",
                    sample_interval_sec=2.0,
                    max_frames=6,
                    run_vlm=True,
                    vision_analyzer=va,
                )
                st.session_state["selected_session_id"] = res["session_id"]
                st.success(
                    f"Processed {res['frames_indexed']} frames ({', '.join(res['processing_modes'])})"
                )
                st.rerun()

    st.divider()

    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Events by Property Zone")
        if events:
            df_ev = pd.DataFrame(events)
            zone_counts = df_ev.groupby("location", as_index=False).size().rename(columns={"size": "count"})
            fig = px.bar(
                zone_counts,
                x="location",
                y="count",
                color="location",
                title="Observations per Monitoring Zone",
            )
            st.plotly_chart(style_plotly_dark(fig), use_container_width=True)
        else:
            st.info("No events recorded in the selected scope.")

    with col_right:
        st.subheader("Alert Severity Distribution")
        if alerts:
            df_al = pd.DataFrame(alerts)
            sev_counts = df_al.groupby("severity", as_index=False).size().rename(columns={"size": "count"})
            color_map = {"High": "#ef4444", "Medium": "#f59e0b", "Low": "#10b981"}
            fig2 = px.pie(
                sev_counts,
                names="severity",
                values="count",
                color="severity",
                color_discrete_map=color_map,
                hole=0.45,
                title="Triggered Alerts by Severity",
            )
            st.plotly_chart(style_plotly_dark(fig2), use_container_width=True)
        else:
            st.info("No security alerts triggered in the selected scope.")

    st.subheader("Recent Security Alerts")
    if alerts:
        df_recent = pd.DataFrame(alerts)[
            ["alert_id", "severity", "alert_type", "location", "timestamp", "frame_id", "status"]
        ].head(6)
        st.dataframe(df_recent, use_container_width=True, hide_index=True)
    else:
        st.caption("No alerts to display.")
