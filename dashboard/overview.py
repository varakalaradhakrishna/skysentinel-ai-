"""
Page 1: Command Center (Overview) for SkySentinel AI.
"""

from __future__ import annotations

import html
from typing import Optional

import pandas as pd
import plotly.express as px
import streamlit as st

from config import PROPERTY_NAME
from dashboard.ui_helpers import (
    get_vision_analyzer,
    render_kpi_card,
    render_page_header,
    render_section_header,
    style_plotly_dark,
)
from database.db_manager import DBManager
from modules.pipeline import process_video_session, seed_simulated_day_shift
from modules.video_processor import VideoProcessor
from modules.vision_analyzer import VisionAnalyzer


def render(db: DBManager, session_id: Optional[str]) -> None:
    frames = db.search_frames(session_id=session_id, limit=5000)
    events = db.get_events(session_id=session_id)
    alerts = db.get_alerts(session_id=session_id)
    telemetry = db.get_telemetry(session_id=session_id)

    high_alerts = sum(1 for a in alerts if a["severity"] == "High")
    anom_tel = sum(1 for t in telemetry if t.get("is_anomalous"))

    badges = [("SIMULATED TELEMETRY", "sim"), ("SQLITE INDEXED", "ok")]
    if high_alerts > 0:
        badges.append((f"{high_alerts} HIGH ALERT{'S' if high_alerts != 1 else ''}", "high"))

    render_page_header(
        title="Command Center",
        subtitle=f"Property Perimeter Intelligence — {PROPERTY_NAME}",
        eyebrow="SKYSENTINEL AI // EXECUTIVE OPERATIONS",
        badges=badges,
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Indexed Frames", len(frames), "SQLite SHA-256 deduplicated", accent="cyan", icon="🖼️")
    with c2:
        render_kpi_card("Logged Events", len(events), "Objects + telemetry context", accent="blue", icon="📡")
    with c3:
        render_kpi_card(
            "Security Alerts",
            len(alerts),
            f"{high_alerts} High severity active",
            accent="rose" if high_alerts else "emerald",
            icon="🚨",
        )
    with c4:
        render_kpi_card(
            "Telemetry Points",
            len(telemetry),
            f"{anom_tel} anomaly detected [SIM]",
            accent="amber" if anom_tel else "emerald",
            icon="🛰️",
        )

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
        <div class="sky-summary-banner">
            <div class="sky-kpi-label" style="color:#22d3ee;margin-bottom:0.25rem;">
                AI Session Intelligence Summary
            </div>
            <div style="font-size:1.01rem;font-weight:500;color:#f8fafc;line-height:1.45;">
                {html.escape(summary_text)}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Quick Actions for Demo / Interview Walkthrough
    qa1, qa2 = st.columns(2)
    with qa1:
        if st.button("🛰️ Load Simulated 24h Property Shift", use_container_width=True):
            with st.spinner("Generating simulated 24h telemetry, scenario frames, alerts, and investigations..."):
                new_sid = seed_simulated_day_shift(db=db, auto_investigate=True)
                st.session_state["selected_session_id"] = new_sid
                st.success(f"Created simulated shift session: {new_sid}")
                st.rerun()
    with qa2:
        if st.button("🎥 Run Real AI Pipeline on Sample Patrol Video", type="primary", use_container_width=True):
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

    render_section_header("Operational Analytics", "Zone activity distribution and alert posture")

    col_left, col_right = st.columns(2)

    with col_left:
        if events:
            df_ev = pd.DataFrame(events)
            zone_counts = (
                df_ev.groupby("location", as_index=False)
                .size()
                .rename(columns={"size": "count"})
                .sort_values("count", ascending=False)
            )
            fig = px.bar(
                zone_counts,
                x="location",
                y="count",
                color="location",
                color_discrete_sequence=["#22d3ee", "#3b82f6", "#a78bfa", "#10b981"],
                title="Observations per Monitoring Zone",
            )
            fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="Observations")
            st.plotly_chart(style_plotly_dark(fig, height=340), use_container_width=True)
        else:
            st.info("No events recorded in the selected scope.")

    with col_right:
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
                hole=0.58,
                title="Triggered Alerts by Severity",
            )
            fig2.update_traces(textposition="inside", textinfo="value+percent")
            fig2.add_annotation(
                text=f"<b>{len(alerts)}</b><br><span style='font-size:11px;color:#94a3b8'>Alerts</span>",
                showarrow=False,
                font=dict(size=18, color="#f8fafc"),
            )
            st.plotly_chart(style_plotly_dark(fig2, height=340), use_container_width=True)
        else:
            st.info("No security alerts triggered in the selected scope.")

    render_section_header("Recent Security Alerts", "Prioritized by severity and latest timestamp")
    if alerts:
        df_recent = pd.DataFrame(alerts)[
            ["alert_id", "severity", "alert_type", "location", "timestamp", "frame_id", "status"]
        ].head(8)
        st.dataframe(
            df_recent,
            use_container_width=True,
            hide_index=True,
            column_config={
                "alert_id": "Alert ID",
                "severity": "Severity",
                "alert_type": "Incident Type",
                "location": "Zone",
                "timestamp": "Timestamp",
                "frame_id": "Trigger Frame",
                "status": "Status",
            },
        )
    else:
        st.caption("No alerts to display.")
