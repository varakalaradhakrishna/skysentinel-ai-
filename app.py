"""
SkySentinel AI — Context-Aware Drone Security Analyst Agent
Main Streamlit Dashboard Application (9 Pages).
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

st.set_page_config(
    page_title="SkySentinel AI | Drone Security Analyst",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

from config import DRONE_ID, MODELS_DIR, YOLO_MODEL_PATH, ensure_directories
from dashboard import (
    alerts,
    assistant,
    event_history,
    frame_explorer,
    investigation,
    monitoring,
    overview,
    reports,
    video_intelligence,
)
from dashboard.ui_helpers import get_db, inject_dark_theme
from modules.pipeline import seed_simulated_day_shift

PAGES = {
    "Command Center": ("🎯", overview.render),
    "Drone Monitoring": ("🛰️", monitoring.render),
    "Video Intelligence": ("🎥", video_intelligence.render),
    "Security Alerts": ("🚨", alerts.render),
    "Event History": ("🕒", event_history.render),
    "Frame Explorer": ("🖼️", frame_explorer.render),
    "Investigation Center": ("🔍", investigation.render),
    "AI Security Assistant": ("💬", assistant.render),
    "Daily Reports": ("📊", reports.render),
}


def main() -> None:
    ensure_directories()
    inject_dark_theme()
    db = get_db()

    # Auto-seed one clearly labeled simulated shift if DB is empty on first launch
    sessions = db.list_sessions()
    if not sessions:
        seed_simulated_day_shift(db=db, auto_investigate=True)
        sessions = db.list_sessions()

    with st.sidebar:
        st.markdown(
            """
            <div style="display:flex;align-items:center;gap:0.65rem;padding:0.2rem 0 0.55rem 0;">
                <div style="width:36px;height:36px;border-radius:10px;background:linear-gradient(135deg,#06b6d4,#2563eb);
                            display:flex;align-items:center;justify-content:center;
                            box-shadow:0 4px 14px rgba(6,182,212,0.35);font-size:1.15rem;">
                    🛡️
                </div>
                <div>
                    <div style="font-size:1.08rem;font-weight:800;color:#f8fafc;letter-spacing:-0.02em;line-height:1.1;">
                        SkySentinel AI
                    </div>
                    <div style="font-size:0.70rem;color:#22d3ee;font-weight:600;letter-spacing:0.06em;text-transform:uppercase;">
                        Drone Security Analyst
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.divider()

        st.markdown(
            '<div style="font-size:0.68rem;font-weight:700;color:#64748b;letter-spacing:0.09em;'
            'text-transform:uppercase;margin-bottom:0.3rem;">Operations Workspace</div>',
            unsafe_allow_html=True,
        )
        nav_labels = list(PAGES.keys())
        page_name = st.radio(
            "Navigation",
            nav_labels,
            format_func=lambda k: f"{PAGES[k][0]}  {k}",
            label_visibility="collapsed",
        )
        st.divider()

        st.markdown(
            '<div style="font-size:0.68rem;font-weight:700;color:#64748b;letter-spacing:0.09em;'
            'text-transform:uppercase;margin-bottom:0.3rem;">Session Scope</div>',
            unsafe_allow_html=True,
        )
        session_options = {"All Monitoring Sessions": None}
        for s in sessions:
            label = f"{s['session_name']} ({s['session_id']})"
            session_options[label] = s["session_id"]

        labels = list(session_options.keys())
        default_sid = st.session_state.get("selected_session_id")
        default_idx = 0
        if default_sid:
            for i, lbl in enumerate(labels):
                if session_options[lbl] == default_sid:
                    default_idx = i
                    break

        chosen_label = st.selectbox(
            "Active Monitoring Session",
            labels,
            index=default_idx,
            label_visibility="collapsed",
        )
        active_session_id = session_options[chosen_label]
        st.session_state["selected_session_id"] = active_session_id

        st.divider()
        yolo_cached = Path(YOLO_MODEL_PATH).exists()
        blip_cached = (MODELS_DIR / "hf_cache" / "hub").exists()
        yolo_dot = "dot-green" if yolo_cached else "dot-amber"
        blip_dot = "dot-green" if blip_cached else "dot-amber"

        st.markdown(
            f"""
            <div class="sky-sidebar-status">
                <div style="font-weight:700;color:#e2e8f0;margin-bottom:0.35rem;font-size:0.74rem;
                            text-transform:uppercase;letter-spacing:0.06em;">
                    System Telemetry
                </div>
                <div><span class="dot dot-cyan"></span>Unit: <code style="color:#67e8f9;">{DRONE_ID}</code> (SIM)</div>
                <div><span class="dot {yolo_dot}"></span>YOLOv8n: {'Cached Ready' if yolo_cached else 'Lazy Download'}</div>
                <div><span class="dot {blip_dot}"></span>BLIP VLM: {'Cached Ready' if blip_cached else 'Lazy Download'}</div>
                <div><span class="dot dot-green"></span>SQLite Index: WAL Active</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    _, render_fn = PAGES[page_name]
    render_fn(db, active_session_id)


if __name__ == "__main__":
    main()
