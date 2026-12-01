"""
SkySentinel AI — Context-Aware Drone Security Analyst Agent
Main Streamlit Dashboard Application (9 Pages).
"""

from __future__ import annotations

import streamlit as st

st.set_page_config(
    page_title="SkySentinel AI | Drone Security Analyst",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

from pathlib import Path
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
    "Command Center": overview.render,
    "Drone Monitoring": monitoring.render,
    "Video Intelligence": video_intelligence.render,
    "Security Alerts": alerts.render,
    "Event History": event_history.render,
    "Frame Explorer": frame_explorer.render,
    "Investigation Center": investigation.render,
    "AI Security Assistant": assistant.render,
    "Daily Reports": reports.render,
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
        st.markdown("## 🛡️ SkySentinel AI")
        st.caption("Context-Aware Drone Security Analyst")
        st.divider()

        page_name = st.radio("Navigation", list(PAGES.keys()), label_visibility="collapsed")
        st.divider()

        session_options = {"All Sessions": None}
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

        chosen_label = st.selectbox("Active Monitoring Session", labels, index=default_idx)
        active_session_id = session_options[chosen_label]
        st.session_state["selected_session_id"] = active_session_id

        st.divider()
        yolo_cached = Path(YOLO_MODEL_PATH).exists()
        blip_cached = (MODELS_DIR / "hf_cache" / "hub").exists()
        st.caption(f"**Unit:** `{DRONE_ID}` (SIMULATED)")
        st.caption(
            f"**Vision Weights:** YOLOv8n {'Cached' if yolo_cached else 'Lazy/Fallback'} | "
            f"BLIP {'Cached' if blip_cached else 'Lazy/Fallback'}"
        )

    PAGES[page_name](db, active_session_id)


if __name__ == "__main__":
    main()
