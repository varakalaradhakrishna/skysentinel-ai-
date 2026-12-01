"""
Page 4: Security Alerts & Configurable Rules for SkySentinel AI.
"""

from __future__ import annotations

import json
from typing import Optional

import streamlit as st

from config import DEFAULT_ALERT_RULES
from dashboard.ui_helpers import safe_image_path, severity_badge_html
from database.db_manager import DBManager
from modules.security_agent import SecurityAnalystAgent


def render(db: DBManager, session_id: Optional[str]) -> None:
    st.title("Security Alerts")

    with st.expander("Configured Security Rules (6 Active Rules)", expanded=False):
        st.markdown(
            f"""
            1. **R1 — Midnight Main Gate Person (`High`)**: Person near Main Gate between `{DEFAULT_ALERT_RULES.midnight_start_hour:02d}:00` and `{DEFAULT_ALERT_RULES.midnight_end_hour:02d}:00`.
            2. **R2 — Restricted Area Loitering (`High`)**: Person remaining in a restricted area/window longer than `{DEFAULT_ALERT_RULES.loitering_duration_sec}s`.
            3. **R3 — Vehicle in Restricted Zone (`High`)**: Any vehicle in `{", ".join(DEFAULT_ALERT_RULES.restricted_vehicle_zones)}`.
            4. **R4 — Repeated Vehicle Appearance (`Medium`)**: Visually matching vehicle observed `>= {DEFAULT_ALERT_RULES.repeated_vehicle_threshold}` times.
            5. **R5 — Unusual Hours Activity (`Medium/High`)**: Activity during zone-specific after-hours window.
            6. **R6 — Abnormal Drone Telemetry (`Medium/High`)**: Altitude `< {DEFAULT_ALERT_RULES.min_patrol_altitude_m}m` / `> {DEFAULT_ALERT_RULES.max_patrol_altitude_m}m`, battery `< {DEFAULT_ALERT_RULES.min_battery_pct}%`, or degraded/offline camera.
            """
        )

    alerts = db.get_alerts(session_id=session_id)
    if not alerts:
        st.success("No security alerts triggered for the selected session.")
        return

    f1, f2 = st.columns(2)
    with f1:
        sev_filter = st.multiselect("Filter by Severity", ["High", "Medium", "Low"], default=["High", "Medium", "Low"])
    with f2:
        status_filter = st.multiselect("Filter by Status", ["open", "investigated", "resolved"], default=["open", "investigated", "resolved"])

    filtered = [
        a for a in alerts if a["severity"] in sev_filter and a.get("status", "open") in status_filter
    ]
    st.caption(f"Showing {len(filtered)} of {len(alerts)} alerts")

    for al in filtered:
        with st.container():
            st.markdown(
                f"""
                <div class="sky-card">
                    <div style="display:flex;justify-content:space-between;align-items:center;">
                        <div>
                            {severity_badge_html(al['severity'])}
                            <strong style="font-size:1.05rem;margin-left:0.5rem;">{al['alert_type']}</strong>
                            <span style="color:#64748b;margin-left:0.5rem;">({al['alert_id']} · {al['rule_id']})</span>
                        </div>
                        <span style="color:#94a3b8;font-size:0.85rem;">{al['timestamp']} · {al['location']}</span>
                    </div>
                    <p style="margin-top:0.65rem;color:#e2e8f0;"><b>Reason:</b> {al['reason']}</p>
                    <p style="color:#93c5fd;"><b>Recommended Action:</b> {al['recommended_action']}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            col_ev, col_act = st.columns([2, 1])
            with col_ev:
                frames = db.get_frames_for_alert(al["alert_id"])
                if frames:
                    fcols = st.columns(min(3, len(frames)))
                    for idx, frm in enumerate(frames[:3]):
                        with fcols[idx]:
                            img = safe_image_path(frm.get("annotated_path")) or safe_image_path(frm.get("image_path"))
                            if img:
                                st.image(img, caption=f"{frm['frame_id']} ({frm['timestamp']})", use_container_width=True)
                else:
                    try:
                        ev = json.loads(al.get("evidence_json") or "[]")
                        st.json(ev)
                    except Exception:
                        pass

            with col_act:
                if st.button(f"Investigate {al['alert_id']}", key=f"inv_btn_{al['alert_id']}", use_container_width=True):
                    agent = SecurityAnalystAgent(db=db)
                    inv = agent.investigate_alert(alert_id=al["alert_id"], persist=True)
                    st.session_state["selected_alert_id"] = al["alert_id"]
                    st.success(f"Saved investigation {inv['investigation_id']}. Open Investigation Center to inspect.")
