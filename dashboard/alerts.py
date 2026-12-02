"""
Page 4: Security Alerts & Configurable Rules for SkySentinel AI.
"""

from __future__ import annotations

import html
import json
from typing import Optional

import streamlit as st

from config import DEFAULT_ALERT_RULES
from dashboard.ui_helpers import (
    render_kpi_card,
    render_page_header,
    render_section_header,
    safe_image_path,
    severity_badge_html,
)
from database.db_manager import DBManager
from modules.security_agent import SecurityAnalystAgent


def render(db: DBManager, session_id: Optional[str]) -> None:
    alerts = db.get_alerts(session_id=session_id)
    high_cnt = sum(1 for a in alerts if a["severity"] == "High")
    med_cnt = sum(1 for a in alerts if a["severity"] == "Medium")
    inv_cnt = sum(1 for a in alerts if a.get("status") == "investigated")

    badges = [("6 ACTIVE RULES", "sim")]
    if high_cnt:
        badges.append((f"{high_cnt} HIGH", "high"))

    render_page_header(
        title="Security Alerts",
        subtitle="Evidence-backed policy violations with configurable thresholds and 1-click AI investigation.",
        eyebrow="ALERT ENGINE // POLICY ENFORCEMENT",
        badges=badges,
    )

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Total Alerts", len(alerts), "In active scope", accent="cyan", icon="🚨")
    with k2:
        render_kpi_card("High Severity", high_cnt, "Immediate attention", accent="rose", icon="🔴")
    with k3:
        render_kpi_card("Medium Severity", med_cnt, "Review recommended", accent="amber", icon="🟠")
    with k4:
        render_kpi_card("Investigated", inv_cnt, "Agent reports saved", accent="emerald", icon="✅")

    with st.expander("Configured Security Rules Matrix (6 Active Rules)", expanded=False):
        st.markdown(
            f"""
            | Rule ID | Condition | Severity | Threshold |
            | :--- | :--- | :--- | :--- |
            | `R1_MIDNIGHT_MAIN_GATE_PERSON` | Person near Main Gate during midnight | **High** | `{DEFAULT_ALERT_RULES.midnight_start_hour:02d}:00–{DEFAULT_ALERT_RULES.midnight_end_hour:02d}:00` |
            | `R2_RESTRICTED_AREA_LOITERING` | Person dwell in restricted area/window | **High** | `>= {DEFAULT_ALERT_RULES.loitering_duration_sec}s` |
            | `R3_RESTRICTED_ZONE_VEHICLE` | Vehicle in restricted location | **High** | `{", ".join(DEFAULT_ALERT_RULES.restricted_vehicle_zones)}` |
            | `R4_REPEATED_VEHICLE_APPEARANCE` | Visually matching vehicle re-observed | **Medium** | `>= {DEFAULT_ALERT_RULES.repeated_vehicle_threshold} observations` |
            | `R5_UNUSUAL_HOURS_ACTIVITY` | Activity during zone after-hours | **Medium/High** | Zone policy hours |
            | `R6_ABNORMAL_TELEMETRY` | Altitude, battery, or camera fault | **Medium/High** | `{DEFAULT_ALERT_RULES.min_patrol_altitude_m}–{DEFAULT_ALERT_RULES.max_patrol_altitude_m}m`, `>={DEFAULT_ALERT_RULES.min_battery_pct}%` |
            """
        )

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
    render_section_header("Incident Queue", f"Showing {len(filtered)} of {len(alerts)} alerts")

    for al in filtered:
        sev = al["severity"] if al["severity"] in ("High", "Medium", "Low") else "Low"
        with st.container():
            st.markdown(
                f"""
                <div class="sky-alert-card sky-alert-{sev}">
                    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;">
                        <div style="display:flex;align-items:center;gap:0.5rem;flex-wrap:wrap;">
                            {severity_badge_html(sev)}
                            <strong style="font-size:1.05rem;color:#f8fafc;">{html.escape(al['alert_type'])}</strong>
                            <code style="color:#64748b;font-size:0.78rem;">{html.escape(al['alert_id'])} · {html.escape(al['rule_id'])}</code>
                        </div>
                        <span style="color:#94a3b8;font-size:0.83rem;">
                            🕒 {html.escape(al['timestamp'])} &nbsp;·&nbsp; 📍 <b>{html.escape(al['location'])}</b> &nbsp;·&nbsp;
                            Status: <code>{html.escape(al.get('status', 'open'))}</code>
                        </span>
                    </div>
                    <div style="margin-top:0.65rem;color:#e2e8f0;font-size:0.90rem;line-height:1.45;">
                        <b>Reason:</b> {html.escape(al['reason'])}
                    </div>
                    <div style="margin-top:0.4rem;color:#93c5fd;font-size:0.88rem;line-height:1.45;">
                        <b>Recommended Action:</b> {html.escape(al['recommended_action'])}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            col_ev, col_act = st.columns([2.2, 1])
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
                        with st.expander("Inspect Telemetry Evidence Payload"):
                            st.json(ev)
                    except Exception:
                        pass

            with col_act:
                if st.button(f"🔍 Investigate {al['alert_id']}", key=f"inv_btn_{al['alert_id']}", type="primary", use_container_width=True):
                    agent = SecurityAnalystAgent(db=db)
                    inv = agent.investigate_alert(alert_id=al["alert_id"], persist=True)
                    st.session_state["selected_alert_id"] = al["alert_id"]
                    st.success(f"Saved {inv['investigation_id']}. Open Investigation Center to review.")
