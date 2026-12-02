"""
Page 7: Contextual Security Investigation Center for SkySentinel AI.
"""

from __future__ import annotations

import html
import json
from typing import Optional

import streamlit as st

from dashboard.ui_helpers import (
    render_page_header,
    render_section_header,
    safe_image_path,
    severity_badge_html,
)
from database.db_manager import DBManager
from modules.security_agent import SecurityAnalystAgent


def render(db: DBManager, session_id: Optional[str]) -> None:
    render_page_header(
        title="Investigation Center",
        subtitle="9-step LangChain contextual analyst linking frames, history & telemetry — separating facts from hypotheses.",
        eyebrow="SIGNATURE FEATURE // LANGCHAIN INVESTIGATION",
        badges=[("CONFIRMED VS POSSIBLE", "ok"), ("MULTI-FRAME CONTEXT", "sim")],
    )

    alerts = db.get_alerts(session_id=session_id)
    if not alerts:
        st.info("No security alerts available to investigate in the selected scope.")
        return

    alert_labels = {
        a["alert_id"]: f"[{a['severity']}] {a['alert_type']} — {a['location']} ({a['timestamp']})"
        for a in alerts
    }
    default_id = st.session_state.get("selected_alert_id")
    ids = list(alert_labels.keys())
    default_idx = ids.index(default_id) if default_id in ids else 0

    col_sel, col_btn = st.columns([3.1, 1.1])
    with col_sel:
        chosen_id = st.selectbox(
            "Select Alert to Investigate",
            ids,
            index=default_idx,
            format_func=lambda x: alert_labels[x],
        )
    with col_btn:
        st.write("")
        st.write("")
        run_clicked = st.button("🔍 Run Contextual Investigation", type="primary", use_container_width=True)

    agent = SecurityAnalystAgent(db=db)
    existing_invs = db.get_investigations(alert_id=chosen_id)

    if run_clicked:
        with st.spinner("Retrieving alert context, nearby frames, zone history, and telemetry..."):
            inv = agent.investigate_alert(alert_id=chosen_id, nearby_window=2, persist=True)
            st.session_state["last_investigation"] = inv
            existing_invs = db.get_investigations(alert_id=chosen_id)
            st.success(f"Investigation completed ({inv['investigation_id']}) via `{inv['agent_mode']}`.")

    if not existing_invs:
        st.warning("No investigation saved yet for this alert. Click 'Run Contextual Investigation' above.")
        return

    latest_inv = existing_invs[0]
    alert = db.get_alert_by_id(chosen_id)

    if alert:
        st.markdown(
            f"""
            <div class="sky-card" style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;">
                <div>
                    {severity_badge_html(alert['severity'])}
                    <strong style="font-size:1.08rem;margin-left:0.5rem;color:#f8fafc;">{html.escape(alert['alert_type'])}</strong>
                    <code style="color:#64748b;margin-left:0.4rem;">{html.escape(alert['alert_id'])}</code>
                </div>
                <div style="color:#94a3b8;font-size:0.84rem;">
                    🕒 <code>{html.escape(alert['timestamp'])}</code> &nbsp;·&nbsp; 📍 <b>{html.escape(alert['location'])}</b> &nbsp;·&nbsp;
                    Investigation: <code>{html.escape(latest_inv['investigation_id'])}</code>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    c_obs, c_int = st.columns(2, gap="medium")
    with c_obs:
        render_section_header("1. Confirmed Observations", "Database & telemetry verified facts")
        obs_html = html.escape(latest_inv["confirmed_observations"]).replace("\n", "<br>")
        st.markdown(f'<div class="obs-box">{obs_html}</div>', unsafe_allow_html=True)

    with c_int:
        render_section_header("2. Possible Interpretations", "Analytical hypotheses (unconfirmed)")
        int_html = html.escape(latest_inv["possible_interpretations"]).replace("\n", "<br>")
        st.markdown(f'<div class="interp-box">{int_html}</div>', unsafe_allow_html=True)

    render_section_header("3. Recommended Operator Action")
    st.info(latest_inv["recommended_action"])

    render_section_header("4. Associated Telemetry & Temporal Frame Strip", latest_inv["telemetry_summary"])
    ctx_bundle = agent.context_manager.build_alert_context(chosen_id, nearby_window=2)
    frames_to_show = ctx_bundle.nearby_frames if ctx_bundle and ctx_bundle.nearby_frames else db.get_frames_for_alert(chosen_id)
    if frames_to_show:
        fcols = st.columns(min(4, len(frames_to_show)))
        for idx, frm in enumerate(frames_to_show[:4]):
            with fcols[idx]:
                img = safe_image_path(frm.get("annotated_path")) or safe_image_path(frm.get("image_path"))
                if img:
                    st.image(img, use_container_width=True)
                st.markdown(
                    f"""
                    <div class="sky-frame-meta">
                        <code style="color:#67e8f9;font-size:0.78rem;">{html.escape(frm['frame_id'])}</code>
                        <div style="font-size:0.72rem;color:#64748b;">{html.escape(frm['timestamp'])}</div>
                        <div style="font-size:0.78rem;color:#cbd5e1;margin-top:0.2rem;">{html.escape(frm.get('vlm_caption', ''))}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
    else:
        st.caption("No visual frames attached (telemetry-only alert).")

    with st.expander("Evaluated Rule & Threshold Audit (JSON)"):
        try:
            st.json(json.loads(latest_inv.get("rules_evaluated_json") or "[]"))
        except Exception:
            st.write(latest_inv.get("rules_evaluated_json"))
