"""
Page 7: Contextual Security Investigation Center for SkySentinel AI.
"""

from __future__ import annotations

import json
from typing import Optional

import streamlit as st

from dashboard.ui_helpers import safe_image_path, severity_badge_html
from database.db_manager import DBManager
from modules.security_agent import SecurityAnalystAgent


def render(db: DBManager, session_id: Optional[str]) -> None:
    st.title("Investigation Center")
    st.caption(
        "Signature LangChain workflow: retrieves alert, triggering frame, nearby frames, "
        "location history, and telemetry — separating Confirmed Observations from Possible Interpretations."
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

    col_sel, col_btn = st.columns([3, 1])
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
        run_clicked = st.button("Run Contextual Investigation", type="primary", use_container_width=True)

    agent = SecurityAnalystAgent(db=db)
    existing_invs = db.get_investigations(alert_id=chosen_id)

    if run_clicked:
        with st.spinner("Retrieving alert context, nearby frames, history, and telemetry..."):
            inv = agent.investigate_alert(alert_id=chosen_id, nearby_window=2, persist=True)
            st.session_state["last_investigation"] = inv
            existing_invs = db.get_investigations(alert_id=chosen_id)
            st.success(f"Investigation completed ({inv['investigation_id']}) using `{inv['agent_mode']}`.")

    if not existing_invs:
        st.warning("No investigation saved yet for this alert. Click 'Run Contextual Investigation' above.")
        return

    latest_inv = existing_invs[0]
    alert = db.get_alert_by_id(chosen_id)

    if alert:
        st.markdown(
            f"{severity_badge_html(alert['severity'])} "
            f"**{alert['alert_type']}** (`{alert['alert_id']}`) · `{alert['timestamp']}` · **{alert['location']}**",
            unsafe_allow_html=True,
        )

    st.subheader("1. Confirmed Observations (Database & Telemetry Verified)")
    st.markdown(
        f'<div class="obs-box">{latest_inv["confirmed_observations"].replace(chr(10), "<br>")}</div>',
        unsafe_allow_html=True,
    )

    st.subheader("2. Possible Interpretations (Analytical Hypotheses)")
    st.markdown(
        f'<div class="interp-box">{latest_inv["possible_interpretations"].replace(chr(10), "<br>")}</div>',
        unsafe_allow_html=True,
    )

    st.subheader("3. Recommended Action")
    st.info(latest_inv["recommended_action"])

    st.subheader("4. Associated Telemetry & Evidence Frames")
    st.caption(latest_inv["telemetry_summary"])

    ctx_bundle = agent.context_manager.build_alert_context(chosen_id, nearby_window=2)
    frames_to_show = ctx_bundle.nearby_frames if ctx_bundle and ctx_bundle.nearby_frames else db.get_frames_for_alert(chosen_id)
    if frames_to_show:
        fcols = st.columns(min(4, len(frames_to_show)))
        for idx, frm in enumerate(frames_to_show[:4]):
            with fcols[idx]:
                img = safe_image_path(frm.get("annotated_path")) or safe_image_path(frm.get("image_path"))
                if img:
                    st.image(img, use_container_width=True)
                st.markdown(f"**{frm['frame_id']}**")
                st.caption(f"{frm['timestamp']}\n{frm.get('vlm_caption', '')}")
    else:
        st.caption("No visual frames attached (telemetry-only alert).")

    with st.expander("Evaluated Rule Metadata (JSON)"):
        try:
            st.json(json.loads(latest_inv.get("rules_evaluated_json") or "[]"))
        except Exception:
            st.write(latest_inv.get("rules_evaluated_json"))
