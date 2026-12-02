"""
Page 8: AI Security Assistant ("Ask Your Drone History") for SkySentinel AI.
"""

from __future__ import annotations

import uuid
from typing import Optional

import streamlit as st

from dashboard.ui_helpers import (
    render_page_header,
    render_section_header,
    safe_image_path,
)
from database.db_manager import DBManager
from modules.security_agent import SecurityAnalystAgent

SAMPLE_QUESTIONS = [
    "How many vehicles appeared today?",
    "How many times was the blue truck detected?",
    "What happened near the main gate?",
    "Show all truck-related frames.",
    "Was anyone detected after midnight?",
    "What was the highest-priority alert?",
    "Why was the last alert generated?",
    "Which frames were those?",
]


def render(db: DBManager, session_id: Optional[str]) -> None:
    if "assistant_conv_id" not in st.session_state:
        st.session_state["assistant_conv_id"] = f"CONV-{uuid.uuid4().hex[:8]}"
    if "assistant_messages" not in st.session_state:
        st.session_state["assistant_messages"] = []

    agent = SecurityAnalystAgent(db=db)

    render_page_header(
        title="AI Security Assistant",
        subtitle="Ask Your Drone History — Multi-turn natural-language retrieval strictly grounded in SQLite records.",
        eyebrow="CONVERSATIONAL ANALYST // AGENT MEMORY",
        badges=[(f"MODE: {agent.active_mode.upper()}", "ok"), ("ZERO HALLUCINATION", "sim")],
    )

    render_section_header(
        "Quick Sample Prompts",
        f"Conversation ID: {st.session_state['assistant_conv_id']}",
    )
    qcols = st.columns(4)
    triggered_sample: Optional[str] = None
    for idx, q in enumerate(SAMPLE_QUESTIONS):
        with qcols[idx % 4]:
            if st.button(q, key=f"sample_q_{idx}", use_container_width=True):
                triggered_sample = q

    st.write("")
    if not st.session_state["assistant_messages"]:
        st.markdown(
            """
            <div class="sky-card" style="text-align:center;padding:1.4rem;">
                <div style="font-size:1.05rem;font-weight:600;color:#e2e8f0;">
                    Ask any question about detections, vehicles, zones, timestamps, or alerts
                </div>
                <div style="font-size:0.84rem;color:#94a3b8;margin-top:0.3rem;">
                    Try clicking a sample prompt above, then follow up with <code>"Which frames were those?"</code>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    for msg in st.session_state["assistant_messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                cited = msg.get("cited_frames") or []
                if cited:
                    with st.expander(f"Inspect Cited Frames ({len(cited)})"):
                        fcols = st.columns(min(3, len(cited)))
                        for i, fid in enumerate(cited[:6]):
                            frm = db.get_frame_by_id(fid)
                            if frm:
                                with fcols[i % 3]:
                                    img = safe_image_path(frm.get("annotated_path")) or safe_image_path(frm.get("image_path"))
                                    if img:
                                        st.image(img, caption=f"{fid} @ {frm['timestamp']}", use_container_width=True)
                if msg.get("sql_executed"):
                    with st.expander("Executed SQL / Tool Query"):
                        st.code(msg["sql_executed"], language="sql")

    user_input = st.chat_input("Ask a question about drone history, vehicles, alerts, or follow up...")
    final_q = triggered_sample or user_input

    if final_q:
        st.session_state["assistant_messages"].append({"role": "user", "content": final_q})
        resp = agent.answer_question(
            question=final_q,
            conversation_id=st.session_state["assistant_conv_id"],
            session_id=session_id,
        )
        st.session_state["assistant_messages"].append(
            {
                "role": "assistant",
                "content": resp.answer,
                "cited_frames": resp.cited_frames,
                "sql_executed": resp.sql_executed,
            }
        )
        st.rerun()

    if st.session_state["assistant_messages"]:
        if st.button("🗑️ Clear Conversation"):
            st.session_state["assistant_messages"] = []
            st.session_state["assistant_conv_id"] = f"CONV-{uuid.uuid4().hex[:8]}"
            st.rerun()
