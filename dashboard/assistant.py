"""
Page 8: AI Security Assistant ("Ask Your Drone History") for SkySentinel AI.
"""

from __future__ import annotations

import uuid
from typing import Optional

import streamlit as st

from dashboard.ui_helpers import safe_image_path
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
    st.title("AI Security Assistant — Ask Your Drone History")
    st.caption(
        "Natural-language security analyst powered by LangChain tools and SQLite retrieval. "
        "All answers are strictly grounded in recorded frames, events, and alerts."
    )

    if "assistant_conv_id" not in st.session_state:
        st.session_state["assistant_conv_id"] = f"CONV-{uuid.uuid4().hex[:8]}"
    if "assistant_messages" not in st.session_state:
        st.session_state["assistant_messages"] = []

    agent = SecurityAnalystAgent(db=db)
    st.caption(f"Agent Reasoning Mode: `{agent.active_mode}` | Conversation ID: `{st.session_state['assistant_conv_id']}`")

    st.markdown("**Quick Sample Questions:**")
    qcols = st.columns(4)
    triggered_sample: Optional[str] = None
    for idx, q in enumerate(SAMPLE_QUESTIONS):
        with qcols[idx % 4]:
            if st.button(q, key=f"sample_q_{idx}", use_container_width=True):
                triggered_sample = q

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
        if st.button("Clear Conversation"):
            st.session_state["assistant_messages"] = []
            st.session_state["assistant_conv_id"] = f"CONV-{uuid.uuid4().hex[:8]}"
            st.rerun()
