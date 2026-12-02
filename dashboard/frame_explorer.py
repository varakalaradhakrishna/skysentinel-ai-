"""
Page 6: Interactive SQLite Frame Explorer for SkySentinel AI.
"""

from __future__ import annotations

import html
from typing import Optional

import pandas as pd
import streamlit as st

from config import MONITORING_ZONES, SUPPORTED_OBJECT_CATEGORIES
from dashboard.ui_helpers import (
    render_page_header,
    render_section_header,
    safe_image_path,
)
from database.db_manager import DBManager


def render(db: DBManager, session_id: Optional[str]) -> None:
    render_page_header(
        title="Frame Explorer",
        subtitle="Query, filter, and visually inspect every SQLite-indexed video frame with bounding boxes & captions.",
        eyebrow="CROSS-DOMAIN // SQLITE FRAME INDEX",
        badges=[("SUB-20MS SEARCH", "ok"), ("SHA-256 DEDUP", "sim")],
    )

    with st.container():
        c1, c2, c3, c4 = st.columns([1.4, 1, 1, 0.9])
        with c1:
            search_text = st.text_input("Search Caption / Description / Frame ID", placeholder="e.g., blue pickup, Main Gate, FRM-")
        with c2:
            cat_filter = st.selectbox("Object Category", ["All", *SUPPORTED_OBJECT_CATEGORIES])
        with c3:
            loc_filter = st.selectbox("Zone Filter", ["All", *MONITORING_ZONES.keys()])
        with c4:
            st.write("")
            st.write("")
            show_annotated = st.checkbox("Bounding Boxes", value=True)

        with st.expander("Optional Timestamp Range Filter", expanded=False):
            t1, t2 = st.columns(2)
            with t1:
                start_ts = st.text_input("Start Timestamp (ISO)", placeholder="2026-12-01T00:00:00")
            with t2:
                end_ts = st.text_input("End Timestamp (ISO)", placeholder="2026-12-01T23:59:59")

    frames = db.search_frames(
        session_id=session_id,
        object_category=cat_filter,
        location=loc_filter,
        search_text=search_text or None,
        start_ts=start_ts.strip() or None,
        end_ts=end_ts.strip() or None,
        limit=60,
    )

    render_section_header("Indexed Frame Results", f"{len(frames)} frame(s) matched")
    if not frames:
        st.info("No frames match the current filters.")
        return

    for frm in frames:
        with st.container():
            col_img, col_meta = st.columns([1.05, 1.65], gap="medium")
            with col_img:
                img_path = (
                    safe_image_path(frm.get("annotated_path")) if show_annotated else None
                ) or safe_image_path(frm.get("image_path"))
                if img_path:
                    st.image(img_path, use_container_width=True)
                else:
                    st.warning(f"Image missing on disk: {frm.get('image_path')}")

            with col_meta:
                caption = html.escape(frm.get("vlm_caption") or "No caption recorded")
                st.markdown(
                    f"""
                    <div class="sky-card" style="margin-bottom:0.5rem;">
                        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.4rem;">
                            <code style="font-size:0.98rem;color:#67e8f9;font-weight:700;">{html.escape(frm['frame_id'])}</code>
                            <div>
                                <span class="sim-tag">{html.escape(frm.get('location', 'Unknown'))}</span>
                                <span class="status-pill-ok" style="margin-left:0.3rem;">{html.escape(frm['processing_mode'])}</span>
                            </div>
                        </div>
                        <div style="font-size:0.80rem;color:#94a3b8;margin-top:0.35rem;">
                            🕒 <code>{html.escape(frm['timestamp'])}</code> &nbsp;|&nbsp;
                            Frame #{frm.get('frame_index', 0)}
                        </div>
                        <div style="margin-top:0.55rem;padding:0.55rem 0.75rem;background:rgba(7,11,20,0.65);
                                    border-left:3px solid #22d3ee;border-radius:6px;font-size:0.88rem;color:#f1f5f9;">
                            {caption}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                dets = frm.get("detections", [])
                if dets:
                    det_df = pd.DataFrame(dets)[["object_category", "description", "confidence", "color_hint"]]
                    st.dataframe(det_df, use_container_width=True, hide_index=True)
                else:
                    st.caption("No supported objects detected in this frame.")
            st.divider()
