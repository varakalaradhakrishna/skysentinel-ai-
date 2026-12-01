"""
Page 6: Interactive SQLite Frame Explorer for SkySentinel AI.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd
import streamlit as st

from config import MONITORING_ZONES, SUPPORTED_OBJECT_CATEGORIES
from dashboard.ui_helpers import safe_image_path
from database.db_manager import DBManager


def render(db: DBManager, session_id: Optional[str]) -> None:
    st.title("Frame Explorer")
    st.caption("Search, filter, and inspect every frame indexed in SQLite with bounding boxes and VLM captions.")

    c1, c2, c3, c4 = st.columns([1.4, 1, 1, 1])
    with c1:
        search_text = st.text_input("Search Caption / Description / Frame ID", placeholder="e.g., blue pickup, Main Gate, FRM-")
    with c2:
        cat_filter = st.selectbox("Object Category", ["All", *SUPPORTED_OBJECT_CATEGORIES])
    with c3:
        loc_filter = st.selectbox("Zone Filter", ["All", *MONITORING_ZONES.keys()])
    with c4:
        show_annotated = st.checkbox("Show Bounding Boxes", value=True)

    t1, t2 = st.columns(2)
    with t1:
        start_ts = st.text_input("Start Timestamp (ISO, optional)", placeholder="2026-12-01T00:00:00")
    with t2:
        end_ts = st.text_input("End Timestamp (ISO, optional)", placeholder="2026-12-01T23:59:59")

    frames = db.search_frames(
        session_id=session_id,
        object_category=cat_filter,
        location=loc_filter,
        search_text=search_text or None,
        start_ts=start_ts.strip() or None,
        end_ts=end_ts.strip() or None,
        limit=60,
    )

    st.caption(f"Matched **{len(frames)}** indexed frame(s).")
    if not frames:
        st.info("No frames match the current filters.")
        return

    for frm in frames:
        with st.container():
            col_img, col_meta = st.columns([1.1, 1.6])
            with col_img:
                img_path = (
                    safe_image_path(frm.get("annotated_path")) if show_annotated else None
                ) or safe_image_path(frm.get("image_path"))
                if img_path:
                    st.image(img_path, use_container_width=True)
                else:
                    st.warning(f"Image missing on disk: {frm.get('image_path')}")

            with col_meta:
                st.markdown(f"### `{frm['frame_id']}`")
                st.write(
                    f"**Timestamp:** `{frm['timestamp']}` | "
                    f"**Zone:** {frm.get('location', 'Unknown')} | "
                    f"**Mode:** `{frm.get('processing_mode')}`"
                )
                st.write(f"**VLM Caption:** {frm.get('vlm_caption') or 'N/A'}")
                dets = frm.get("detections", [])
                if dets:
                    det_df = pd.DataFrame(dets)[["object_category", "description", "confidence", "color_hint"]]
                    st.dataframe(det_df, use_container_width=True, hide_index=True)
                else:
                    st.caption("No supported objects detected in this frame.")
            st.divider()
