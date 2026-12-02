"""
Page 5: Event History & Repeated Appearance Tracking for SkySentinel AI.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.ui_helpers import (
    render_page_header,
    render_section_header,
    style_plotly_dark,
)
from database.db_manager import DBManager


def render(db: DBManager, session_id: Optional[str]) -> None:
    render_page_header(
        title="Event History",
        subtitle="Chronological object observations, telemetry-aligned zones, and repeated appearance tracking.",
        eyebrow="EVENT INTELLIGENCE // TEMPORAL LOG",
        badges=[("ATTRIBUTE MATCHING", "sim")],
    )

    events = db.get_events(session_id=session_id)
    if not events:
        st.info("No events logged for the selected session.")
        return

    df = pd.DataFrame(events)

    c1, c2, c3 = st.columns(3)
    with c1:
        cat_opts = ["All"] + sorted(df["object_category"].dropna().unique().tolist())
        cat = st.selectbox("Object Category", cat_opts)
    with c2:
        loc_opts = ["All"] + sorted(df["location"].dropna().unique().tolist())
        loc = st.selectbox("Monitoring Zone", loc_opts)
    with c3:
        type_opts = ["All"] + sorted(df["event_type"].dropna().unique().tolist())
        ev_type = st.selectbox("Event Type", type_opts)

    filtered = df.copy()
    if cat != "All":
        filtered = filtered[filtered["object_category"] == cat]
    if loc != "All":
        filtered = filtered[filtered["location"] == loc]
    if ev_type != "All":
        filtered = filtered[filtered["event_type"] == ev_type]

    render_section_header("Event Timeline", f"{len(filtered)} matching observation(s)")
    if not filtered.empty:
        fig = px.scatter(
            filtered,
            x="timestamp",
            y="location",
            color="object_category",
            size="confidence",
            color_discrete_sequence=["#22d3ee", "#f59e0b", "#ef4444", "#10b981", "#a78bfa"],
            hover_data=["event_id", "frame_id", "object_description", "event_type"],
            title="Chronological Property Observations by Zone",
        )
        fig.update_xaxes(title="Timestamp")
        fig.update_yaxes(title="Property Zone")
        st.plotly_chart(style_plotly_dark(fig, height=340), use_container_width=True)

    render_section_header("Logged Event Records")
    cols = [
        "event_id",
        "timestamp",
        "frame_id",
        "object_category",
        "object_description",
        "location",
        "confidence",
        "event_type",
        "appearance_count",
    ]
    st.dataframe(filtered[cols], use_container_width=True, hide_index=True)

    render_section_header(
        "Repeated Appearance Observations",
        "Matching visual attributes across timestamps (does not claim physical re-ID)",
    )
    repeated = db.get_repeated_appearances(min_count=2, session_id=session_id)
    if repeated:
        st.dataframe(pd.DataFrame(repeated), use_container_width=True, hide_index=True)
    else:
        st.info("No repeated object appearances (>= 2 observations) in this scope.")
