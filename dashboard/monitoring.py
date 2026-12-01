"""
Page 2: Drone Monitoring (Simulated Telemetry & Zone Patrol Map) for SkySentinel AI.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config import DOCK_COORDS, DRONE_ID, MONITORING_ZONES
from dashboard.ui_helpers import render_kpi_card, style_plotly_dark
from database.db_manager import DBManager


def render(db: DBManager, session_id: Optional[str]) -> None:
    st.title("Drone Monitoring")
    st.markdown(
        '<span class="sim-tag">SIMULATED TELEMETRY STREAM</span> '
        f"<span style='color:#94a3b8;'>Docked Unit: <b>{DRONE_ID}</b> — No physical drone connected.</span>",
        unsafe_allow_html=True,
    )
    st.write("")

    telemetry = db.get_telemetry(session_id=session_id)
    if not telemetry:
        st.warning("No simulated telemetry records found for the selected session.")
        return

    df = pd.DataFrame(telemetry)
    latest = df.iloc[-1]
    anom_count = int(df["is_anomalous"].sum()) if "is_anomalous" in df.columns else 0

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Flight Status", str(latest["flight_status"]).upper(), f"Zone: {latest['monitoring_zone']}")
    with c2:
        render_kpi_card("Camera Status", str(latest["camera_status"]).upper(), "Simulated payload feed")
    with c3:
        render_kpi_card("Altitude", f"{latest['altitude_m']:.1f} m", "Latest recorded reading")
    with c4:
        render_kpi_card("Battery", f"{latest['battery_pct']:.1f}%", f"{anom_count} anomaly point(s)")

    col_map, col_chart = st.columns(2)

    with col_map:
        st.subheader("Property Patrol Zone Map (SIMULATED GPS)")
        zone_rows = [
            {"zone": "Base Dock", "lat": DOCK_COORDS[0], "lon": DOCK_COORDS[1], "kind": "Dock"}
        ]
        for zname, zmeta in MONITORING_ZONES.items():
            zone_rows.append(
                {
                    "zone": zname,
                    "lat": float(zmeta["lat"]),
                    "lon": float(zmeta["lon"]),
                    "kind": "Restricted Vehicle Zone" if zmeta["restricted_vehicle"] else "Patrol Zone",
                }
            )
        zdf = pd.DataFrame(zone_rows)

        fig_map = go.Figure()
        fig_map.add_trace(
            go.Scatter(
                x=df["longitude"],
                y=df["latitude"],
                mode="lines+markers",
                name="Drone Telemetry Path",
                marker=dict(size=6, color="#22d3ee"),
                line=dict(color="rgba(34,211,238,0.4)", width=1.5),
                text=df["timestamp"] + " | " + df["monitoring_zone"],
            )
        )
        fig_map.add_trace(
            go.Scatter(
                x=zdf["lon"],
                y=zdf["lat"],
                mode="markers+text",
                name="Property Zones",
                text=zdf["zone"],
                textposition="top center",
                marker=dict(size=13, color="#f59e0b", symbol="diamond"),
            )
        )
        fig_map.update_xaxes(title="Longitude (Simulated)")
        fig_map.update_yaxes(title="Latitude (Simulated)")
        fig_map.update_layout(title="Drone Patrol Coordinates Across Property Zones")
        st.plotly_chart(style_plotly_dark(fig_map, height=380), use_container_width=True)

    with col_chart:
        st.subheader("Altitude & Battery Timeline")
        fig_tel = px.line(
            df,
            x="timestamp",
            y=["altitude_m", "battery_pct"],
            markers=True,
            title="Simulated Altitude (m) & Battery (%)",
        )
        st.plotly_chart(style_plotly_dark(fig_tel, height=380), use_container_width=True)

    st.subheader("Telemetry Log")
    cols = [
        "timestamp",
        "drone_id",
        "monitoring_zone",
        "flight_status",
        "camera_status",
        "altitude_m",
        "battery_pct",
        "latitude",
        "longitude",
        "is_anomalous",
    ]
    st.dataframe(df[cols], use_container_width=True, hide_index=True)
