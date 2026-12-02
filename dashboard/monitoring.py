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
from dashboard.ui_helpers import (
    render_kpi_card,
    render_page_header,
    render_section_header,
    style_plotly_dark,
)
from database.db_manager import DBManager


def render(db: DBManager, session_id: Optional[str]) -> None:
    render_page_header(
        title="Drone Monitoring",
        subtitle=f"Docked Autonomous Unit {DRONE_ID} — Real-time flight, GPS & payload health stream",
        eyebrow="TELEMETRY // FLIGHT & SENSOR HEALTH",
        badges=[("SIMULATED TELEMETRY", "sim"), ("NO LIVE HARDWARE", "med")],
    )

    telemetry = db.get_telemetry(session_id=session_id)
    if not telemetry:
        st.warning("No simulated telemetry records found for the selected session.")
        return

    df = pd.DataFrame(telemetry)
    latest = df.iloc[-1]
    anom_count = int(df["is_anomalous"].sum()) if "is_anomalous" in df.columns else 0

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            "Flight Status",
            str(latest["flight_status"]).upper(),
            f"Active zone: {latest['monitoring_zone']}",
            accent="cyan",
            icon="🛫",
        )
    with c2:
        cam_status = str(latest["camera_status"]).upper()
        render_kpi_card(
            "Camera Status",
            cam_status,
            "Optical payload feed",
            accent="emerald" if cam_status in ("ONLINE", "RECORDING") else "rose",
            icon="📷",
        )
    with c3:
        render_kpi_card(
            "Altitude",
            f"{latest['altitude_m']:.1f} m",
            "Latest AGL reading",
            accent="blue",
            icon="📐",
        )
    with c4:
        render_kpi_card(
            "Battery Level",
            f"{latest['battery_pct']:.1f}%",
            f"{anom_count} telemetry anomaly point(s)",
            accent="rose" if anom_count else "emerald",
            icon="🔋",
        )

    render_section_header("Spatial & Sensor Telemetry", "Property zone coverage and altitude/battery trace")
    col_map, col_chart = st.columns(2)

    with col_map:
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
                name="Drone Path (Simulated)",
                marker=dict(size=6, color="#22d3ee"),
                line=dict(color="rgba(34,211,238,0.45)", width=2),
                text=df["timestamp"] + " | " + df["monitoring_zone"],
            )
        )
        zone_colors = [
            "#ef4444" if k == "Restricted Vehicle Zone" else ("#10b981" if k == "Dock" else "#f59e0b")
            for k in zdf["kind"]
        ]
        fig_map.add_trace(
            go.Scatter(
                x=zdf["lon"],
                y=zdf["lat"],
                mode="markers+text",
                name="Property Zones",
                text=zdf["zone"],
                textposition="top center",
                marker=dict(size=14, color=zone_colors, symbol="diamond", line=dict(width=1.5, color="#0f172a")),
            )
        )
        fig_map.update_xaxes(title="Longitude (Simulated)")
        fig_map.update_yaxes(title="Latitude (Simulated)")
        fig_map.update_layout(title="Property Patrol Zone Map (SIMULATED GPS)")
        st.plotly_chart(style_plotly_dark(fig_map, height=390), use_container_width=True)

    with col_chart:
        fig_tel = px.line(
            df,
            x="timestamp",
            y=["altitude_m", "battery_pct"],
            markers=True,
            color_discrete_sequence=["#22d3ee", "#10b981"],
            title="Altitude (m) & Battery (%) Over Time",
        )
        if anom_count > 0 and "is_anomalous" in df.columns:
            anom_df = df[df["is_anomalous"] == 1]
            fig_tel.add_trace(
                go.Scatter(
                    x=anom_df["timestamp"],
                    y=anom_df["altitude_m"],
                    mode="markers",
                    name="Anomaly Flagged",
                    marker=dict(size=12, color="#ef4444", symbol="x"),
                )
            )
        fig_tel.update_xaxes(title="Timestamp")
        fig_tel.update_yaxes(title="Value")
        st.plotly_chart(style_plotly_dark(fig_tel, height=390), use_container_width=True)

    render_section_header("Telemetry Stream Log", f"{len(df)} recorded points")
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
