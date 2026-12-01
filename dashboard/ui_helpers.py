"""
Shared UI styling, cached resource loaders, and component helpers for SkySentinel AI.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import plotly.graph_objects as go
import streamlit as st

from database.db_manager import DBManager
from modules.vision_analyzer import VisionAnalyzer


DARK_CSS = """
<style>
    .stApp {
        background-color: #0b111e;
        color: #e2e8f0;
    }
    section[data-testid="stSidebar"] {
        background-color: #0f172a;
        border-right: 1px solid #1e293b;
    }
    .sky-card {
        background-color: #131c2e;
        border: 1px solid #1e293b;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.75rem;
    }
    .sky-kpi-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94a3b8;
        margin-bottom: 0.25rem;
    }
    .sky-kpi-value {
        font-size: 1.75rem;
        font-weight: 700;
        color: #f8fafc;
        line-height: 1.2;
    }
    .sky-badge {
        display: inline-block;
        padding: 0.18rem 0.6rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.03em;
    }
    .sev-High { background-color: rgba(239, 68, 68, 0.18); color: #fca5a5; border: 1px solid #ef4444; }
    .sev-Medium { background-color: rgba(245, 158, 11, 0.18); color: #fcd34d; border: 1px solid #f59e0b; }
    .sev-Low { background-color: rgba(16, 185, 129, 0.18); color: #6ee7b7; border: 1px solid #10b981; }
    .sim-tag {
        display: inline-block;
        padding: 0.15rem 0.55rem;
        border-radius: 6px;
        font-size: 0.72rem;
        font-weight: 600;
        background-color: rgba(34, 211, 238, 0.14);
        color: #67e8f9;
        border: 1px solid rgba(34, 211, 238, 0.4);
    }
    .obs-box {
        background-color: rgba(16, 185, 129, 0.08);
        border-left: 4px solid #10b981;
        padding: 0.9rem 1rem;
        border-radius: 6px;
        margin-bottom: 0.75rem;
    }
    .interp-box {
        background-color: rgba(245, 158, 11, 0.08);
        border-left: 4px solid #f59e0b;
        padding: 0.9rem 1rem;
        border-radius: 6px;
        margin-bottom: 0.75rem;
    }
</style>
"""


def inject_dark_theme() -> None:
    """Apply consistent dark-mode styling to the Streamlit app."""
    st.markdown(DARK_CSS, unsafe_allow_html=True)


@st.cache_resource
def get_db() -> DBManager:
    """Return shared SQLite DBManager instance."""
    return DBManager()


@st.cache_resource
def get_vision_analyzer() -> VisionAnalyzer:
    """Return shared VisionAnalyzer instance (lazy-loads YOLO & BLIP once)."""
    return VisionAnalyzer()


def severity_badge_html(severity: str) -> str:
    """Return HTML badge for Low / Medium / High severity."""
    clean = severity if severity in ("High", "Medium", "Low") else "Low"
    return f'<span class="sky-badge sev-{clean}">{clean.upper()}</span>'


def render_kpi_card(label: str, value: Any, subtitle: str = "") -> None:
    """Render a clean metric card matching the dark theme."""
    sub_html = f'<div style="font-size:0.78rem;color:#64748b;margin-top:0.2rem;">{subtitle}</div>' if subtitle else ""
    st.markdown(
        f"""
        <div class="sky-card">
            <div class="sky-kpi-label">{label}</div>
            <div class="sky-kpi-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_plotly_dark(fig: go.Figure, height: int = 340) -> go.Figure:
    """Apply consistent dark slate styling to Plotly figures."""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(19, 28, 46, 0.95)",
        plot_bgcolor="rgba(11, 17, 30, 0.85)",
        font=dict(color="#cbd5e1", size=12),
        margin=dict(l=35, r=20, t=40, b=35),
        height=height,
    )
    return fig


def safe_image_path(path_str: Optional[str]) -> Optional[str]:
    """Return image path string only if the file exists on disk."""
    if not path_str:
        return None
    p = Path(path_str)
    return str(p) if p.exists() and p.is_file() else None
