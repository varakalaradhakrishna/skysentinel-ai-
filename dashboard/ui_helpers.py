"""
Shared UI design system, cached resource loaders, and reusable visual components
for SkySentinel AI.
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any, List, Optional, Tuple

import plotly.graph_objects as go
import streamlit as st

from database.db_manager import DBManager
from modules.vision_analyzer import VisionAnalyzer


DARK_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

    :root {
        --bg-canvas: #070b14;
        --bg-surface: #0f172a;
        --bg-card: rgba(17, 25, 44, 0.88);
        --bg-card-hover: rgba(23, 34, 58, 0.95);
        --border-subtle: rgba(148, 163, 184, 0.15);
        --border-accent: rgba(34, 211, 238, 0.35);
        --text-primary: #f1f5f9;
        --text-secondary: #94a3b8;
        --text-muted: #64748b;
        --accent-cyan: #22d3ee;
        --accent-blue: #3b82f6;
        --accent-emerald: #10b981;
        --accent-amber: #f59e0b;
        --accent-rose: #ef4444;
    }

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    }

    code, pre, .mono {
        font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace !important;
    }

    /* Main Obsidian Canvas with subtle top ambient radial glow */
    .stApp {
        background:
            radial-gradient(ellipse 80% 45% at 75% -10%, rgba(34, 211, 238, 0.10), transparent 60%),
            radial-gradient(ellipse 60% 35% at 15% 0%, rgba(59, 130, 246, 0.08), transparent 55%),
            #070b14;
        color: var(--text-primary);
    }

    /* Tighten main container rhythm */
    .block-container {
        padding-top: 1.4rem !important;
        padding-bottom: 2.5rem !important;
        max-width: 1380px;
    }

    /* Hide default Streamlit footer & menu clutter while keeping sidebar toggle */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header[data-testid="stHeader"] {
        background: rgba(7, 11, 20, 0.65);
        backdrop-filter: blur(8px);
        border-bottom: 1px solid rgba(148, 163, 184, 0.08);
    }

    /* Sidebar Glass Surface & Nav Styling */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0b1120 0%, #070b14 100%);
        border-right: 1px solid var(--border-subtle);
    }
    section[data-testid="stSidebar"] .block-container {
        padding-top: 1.1rem !important;
    }

    /* Style sidebar radio options as clean pill navigation items */
    section[data-testid="stSidebar"] div[role="radiogroup"] {
        gap: 0.25rem;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] > label {
        background: transparent;
        border: 1px solid transparent;
        border-radius: 8px;
        padding: 0.45rem 0.7rem !important;
        margin: 0 !important;
        transition: all 0.15s ease;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
        background: rgba(34, 211, 238, 0.07);
        border-color: rgba(34, 211, 238, 0.20);
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] > label[data-baseweb="radio"]:has(input:checked) {
        background: linear-gradient(90deg, rgba(34, 211, 238, 0.16), rgba(59, 130, 246, 0.10));
        border-color: rgba(34, 211, 238, 0.40);
    }

    /* Primary & Secondary Buttons */
    .stButton > button, .stDownloadButton > button {
        border-radius: 8px !important;
        font-weight: 600 !important;
        font-size: 0.87rem !important;
        border: 1px solid var(--border-subtle) !important;
        background: rgba(19, 28, 46, 0.9) !important;
        color: #e2e8f0 !important;
        padding: 0.5rem 0.95rem !important;
        transition: all 0.16s ease !important;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        border-color: rgba(34, 211, 238, 0.55) !important;
        background: rgba(25, 38, 63, 0.95) !important;
        transform: translateY(-1px);
    }
    .stButton > button[kind="primary"], button[data-testid="stBaseButton-primary"] {
        background: linear-gradient(135deg, #0891b2 0%, #2563eb 100%) !important;
        border: 1px solid rgba(56, 189, 248, 0.45) !important;
        color: #ffffff !important;
        box-shadow: 0 4px 16px rgba(8, 145, 178, 0.28) !important;
    }
    .stButton > button[kind="primary"]:hover, button[data-testid="stBaseButton-primary"]:hover {
        background: linear-gradient(135deg, #06b6d4 0%, #3b82f6 100%) !important;
        box-shadow: 0 6px 22px rgba(6, 182, 212, 0.38) !important;
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.4rem;
        background: rgba(15, 23, 42, 0.6);
        padding: 0.3rem;
        border-radius: 10px;
        border: 1px solid var(--border-subtle);
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 7px;
        padding: 0.45rem 1rem;
        font-weight: 600;
        color: #94a3b8;
    }
    .stTabs [aria-selected="true"] {
        background: rgba(34, 211, 238, 0.14) !important;
        color: #67e8f9 !important;
    }

    /* Expanders & Inputs */
    div[data-testid="stExpander"] {
        background: var(--bg-card);
        border: 1px solid var(--border-subtle);
        border-radius: 10px;
    }
    div[data-testid="stDataFrame"] {
        border: 1px solid var(--border-subtle);
        border-radius: 10px;
        overflow: hidden;
    }

    /* Custom Page Hero Header */
    .sky-hero {
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.92) 0%, rgba(17, 29, 52, 0.85) 100%);
        border: 1px solid var(--border-subtle);
        border-top: 2px solid rgba(34, 211, 238, 0.45);
        border-radius: 12px;
        padding: 1.15rem 1.4rem;
        margin-bottom: 1.15rem;
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 0.8rem;
    }
    .sky-hero-eyebrow {
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.10em;
        color: #22d3ee;
        margin-bottom: 0.25rem;
    }
    .sky-hero-title {
        font-size: 1.65rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        color: #f8fafc;
        margin: 0;
        line-height: 1.15;
    }
    .sky-hero-sub {
        font-size: 0.88rem;
        color: #94a3b8;
        margin-top: 0.28rem;
    }
    .sky-hero-badges {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        align-items: center;
    }

    /* Premium KPI & Surface Cards */
    .sky-card {
        background: var(--bg-card);
        border: 1px solid var(--border-subtle);
        border-radius: 12px;
        padding: 1rem 1.15rem;
        margin-bottom: 0.85rem;
        backdrop-filter: blur(10px);
    }
    .sky-kpi {
        background: linear-gradient(160deg, rgba(19, 28, 48, 0.94) 0%, rgba(12, 19, 34, 0.96) 100%);
        border: 1px solid var(--border-subtle);
        border-radius: 12px;
        padding: 0.95rem 1.1rem;
        margin-bottom: 0.85rem;
        position: relative;
        overflow: hidden;
    }
    .sky-kpi::before {
        content: "";
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 2px;
        background: var(--kpi-accent, #22d3ee);
        opacity: 0.85;
    }
    .sky-kpi-top {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 0.35rem;
    }
    .sky-kpi-label {
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #94a3b8;
    }
    .sky-kpi-icon {
        font-size: 0.95rem;
        opacity: 0.9;
    }
    .sky-kpi-value {
        font-size: 1.7rem;
        font-weight: 800;
        color: #f8fafc;
        line-height: 1.15;
        font-variant-numeric: tabular-nums;
    }
    .sky-kpi-sub {
        font-size: 0.76rem;
        color: #64748b;
        margin-top: 0.28rem;
    }

    /* Section Header */
    .sky-section-hdr {
        display: flex;
        align-items: baseline;
        justify-content: space-between;
        border-bottom: 1px solid var(--border-subtle);
        padding-bottom: 0.42rem;
        margin: 0.9rem 0 0.75rem 0;
    }
    .sky-section-title {
        font-size: 1.05rem;
        font-weight: 700;
        color: #f1f5f9;
        letter-spacing: -0.01em;
    }
    .sky-section-sub {
        font-size: 0.78rem;
        color: #64748b;
    }

    /* Pills & Severity Badges */
    .sky-badge {
        display: inline-flex;
        align-items: center;
        gap: 0.3rem;
        padding: 0.2rem 0.62rem;
        border-radius: 999px;
        font-size: 0.71rem;
        font-weight: 700;
        letter-spacing: 0.05em;
        text-transform: uppercase;
    }
    .sev-High { background: rgba(239, 68, 68, 0.16); color: #fca5a5; border: 1px solid rgba(239, 68, 68, 0.6); }
    .sev-Medium { background: rgba(245, 158, 11, 0.16); color: #fcd34d; border: 1px solid rgba(245, 158, 11, 0.6); }
    .sev-Low { background: rgba(16, 185, 129, 0.16); color: #6ee7b7; border: 1px solid rgba(16, 185, 129, 0.6); }

    .sim-tag {
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        font-size: 0.71rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        background: rgba(34, 211, 238, 0.12);
        color: #67e8f9;
        border: 1px solid rgba(34, 211, 238, 0.38);
    }
    .status-pill-ok {
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        font-size: 0.71rem;
        font-weight: 600;
        background: rgba(16, 185, 129, 0.12);
        color: #6ee7b7;
        border: 1px solid rgba(16, 185, 129, 0.35);
    }

    /* Alert & Investigation Boxes */
    .sky-alert-card {
        background: var(--bg-card);
        border: 1px solid var(--border-subtle);
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.65rem;
    }
    .sky-alert-High { border-left: 4px solid #ef4444; }
    .sky-alert-Medium { border-left: 4px solid #f59e0b; }
    .sky-alert-Low { border-left: 4px solid #10b981; }

    .sky-summary-banner {
        background: linear-gradient(90deg, rgba(34, 211, 238, 0.10) 0%, rgba(19, 28, 46, 0.92) 45%);
        border: 1px solid rgba(34, 211, 238, 0.28);
        border-left: 4px solid #22d3ee;
        border-radius: 10px;
        padding: 0.95rem 1.2rem;
        margin-bottom: 1rem;
    }

    .obs-box {
        background: rgba(16, 185, 129, 0.07);
        border: 1px solid rgba(16, 185, 129, 0.25);
        border-left: 4px solid #10b981;
        padding: 1rem 1.15rem;
        border-radius: 10px;
        margin-bottom: 0.85rem;
        line-height: 1.55;
        font-size: 0.90rem;
    }
    .interp-box {
        background: rgba(245, 158, 11, 0.07);
        border: 1px solid rgba(245, 158, 11, 0.25);
        border-left: 4px solid #f59e0b;
        padding: 1rem 1.15rem;
        border-radius: 10px;
        margin-bottom: 0.85rem;
        line-height: 1.55;
        font-size: 0.90rem;
    }

    /* Frame Gallery Card */
    .sky-frame-meta {
        background: rgba(15, 23, 42, 0.85);
        border: 1px solid var(--border-subtle);
        border-radius: 8px;
        padding: 0.65rem 0.8rem;
        margin-top: 0.35rem;
        margin-bottom: 0.85rem;
    }
    .sky-sidebar-status {
        background: rgba(15, 23, 42, 0.85);
        border: 1px solid var(--border-subtle);
        border-radius: 10px;
        padding: 0.75rem 0.85rem;
        font-size: 0.78rem;
        color: #94a3b8;
        line-height: 1.55;
    }
    .dot {
        display: inline-block;
        width: 7px;
        height: 7px;
        border-radius: 50%;
        margin-right: 5px;
    }
    .dot-green { background: #10b981; box-shadow: 0 0 6px #10b981; }
    .dot-cyan { background: #22d3ee; box-shadow: 0 0 6px #22d3ee; }
    .dot-amber { background: #f59e0b; box-shadow: 0 0 6px #f59e0b; }
</style>
"""


ACCENT_COLORS = {
    "cyan": "#22d3ee",
    "blue": "#3b82f6",
    "emerald": "#10b981",
    "amber": "#f59e0b",
    "rose": "#ef4444",
    "violet": "#a78bfa",
}


def inject_dark_theme() -> None:
    """Apply consistent dark-mode aerospace SOC styling to the Streamlit app."""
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
    return f'<span class="sky-badge sev-{clean}">{clean}</span>'


def render_page_header(
    title: str,
    subtitle: str,
    eyebrow: str = "SKYSENTINEL AI // OPERATIONS",
    badges: Optional[List[Tuple[str, str]]] = None,
) -> None:
    """
    Render a consistent executive page header with eyebrow, title, subtitle,
    and status pills. `badges` is a list of (text, style) where style is
    'sim' | 'ok' | 'high' | 'med'.
    """
    badge_html_parts: List[str] = []
    for text, style in (badges or []):
        safe_txt = html.escape(text)
        if style == "ok":
            badge_html_parts.append(f'<span class="status-pill-ok">{safe_txt}</span>')
        elif style == "high":
            badge_html_parts.append(f'<span class="sky-badge sev-High">{safe_txt}</span>')
        elif style == "med":
            badge_html_parts.append(f'<span class="sky-badge sev-Medium">{safe_txt}</span>')
        else:
            badge_html_parts.append(f'<span class="sim-tag">{safe_txt}</span>')

    badges_block = (
        f'<div class="sky-hero-badges">{"".join(badge_html_parts)}</div>'
        if badge_html_parts
        else ""
    )
    st.markdown(
        f"""
        <div class="sky-hero">
            <div>
                <div class="sky-hero-eyebrow">{html.escape(eyebrow)}</div>
                <h1 class="sky-hero-title">{html.escape(title)}</h1>
                <div class="sky-hero-sub">{html.escape(subtitle)}</div>
            </div>
            {badges_block}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(title: str, subtitle: str = "") -> None:
    """Render a crisp section heading with subtle divider."""
    sub_html = f'<span class="sky-section-sub">{html.escape(subtitle)}</span>' if subtitle else ""
    st.markdown(
        f"""
        <div class="sky-section-hdr">
            <span class="sky-section-title">{html.escape(title)}</span>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: Any,
    subtitle: str = "",
    accent: str = "cyan",
    icon: str = "",
) -> None:
    """Render a polished KPI metric card with subtle top accent stripe."""
    color = ACCENT_COLORS.get(accent, ACCENT_COLORS["cyan"])
    sub_html = f'<div class="sky-kpi-sub">{html.escape(subtitle)}</div>' if subtitle else ""
    icon_html = f'<span class="sky-kpi-icon">{icon}</span>' if icon else ""
    st.markdown(
        f"""
        <div class="sky-kpi" style="--kpi-accent: {color};">
            <div class="sky-kpi-top">
                <span class="sky-kpi-label">{html.escape(label)}</span>
                {icon_html}
            </div>
            <div class="sky-kpi-value">{html.escape(str(value))}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_plotly_dark(fig: go.Figure, height: int = 340) -> go.Figure:
    """Apply consistent dark glass styling to Plotly figures."""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(15, 23, 42, 0.72)",
        plot_bgcolor="rgba(7, 11, 20, 0.65)",
        font=dict(family="Inter, sans-serif", color="#cbd5e1", size=12),
        title_font=dict(size=14, color="#f1f5f9"),
        margin=dict(l=38, r=20, t=46, b=38),
        height=height,
        hoverlabel=dict(bgcolor="#0f172a", bordercolor="#22d3ee", font_color="#f8fafc"),
        legend=dict(
            bgcolor="rgba(15, 23, 42, 0.55)",
            bordercolor="rgba(148, 163, 184, 0.15)",
            borderwidth=1,
        ),
    )
    fig.update_xaxes(gridcolor="rgba(148, 163, 184, 0.08)", zerolinecolor="rgba(148, 163, 184, 0.15)")
    fig.update_yaxes(gridcolor="rgba(148, 163, 184, 0.08)", zerolinecolor="rgba(148, 163, 184, 0.15)")
    return fig


def safe_image_path(path_str: Optional[str]) -> Optional[str]:
    """Return image path string only if the file exists on disk."""
    if not path_str:
        return None
    p = Path(path_str)
    return str(p) if p.exists() and p.is_file() else None
