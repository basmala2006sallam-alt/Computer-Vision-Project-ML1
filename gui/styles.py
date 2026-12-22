"""Lightweight, modern light-theme CSS and Plotly theme for PetVision AI."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from gui.config import COLORS


def inject_styles() -> None:
    """Inject clean, balanced light-theme styles with subtle shadows and sharp contrast."""
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        html, body, [class*="css"] {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            color: {COLORS['text']};
        }}

        /* App canvas & container sizing */
        .stApp {{
            background-color: {COLORS['bg']};
        }}
        header[data-testid="stHeader"] {{
            background: transparent;
        }}
        [data-testid="stAppDeployButton"] {{
            display: none !important;
        }}
        [data-testid="stMainBlockContainer"] {{
            max-width: 1220px;
            padding-top: 1.4rem;
            padding-bottom: 2.2rem;
            padding-left: 2rem;
            padding-right: 2rem;
        }}

        /* Compact, crisp sidebar */
        section[data-testid="stSidebar"] {{
            background-color: {COLORS['card']};
            border-right: 1px solid {COLORS['border']};
        }}
        section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {{
            padding-top: 1.15rem;
            padding-bottom: 1rem;
        }}
        section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {{
            gap: 0.45rem;
        }}
        section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {{
            margin-bottom: 0 !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] > p {{
            margin-bottom: 0 !important;
        }}
        section[data-testid="stSidebar"] .stButton > button {{
            justify-content: flex-start;
            text-align: left;
            border-radius: 9px;
            padding: 0.5rem 0.78rem;
            font-size: 0.89rem;
            font-weight: 500;
            border: 1px solid transparent;
            box-shadow: none;
            transition: background-color 0.15s ease, color 0.15s ease, border-color 0.15s ease;
        }}
        section[data-testid="stSidebar"] .stButton > button[kind="secondary"] {{
            background-color: transparent;
            color: {COLORS['text']};
        }}
        section[data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover {{
            background-color: {COLORS['bg']};
            color: {COLORS['navy']};
            border-color: {COLORS['border']};
        }}
        section[data-testid="stSidebar"] .stButton > button[kind="primary"] {{
            background-color: {COLORS['primary_soft']};
            color: {COLORS['primary_dark']};
            border: 1px solid rgba(13, 148, 136, 0.28);
            font-weight: 600;
        }}
        section[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {{
            background-color: #CCFBF1;
            color: {COLORS['navy']};
        }}

        /* Brand block in sidebar */
        .pv-brand {{
            display: flex;
            align-items: center;
            gap: 0.65rem;
            padding: 0.25rem 0.25rem 0.8rem 0.25rem;
            margin-bottom: 0.55rem;
            border-bottom: 1px solid {COLORS['border']};
        }}
        .pv-logo {{
            width: 36px;
            height: 36px;
            border-radius: 10px;
            background: linear-gradient(135deg, {COLORS['navy']} 0%, {COLORS['primary']} 100%);
            color: #FFFFFF;
            font-weight: 700;
            font-size: 0.92rem;
            letter-spacing: -0.02em;
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }}
        .pv-brand-title {{
            font-size: 1rem;
            font-weight: 700;
            color: {COLORS['navy']};
            line-height: 1.15;
        }}
        .pv-brand-sub {{
            font-size: 0.72rem;
            color: {COLORS['muted']};
            margin-top: 2px;
        }}
        .pv-nav-caption {{
            font-size: 0.68rem;
            font-weight: 600;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: {COLORS['muted']};
            padding: 0.25rem 0.3rem 0.35rem 0.3rem;
            margin-bottom: 0.55rem;
            line-height: 1.3;
            display: block;
        }}
        .pv-sidebar-foot {{
            margin-top: 0.65rem;
            padding-top: 0.65rem;
            border-top: 1px solid {COLORS['border']};
            font-size: 0.74rem;
            color: {COLORS['muted']};
            line-height: 1.45;
        }}

        /* Page header */
        .pv-page-header {{
            margin-bottom: 1.1rem;
        }}
        .pv-page-title {{
            font-size: 1.55rem;
            font-weight: 700;
            color: {COLORS['navy']};
            letter-spacing: -0.02em;
            margin: 0;
            line-height: 1.25;
        }}
        .pv-page-desc {{
            font-size: 0.92rem;
            color: {COLORS['muted']};
            margin: 0.25rem 0 0 0;
            line-height: 1.45;
        }}

        /* Standard white card */
        .pv-card {{
            background-color: {COLORS['card']};
            border: 1px solid {COLORS['border']};
            border-radius: 12px;
            padding: 1.1rem 1.2rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
            margin-bottom: 0.85rem;
        }}
        .pv-card-title {{
            font-size: 0.96rem;
            font-weight: 600;
            color: {COLORS['navy']};
            margin: 0 0 0.35rem 0;
        }}
        .pv-card-text {{
            font-size: 0.86rem;
            color: {COLORS['muted']};
            line-height: 1.55;
            margin: 0;
        }}

        /* Hero card */
        .pv-hero {{
            background: linear-gradient(125deg, #FFFFFF 0%, #F0FDFA 68%, #EBF1F5 100%);
            border: 1px solid {COLORS['border']};
            border-radius: 14px;
            padding: 1.35rem 1.5rem;
            box-shadow: 0 2px 6px rgba(20, 43, 58, 0.05);
            height: 100%;
            display: flex;
            flex-direction: column;
            justify-content: center;
        }}
        .pv-hero-eyebrow {{
            display: inline-block;
            width: fit-content;
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            color: {COLORS['primary_dark']};
            background: #CCFBF1;
            padding: 0.22rem 0.6rem;
            border-radius: 999px;
            margin-bottom: 0.55rem;
        }}
        .pv-hero-title {{
            font-size: 1.95rem;
            font-weight: 700;
            color: {COLORS['navy']};
            letter-spacing: -0.025em;
            line-height: 1.12;
            margin: 0;
        }}
        .pv-hero-sub {{
            font-size: 1.02rem;
            font-weight: 500;
            color: {COLORS['primary_dark']};
            margin: 0.3rem 0 0.65rem 0;
        }}
        .pv-hero-body {{
            font-size: 0.89rem;
            color: {COLORS['text']};
            line-height: 1.55;
            margin: 0;
            max-width: 580px;
        }}

        /* Metric KPI cards */
        .pv-kpi {{
            background: {COLORS['card']};
            border: 1px solid {COLORS['border']};
            border-top: 3px solid {COLORS['primary']};
            border-radius: 12px;
            padding: 0.95rem 1.05rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
            height: 100%;
        }}
        .pv-kpi.navy {{
            border-top-color: {COLORS['navy']};
        }}
        .pv-kpi-label {{
            font-size: 0.73rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: {COLORS['muted']};
        }}
        .pv-kpi-value {{
            font-size: 1.55rem;
            font-weight: 700;
            color: {COLORS['navy']};
            margin: 0.25rem 0 0.15rem 0;
            line-height: 1.15;
            white-space: nowrap;
        }}
        .pv-kpi-note {{
            font-size: 0.78rem;
            color: {COLORS['muted']};
            line-height: 1.3;
        }}

        /* Prediction highlight card */
        .pv-result-card {{
            background: {COLORS['card']};
            border: 1px solid {COLORS['border']};
            border-left: 4px solid {COLORS['primary']};
            border-radius: 12px;
            padding: 1.15rem 1.25rem;
            box-shadow: 0 1px 4px rgba(15, 23, 42, 0.05);
            margin-bottom: 0.85rem;
        }}
        .pv-result-label {{
            font-size: 0.72rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: {COLORS['muted']};
        }}
        .pv-result-breed {{
            font-size: 1.6rem;
            font-weight: 700;
            color: {COLORS['navy']};
            margin: 0.2rem 0 0.45rem 0;
            line-height: 1.2;
        }}
        .pv-result-meta {{
            display: flex;
            flex-wrap: wrap;
            gap: 0.85rem 1.3rem;
            margin-top: 0.65rem;
            padding-top: 0.65rem;
            border-top: 1px solid {COLORS['border']};
            font-size: 0.82rem;
            color: {COLORS['muted']};
        }}
        .pv-result-meta strong {{
            color: {COLORS['navy']};
            font-weight: 600;
        }}

        /* Status pills & badges */
        .pv-pill {{
            display: inline-flex;
            align-items: center;
            gap: 0.3rem;
            padding: 0.18rem 0.6rem;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 600;
            white-space: nowrap;
            flex-shrink: 0;
        }}
        .pv-pill.teal {{
            background: {COLORS['primary_soft']};
            color: {COLORS['primary_dark']};
            border: 1px solid rgba(13, 148, 136, 0.25);
        }}
        .pv-pill.navy {{
            background: {COLORS['navy_soft']};
            color: {COLORS['navy']};
            border: 1px solid rgba(20, 43, 58, 0.18);
        }}
        .pv-pill.amber {{
            background: {COLORS['amber_soft']};
            color: #B45309;
            border: 1px solid rgba(217, 119, 6, 0.28);
        }}
        .pv-pill.emerald {{
            background: {COLORS['emerald_soft']};
            color: #047857;
            border: 1px solid rgba(5, 150, 105, 0.25);
        }}
        .pv-pill.rose {{
            background: {COLORS['rose_soft']};
            color: #BE123C;
            border: 1px solid rgba(225, 29, 72, 0.25);
        }}

        /* Clean notice callout */
        .pv-notice {{
            display: flex;
            flex-direction: column;
            gap: 0.2rem;
            border-radius: 10px;
            padding: 0.85rem 1rem;
            margin: 0.5rem 0 0.85rem 0;
            border: 1px solid {COLORS['border']};
            background: {COLORS['card']};
        }}
        .pv-notice.amber {{
            background: {COLORS['amber_soft']};
            border-color: rgba(217, 119, 6, 0.30);
        }}
        .pv-notice.teal {{
            background: {COLORS['primary_soft']};
            border-color: rgba(13, 148, 136, 0.26);
        }}
        .pv-notice.navy {{
            background: {COLORS['navy_soft']};
            border-color: rgba(20, 43, 58, 0.18);
        }}
        .pv-notice-title {{
            font-size: 0.88rem;
            font-weight: 600;
            color: {COLORS['navy']};
        }}
        .pv-notice-body {{
            font-size: 0.82rem;
            color: {COLORS['text']};
            line-height: 1.48;
            overflow-wrap: anywhere;
        }}
        .pv-mono {{
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
            font-size: 0.78rem;
            background: rgba(20, 43, 58, 0.06);
            padding: 0.08rem 0.35rem;
            border-radius: 4px;
            color: {COLORS['navy']};
        }}

        /* Segmentation color legend */
        .pv-legend {{
            display: flex;
            flex-wrap: wrap;
            gap: 0.65rem 1.2rem;
            align-items: center;
            padding: 0.55rem 0.85rem;
            background: {COLORS['card']};
            border: 1px solid {COLORS['border']};
            border-radius: 10px;
            margin-bottom: 0.8rem;
        }}
        .pv-legend-item {{
            display: inline-flex;
            align-items: center;
            gap: 0.42rem;
            font-size: 0.82rem;
            font-weight: 500;
            color: {COLORS['text']};
        }}
        .pv-swatch {{
            width: 13px;
            height: 13px;
            border-radius: 3px;
            display: inline-block;
            border: 1px solid rgba(15, 23, 42, 0.12);
        }}

        /* Compact availability list row */
        .pv-status-row {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.6rem;
            padding: 0.42rem 0;
            border-bottom: 1px solid {COLORS['border']};
            font-size: 0.83rem;
        }}
        .pv-status-row:last-child {{
            border-bottom: none;
        }}
        .pv-status-name {{
            color: {COLORS['text']};
            font-weight: 500;
            min-width: 0;
            overflow-wrap: anywhere;
        }}

        /* Streamlit native buttons, metrics, expanders, uploaders */
        .stButton > button[kind="primary"] {{
            background-color: {COLORS['primary']};
            border: 1px solid {COLORS['primary']};
            color: #FFFFFF;
            font-weight: 600;
            border-radius: 8px;
        }}
        .stButton > button[kind="primary"]:hover {{
            background-color: {COLORS['primary_dark']};
            border-color: {COLORS['primary_dark']};
        }}
        .stButton > button[kind="secondary"] {{
            background-color: {COLORS['card']};
            border: 1px solid {COLORS['border']};
            color: {COLORS['navy']};
            font-weight: 500;
            border-radius: 8px;
        }}
        .stButton > button[kind="secondary"]:hover {{
            border-color: {COLORS['primary']};
            color: {COLORS['primary_dark']};
            background-color: {COLORS['primary_soft']};
        }}
        .stButton > button:disabled,
        .stButton > button[kind="primary"]:disabled,
        .stButton > button[kind="secondary"]:disabled,
        button[data-testid="stBaseButton-primary"]:disabled,
        button[data-testid="stBaseButton-secondary"]:disabled {{
            background-color: #E2E8F0 !important;
            border-color: #CBD5E1 !important;
            color: #64748B !important;
            cursor: not-allowed !important;
            opacity: 1 !important;
            box-shadow: none !important;
        }}
        [data-testid="stFileUploaderDropzone"] {{
            background-color: {COLORS['card']};
            border: 1.5px dashed #CBD5E1;
            border-radius: 12px;
        }}
        [data-testid="stFileUploaderDropzone"]:hover {{
            border-color: {COLORS['primary']};
        }}
        [data-testid="stExpander"] {{
            background-color: {COLORS['card']};
            border: 1px solid {COLORS['border']};
            border-radius: 10px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        }}
        [data-testid="stMetric"] {{
            background-color: {COLORS['card']};
            border: 1px solid {COLORS['border']};
            border-radius: 10px;
            padding: 0.7rem 0.9rem;
        }}
        [data-testid="stImage"] img {{
            border-radius: 10px;
            border: 1px solid {COLORS['border']};
        }}

        /* Subtle footer */
        .pv-footer {{
            margin-top: 2rem;
            padding-top: 0.85rem;
            border-top: 1px solid {COLORS['border']};
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            gap: 0.5rem;
            font-size: 0.76rem;
            color: {COLORS['muted']};
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def apply_plotly_theme(fig: go.Figure, height: int = 340, horizontal_legend: bool = False) -> go.Figure:
    """Apply clean light-theme styling to Plotly figures."""
    legend_cfg = (
        dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0, font=dict(size=12))
        if horizontal_legend
        else dict(font=dict(size=12))
    )
    fig.update_layout(
        height=height,
        template="plotly_white",
        paper_bgcolor="rgba(255,255,255,0)",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, Segoe UI, sans-serif", color=COLORS["text"], size=12),
        margin=dict(l=16, r=16, t=42 if horizontal_legend else 28, b=16),
        legend=legend_cfg,
        hoverlabel=dict(bgcolor=COLORS["navy"], font_color="#FFFFFF", bordercolor=COLORS["navy"]),
    )
    fig.update_xaxes(gridcolor="#EEF2F6", linecolor=COLORS["border"], zerolinecolor=COLORS["border"])
    fig.update_yaxes(gridcolor="#EEF2F6", linecolor=COLORS["border"], zerolinecolor=COLORS["border"])
    return fig
