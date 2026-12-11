"""
Consistent styling, color palette, and reusable UI components for the dashboard.
"""

from __future__ import annotations

import streamlit as st


PALETTE = {
    "primary": "#1E3A5F",
    "accent": "#2B6CB0",
    "placed": "#2E8B57",
    "not_placed": "#D95F02",
    "neutral_bg": "#F7FAFC",
    "border": "#E2E8F0",
    "text_muted": "#4A5568",
}


def apply_dashboard_theme() -> None:
    """Inject consistent typography, KPI card styling, and spacing CSS."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
        }
        .kpi-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-top: 4px solid #1e3a5f;
            border-radius: 10px;
            padding: 1rem 1.15rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06);
        }
        .kpi-card.placed {
            border-top-color: #2e8b57;
        }
        .kpi-card.not-placed {
            border-top-color: #d95f02;
        }
        .kpi-card.accent {
            border-top-color: #2b6cb0;
        }
        .kpi-label {
            font-size: 0.84rem;
            font-weight: 600;
            color: #4a5568;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-bottom: 0.25rem;
        }
        .kpi-value {
            font-size: 1.85rem;
            font-weight: 700;
            color: #1a202c;
            line-height: 1.2;
        }
        .kpi-sub {
            font-size: 0.82rem;
            color: #64748b;
            margin-top: 0.3rem;
        }
        .page-subtitle {
            color: #4a5568;
            font-size: 1.0rem;
            margin-top: -0.5rem;
            margin-bottom: 1.25rem;
        }
        .badge-pill {
            display: inline-block;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            background: #ebf8ff;
            color: #2b6cb0;
            border: 1px solid #bee3f8;
            margin-bottom: 0.5rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str, badge: str | None = None) -> None:
    """Render a consistent header block with optional category pill and subtitle."""
    if badge:
        st.markdown(f'<span class="badge-pill">{badge}</span>', unsafe_allow_html=True)
    st.title(title)
    st.markdown(f'<p class="page-subtitle">{subtitle}</p>', unsafe_allow_html=True)


def render_kpi_card(
    label: str,
    value: str,
    subtext: str = "",
    variant: str = "default",
) -> None:
    """Render a clean styled KPI card inside the active column."""
    cls = "kpi-card"
    if variant in {"placed", "not-placed", "accent"}:
        cls = f"{cls} {variant}"
    sub_html = f'<div class="kpi-sub">{subtext}</div>' if subtext else ""
    st.markdown(
        f"""
        <div class="{cls}">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )
