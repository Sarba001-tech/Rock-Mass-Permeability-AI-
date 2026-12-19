"""Shared UI styling, branding, navigation chrome, and scientific components."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Optional

import streamlit as st

from src.config import LOGO_PATH, PALETTE, get_config


def _logo_base64() -> Optional[str]:
    if not Path(LOGO_PATH).is_file():
        return None
    try:
        return base64.b64encode(Path(LOGO_PATH).read_bytes()).decode("ascii")
    except OSError:
        return None


def apply_global_style() -> None:
    """Inject consistent dark-navy scientific dashboard CSS across every page."""
    css = f"""
    <style>
        /* Global app surface */
        .stApp {{
            background: radial-gradient(circle at 12% 0%, #13223A 0%, {PALETTE["bg"]} 48%, #070C17 100%);
            color: {PALETTE["text"]};
        }}

        /* Sidebar styling */
        section[data-testid="stSidebar"] {{
            background: linear-gradient(180deg, #0D1628 0%, {PALETTE["bg_secondary"]} 100%);
            border-right: 1px solid {PALETTE["border"]};
        }}
        section[data-testid="stSidebar"] .stMarkdown p {{
            color: {PALETTE["muted"]};
        }}

        /* Container spacing */
        .block-container {{
            padding-top: 1.4rem;
            padding-bottom: 2.5rem;
            max-width: 1320px;
        }}

        /* Hero banner */
        .cp-hero {{
            background: linear-gradient(135deg, rgba(23,35,56,0.96) 0%, rgba(15,32,57,0.94) 60%, rgba(14,53,77,0.72) 100%);
            border: 1px solid rgba(56,189,248,0.28);
            border-radius: 16px;
            padding: 1.65rem 1.85rem;
            box-shadow: 0 12px 32px rgba(2, 6, 23, 0.45);
            margin-bottom: 1.25rem;
        }}
        .cp-hero-title {{
            font-size: 2.05rem;
            font-weight: 800;
            letter-spacing: 0.04em;
            background: linear-gradient(90deg, #F8FAFC 0%, {PALETTE["accent"]} 58%, {PALETTE["accent_secondary"]} 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin: 0;
            line-height: 1.15;
        }}
        .cp-hero-sub {{
            font-size: 1.05rem;
            color: {PALETTE["accent"]};
            font-weight: 600;
            margin-top: 0.35rem;
            margin-bottom: 0.45rem;
        }}
        .cp-hero-desc {{
            font-size: 0.94rem;
            color: {PALETTE["muted"]};
            margin: 0;
            max-width: 780px;
            line-height: 1.5;
        }}

        /* Page header */
        .cp-page-header {{
            border-bottom: 1px solid {PALETTE["border"]};
            padding-bottom: 0.7rem;
            margin-bottom: 1.15rem;
        }}
        .cp-page-header h1 {{
            font-size: 1.65rem;
            font-weight: 700;
            color: {PALETTE["text"]};
            margin: 0 0 0.25rem 0;
        }}
        .cp-page-header p {{
            color: {PALETTE["muted"]};
            margin: 0;
            font-size: 0.93rem;
        }}

        /* Cards */
        .cp-card {{
            background: {PALETTE["card"]};
            border: 1px solid {PALETTE["border"]};
            border-radius: 14px;
            padding: 1.15rem 1.25rem;
            box-shadow: 0 6px 20px rgba(2, 6, 23, 0.32);
            height: 100%;
            margin-bottom: 0.75rem;
        }}
        .cp-card h3, .cp-card h4 {{
            color: {PALETTE["text"]};
            margin-top: 0;
            margin-bottom: 0.45rem;
        }}
        .cp-card p, .cp-card li {{
            color: {PALETTE["muted"]};
            font-size: 0.9rem;
            line-height: 1.5;
        }}

        /* KPI metric cards */
        .cp-metric {{
            background: linear-gradient(160deg, {PALETTE["card"]} 0%, #132033 100%);
            border: 1px solid {PALETTE["border"]};
            border-top: 3px solid {PALETTE["accent"]};
            border-radius: 12px;
            padding: 0.95rem 1.05rem;
            box-shadow: 0 4px 14px rgba(2, 6, 23, 0.28);
            margin-bottom: 0.65rem;
        }}
        .cp-metric-label {{
            font-size: 0.76rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: {PALETTE["muted"]};
            margin-bottom: 0.3rem;
        }}
        .cp-metric-value {{
            font-size: 1.18rem;
            font-weight: 700;
            color: {PALETTE["text"]};
            line-height: 1.25;
        }}
        .cp-metric-note {{
            font-size: 0.78rem;
            color: {PALETTE["muted"]};
            margin-top: 0.25rem;
        }}

        /* Status pills */
        .cp-pill {{
            display: inline-block;
            padding: 0.22rem 0.68rem;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 600;
            letter-spacing: 0.03em;
            margin-right: 0.4rem;
            margin-bottom: 0.3rem;
        }}
        .cp-pill-info {{ background: rgba(56,189,248,0.14); color: {PALETTE["accent"]}; border: 1px solid rgba(56,189,248,0.35); }}
        .cp-pill-cyan {{ background: rgba(34,211,238,0.14); color: {PALETTE["accent_secondary"]}; border: 1px solid rgba(34,211,238,0.35); }}
        .cp-pill-ok {{ background: rgba(34,197,94,0.14); color: {PALETTE["success"]}; border: 1px solid rgba(34,197,94,0.35); }}
        .cp-pill-warn {{ background: rgba(245,158,11,0.14); color: {PALETTE["warning"]}; border: 1px solid rgba(245,158,11,0.35); }}
        .cp-pill-err {{ background: rgba(239,68,68,0.14); color: {PALETTE["error"]}; border: 1px solid rgba(239,68,68,0.35); }}

        /* Scientific notice box */
        .cp-notice {{
            background: rgba(245,158,11,0.08);
            border: 1px solid rgba(245,158,11,0.35);
            border-left: 4px solid {PALETTE["warning"]};
            border-radius: 10px;
            padding: 0.85rem 1.05rem;
            color: #FDE68A;
            font-size: 0.87rem;
            margin: 0.75rem 0 1rem 0;
            line-height: 1.5;
        }}
        .cp-empty {{
            background: {PALETTE["card"]};
            border: 1px dashed rgba(56,189,248,0.42);
            border-radius: 14px;
            padding: 1.75rem 1.5rem;
            text-align: center;
            margin: 1rem 0;
        }}
        .cp-empty h3 {{
            color: {PALETTE["text"]};
            margin-top: 0;
            font-size: 1.15rem;
        }}
        .cp-empty p {{
            color: {PALETTE["muted"]};
            max-width: 680px;
            margin: 0.4rem auto 0 auto;
            font-size: 0.92rem;
            line-height: 1.55;
        }}

        /* Workflow diagram */
        .cp-workflow {{
            display: flex;
            flex-direction: column;
            align-items: center;
            gap: 0.25rem;
            padding: 0.6rem 0;
        }}
        .cp-wf-step {{
            width: 100%;
            max-width: 440px;
            background: linear-gradient(90deg, {PALETTE["bg_secondary"]} 0%, #192B44 100%);
            border: 1px solid rgba(56,189,248,0.3);
            border-radius: 10px;
            padding: 0.55rem 0.95rem;
            text-align: center;
            font-size: 0.89rem;
            font-weight: 600;
            color: {PALETTE["text"]};
        }}
        .cp-wf-step.highlight {{
            border-color: {PALETTE["accent_secondary"]};
            background: linear-gradient(90deg, rgba(34,211,238,0.14) 0%, rgba(56,189,248,0.18) 100%);
        }}
        .cp-wf-arrow {{
            color: {PALETTE["accent"]};
            font-size: 1.05rem;
            line-height: 1;
        }}

        /* Buttons */
        .stButton > button, .stDownloadButton > button {{
            border-radius: 9px;
            border: 1px solid rgba(56,189,248,0.35);
            background: linear-gradient(180deg, #1A2D49 0%, #132238 100%);
            color: {PALETTE["text"]};
            font-weight: 600;
            transition: border-color 0.15s ease, transform 0.12s ease;
        }}
        .stButton > button:hover, .stDownloadButton > button:hover {{
            border-color: {PALETTE["accent_secondary"]};
            color: {PALETTE["accent_secondary"]};
        }}

        /* Native Streamlit metric refinement */
        div[data-testid="stMetric"] {{
            background: {PALETTE["card"]};
            border: 1px solid {PALETTE["border"]};
            border-radius: 12px;
            padding: 0.75rem 0.9rem;
        }}
        div[data-testid="stMetricLabel"] {{
            color: {PALETTE["muted"]};
        }}

        /* Responsive adjustments */
        @media (max-width: 768px) {{
            .cp-hero-title {{ font-size: 1.55rem; }}
            .cp-hero {{ padding: 1.15rem; }}
        }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)


def render_sidebar() -> None:
    """Render shared brand identity, mode badge, and scientific footer in sidebar."""
    cfg = get_config()
    logo_b64 = _logo_base64()

    with st.sidebar:
        if logo_b64:
            st.markdown(
                f"""
                <div style="display:flex;align-items:center;gap:0.75rem;padding:0.2rem 0 0.75rem 0;border-bottom:1px solid {PALETTE['border']};margin-bottom:0.8rem;">
                    <img src="data:image/png;base64,{logo_b64}" alt="CoalPerm AI logo"
                         style="width:44px;height:44px;border-radius:10px;border:1px solid rgba(56,189,248,0.35);" />
                    <div>
                        <div style="font-size:1.05rem;font-weight:800;color:{PALETTE['text']};letter-spacing:0.03em;">COALPERM AI</div>
                        <div style="font-size:0.72rem;color:{PALETTE['accent']};font-weight:600;">Rock Image &amp; XAI Platform</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div style="padding-bottom:0.7rem;border-bottom:1px solid {PALETTE['border']};margin-bottom:0.8rem;">
                    <div style="font-size:1.1rem;font-weight:800;color:{PALETTE['text']};">COALPERM AI</div>
                    <div style="font-size:0.73rem;color:{PALETTE['accent']};">Rock Image &amp; XAI Platform</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        pill_cls = "cp-pill-ok" if cfg.is_local else "cp-pill-info"
        st.markdown(
            f'<span class="cp-pill {pill_cls}">{cfg.mode_label}</span>'
            f'<span class="cp-pill cp-pill-cyan">COALPERM_ENV={cfg.env}</span>',
            unsafe_allow_html=True,
        )

        st.markdown("---")
        st.caption(
            "Scientific Integrity Notice: DeepRock-SR provides rock imagery without "
            "matched permeability labels. Image descriptors are never presented as "
            "direct physical permeability measurements."
        )


def init_page(page_title: str, page_icon: str = "🪨") -> None:
    """Configure page metadata, global CSS, and sidebar chrome consistently."""
    st.set_page_config(
        page_title=f"{page_title} | CoalPerm AI",
        page_icon=page_icon,
        layout="wide",
        initial_sidebar_state="expanded",
    )
    apply_global_style()
    render_sidebar()


def render_page_header(title: str, subtitle: str) -> None:
    """Render a consistent top header for inner pages."""
    st.markdown(
        f"""
        <div class="cp-page-header">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metric_card(label: str, value: str, note: str = "", accent_color: Optional[str] = None) -> None:
    """Render a rounded dark KPI card with optional top-border accent color."""
    border_style = f"border-top-color:{accent_color};" if accent_color else ""
    note_html = f'<div class="cp-metric-note">{note}</div>' if note else ""
    st.markdown(
        f"""
        <div class="cp-metric" style="{border_style}">
            <div class="cp-metric-label">{label}</div>
            <div class="cp-metric-value">{value}</div>
            {note_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_scientific_notice(text: str) -> None:
    """Render a high-visibility amber scientific disclaimer banner."""
    st.markdown(f'<div class="cp-notice">⚠️ <strong>Scientific Note:</strong> {text}</div>', unsafe_allow_html=True)


def render_empty_state(title: str, message: str) -> None:
    """Render a clean, honest unavailable/empty state card."""
    st.markdown(
        f"""
        <div class="cp-empty">
            <h3>{title}</h3>
            <p>{message}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_workflow_diagram() -> None:
    """Render the vertical CoalPerm AI research pipeline diagram."""
    steps = [
        ("Rock Image Dataset (DeepRock-SR)", False),
        ("Image Preprocessing", False),
        ("Image Feature Extraction", False),
        ("Feature Analysis (GLCM & Structural)", False),
        ("Measured Permeability Labels (Required)", True),
        ("Ensemble ML Model (RF / ET / GB / XGB)", False),
        ("SHAP Explainability", False),
        ("Scientific Results", True),
    ]
    parts = ['<div class="cp-workflow">']
    for idx, (label, hi) in enumerate(steps):
        cls = "cp-wf-step highlight" if hi else "cp-wf-step"
        parts.append(f'<div class="{cls}">{label}</div>')
        if idx < len(steps) - 1:
            parts.append('<div class="cp-wf-arrow">↓</div>')
    parts.append("</div>")
    st.markdown("".join(parts), unsafe_allow_html=True)

