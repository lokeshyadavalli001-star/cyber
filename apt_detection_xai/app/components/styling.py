"""Professional dark navy and charcoal academic CSS styling for Streamlit."""

from __future__ import annotations

import streamlit as st

ACADEMIC_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

    :root {
        --bg-primary: #0b1120;
        --bg-secondary: #111827;
        --bg-card: #162032;
        --border-subtle: #243247;
        --text-primary: #e2e8f0;
        --text-muted: #94a3b8;
        --accent-blue: #38bdf8;
        --accent-indigo: #818cf8;
        --status-benign: #10b981;
        --status-suspicious: #f59e0b;
        --status-malicious: #ef4444;
    }

    html, body, [class*="css"] {
        font-family: 'IBM Plex Sans', -apple-system, BlinkMacSystemFont, sans-serif;
        color: var(--text-primary);
    }

    .stApp {
        background-color: var(--bg-primary);
    }

    section[data-testid="stSidebar"] {
        background-color: #090e1a;
        border-right: 1px solid var(--border-subtle);
    }

    code, pre, .mono {
        font-family: 'JetBrains Mono', monospace;
    }

    .research-header {
        background: linear-gradient(135deg, #0f172a 0%, #162238 100%);
        border: 1px solid var(--border-subtle);
        border-left: 4px solid var(--accent-blue);
        border-radius: 8px;
        padding: 1.15rem 1.4rem;
        margin-bottom: 1.25rem;
    }

    .research-header h1 {
        font-size: 1.45rem;
        font-weight: 700;
        margin: 0 0 0.25rem 0;
        color: #f8fafc;
        letter-spacing: -0.01em;
    }

    .research-header p {
        font-size: 0.9rem;
        color: var(--text-muted);
        margin: 0;
    }

    .kpi-card {
        background-color: var(--bg-card);
        border: 1px solid var(--border-subtle);
        border-radius: 8px;
        padding: 0.95rem 1.1rem;
        margin-bottom: 0.75rem;
    }

    .kpi-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: var(--text-muted);
        margin-bottom: 0.25rem;
    }

    .kpi-value {
        font-size: 1.65rem;
        font-weight: 700;
        color: #f8fafc;
        line-height: 1.2;
    }

    .kpi-sub {
        font-size: 0.76rem;
        color: var(--text-muted);
        margin-top: 0.2rem;
    }

    .synthetic-banner {
        background-color: rgba(245, 158, 11, 0.12);
        border: 1px solid rgba(245, 158, 11, 0.45);
        border-left: 4px solid #f59e0b;
        color: #fde68a;
        border-radius: 6px;
        padding: 0.75rem 1rem;
        margin-bottom: 1rem;
        font-size: 0.88rem;
    }

    .science-note {
        background-color: rgba(56, 189, 248, 0.08);
        border: 1px solid rgba(56, 189, 248, 0.3);
        border-left: 4px solid #38bdf8;
        color: #bae6fd;
        border-radius: 6px;
        padding: 0.75rem 1rem;
        margin: 0.75rem 0;
        font-size: 0.86rem;
    }

    .badge-low {
        display: inline-block;
        padding: 2px 8px;
        border-radius: 4px;
        background: rgba(16, 185, 129, 0.18);
        color: #34d399;
        border: 1px solid rgba(16, 185, 129, 0.4);
        font-size: 0.78rem;
        font-weight: 600;
    }

    .badge-medium {
        display: inline-block;
        padding: 2px 8px;
        border-radius: 4px;
        background: rgba(245, 158, 11, 0.18);
        color: #fbbf24;
        border: 1px solid rgba(245, 158, 11, 0.4);
        font-size: 0.78rem;
        font-weight: 600;
    }

    .badge-high {
        display: inline-block;
        padding: 2px 8px;
        border-radius: 4px;
        background: rgba(239, 68, 68, 0.18);
        color: #f87171;
        border: 1px solid rgba(239, 68, 68, 0.4);
        font-size: 0.78rem;
        font-weight: 600;
    }

    div[data-testid="stMetricValue"] {
        font-size: 1.5rem;
    }
</style>
"""


def inject_academic_css() -> None:
    """Apply dark navy/charcoal academic theme styles."""
    st.markdown(ACADEMIC_CSS, unsafe_allow_html=True)


def render_page_header(title: str, subtitle: str) -> None:
    """Render standardized academic section banner."""
    st.markdown(
        f"""
        <div class="research-header">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_synthetic_notice(is_synthetic: bool, dataset_name: str = "") -> None:
    """Display an explicit warning whenever synthetic demonstration data is active."""
    if is_synthetic:
        st.markdown(
            f"""
            <div class="synthetic-banner">
                <strong>Synthetic Demonstration Data Active ({dataset_name or 'Synthetic Demo'}):</strong>
                Metrics and predictions shown here are generated from a clearly labelled synthetic telemetry
                dataset for offline demonstration and pipeline verification. They do not represent real-world
                OpTC, LANL, or CSE-CIC-IDS2018 experimental results.
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_kpi_card(label: str, value: str, subtext: str = "", accent_color: str = "#38bdf8") -> None:
    """Render a clean KPI card."""
    st.markdown(
        f"""
        <div class="kpi-card" style="border-top: 2px solid {accent_color};">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{subtext}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
