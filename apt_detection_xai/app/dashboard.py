"""Main Streamlit research dashboard entrypoint."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("NUMBA_DISABLE_JIT", "1")
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from app.components.service_client import BackendClient
from app.components.styling import inject_academic_css
from app.views import (
    apt_analysis,
    detection,
    explainability,
    history,
    overview,
    performance,
    research,
)

st.set_page_config(
    page_title="APT Detection XAI | Random Forest, SHAP & LIME",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_academic_css()

PAGES = {
    "1. Overview Dashboard": overview,
    "2. Threat Detection": detection,
    "3. Explainable AI (SHAP)": explainability,
    "4. APT Behaviour Analysis": apt_analysis,
    "5. Model Performance": performance,
    "6. Detection History": history,
    "7. Research & About": research,
}


def main() -> None:
    client = BackendClient()

    with st.sidebar:
        st.markdown("### APT Detection XAI")
        st.caption("Explainable ML & DL Threat Analysis")
        st.markdown("---")

        selection = st.radio(
            "Navigation",
            list(PAGES.keys()),
            key="nav_page",
            label_visibility="collapsed",
        )

    page_module = PAGES[selection]
    page_module.render(client)


if __name__ == "__main__":
    main()
