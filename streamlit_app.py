"""Root Streamlit Community Cloud entrypoint for Explainable AI APT Detection."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("NUMBA_DISABLE_JIT", "1")

APP_ROOT = Path(__file__).resolve().parent / "apt_detection_xai"
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from app.dashboard import configure_page, main

configure_page()
main()
