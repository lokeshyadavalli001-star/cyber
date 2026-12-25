"""Unified launcher starting FastAPI backend and Streamlit research dashboard."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("NUMBA_DISABLE_JIT", "1")
import httpx

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.main import initialize_system


def wait_for_api(url: str, timeout_sec: float = 25.0) -> bool:
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        try:
            r = httpx.get(f"{url}/health", timeout=1.5)
            if r.status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


def main() -> None:
    print("[1/3] Initializing workspace, SQLite database, and baseline ML + DL models...")
    initialize_system(force_retrain=False)

    api_host = os.environ.get("APT_API_HOST", "127.0.0.1")
    api_port = os.environ.get("APT_API_PORT", "8000")
    ui_port = os.environ.get("APT_UI_PORT", "8501")
    api_url = f"http://{api_host}:{api_port}"

    env = os.environ.copy()
    env["PYTHONPATH"] = str(PROJECT_ROOT)
    env["APT_API_URL"] = api_url
    env.setdefault("NUMBA_DISABLE_JIT", "1")

    print(f"[2/3] Starting FastAPI REST API at {api_url} ...")
    api_proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "backend.api:app",
            "--host",
            api_host,
            "--port",
            api_port,
        ],
        cwd=str(PROJECT_ROOT),
        env=env,
    )

    if wait_for_api(api_url):
        print(f"      FastAPI healthy at {api_url}/docs")
    else:
        print("      Warning: FastAPI health check timed out; Streamlit will use in-process fallback if needed.")

    print(f"[3/3] Starting Streamlit Research Dashboard at http://localhost:{ui_port} ...")
    ui_proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(PROJECT_ROOT / "app" / "dashboard.py"),
            "--server.port",
            ui_port,
        ],
        cwd=str(PROJECT_ROOT),
        env=env,
    )

    try:
        ui_proc.wait()
    except KeyboardInterrupt:
        print("\nShutting down services...")
    finally:
        for proc in (ui_proc, api_proc):
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()


if __name__ == "__main__":
    main()
