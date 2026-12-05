"""Tests for SQLite DatabaseManager and FastAPI REST endpoints."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from backend import api as api_module
from backend.database import DatabaseManager
from src.datasets import generate_synthetic_apt_dataset


def test_database_crud_and_filtering(tmp_path: Path) -> None:
    db = DatabaseManager(db_path=tmp_path / "test_apt.db")
    ds_id = db.record_dataset("Demo", "synthetic_demo", 100, 15, True, "notes")
    assert ds_id.startswith("ds_")

    summary = {
        "total_events": 2,
        "benign_count": 1,
        "suspicious_count": 0,
        "malicious_count": 1,
        "high_risk_count": 1,
        "medium_risk_count": 0,
        "low_risk_count": 1,
        "is_synthetic": True,
    }
    preds = [
        {
            "event_id": "EVT-1",
            "timestamp": "2026-01-10T10:00:00Z",
            "host_id": "WS-001",
            "user_id": "user_001",
            "predicted_class": "Benign",
            "true_label": "Benign",
            "original_label": "BENIGN",
            "class_probabilities": {"Benign": 0.9, "Suspicious": 0.08, "Malicious": 0.02},
            "threat_confidence": 0.9,
            "risk_score": 12.0,
            "severity_level": "Low",
            "apt_stages": [],
            "top_contributing_features": [{"feature": "bytes_sent", "feature_value": 500, "shap_value": -0.2}],
            "human_readable_explanation": "Baseline normal activity.",
        },
        {
            "event_id": "EVT-2",
            "timestamp": "2026-01-10T10:05:00Z",
            "host_id": "WS-045",
            "user_id": "user_042",
            "predicted_class": "Malicious",
            "true_label": "Malicious",
            "original_label": "APT_LATERAL",
            "class_probabilities": {"Benign": 0.05, "Suspicious": 0.15, "Malicious": 0.80},
            "threat_confidence": 0.80,
            "risk_score": 84.5,
            "severity_level": "High",
            "apt_stages": ["Lateral Movement Indicators"],
            "top_contributing_features": [{"feature": "lateral_smb_rdp_count", "feature_value": 5, "shap_value": 0.31}],
            "human_readable_explanation": "Elevated lateral SMB/RDP count.",
        },
    ]
    sess_id = db.save_detection_session("Synthetic Test", summary, preds)
    sessions = db.list_sessions()
    assert len(sessions) == 1
    assert sessions[0]["session_id"] == sess_id

    high_only = db.query_events(session_id=sess_id, severity_level="High")
    assert len(high_only) == 1
    assert high_only[0]["event_id"] == "EVT-2"

    search_hit = db.query_events(search_text="WS-045")
    assert len(search_hit) == 1


def test_fastapi_endpoints_end_to_end(tmp_path: Path, monkeypatch) -> None:
    test_db = DatabaseManager(db_path=tmp_path / "api_test.db")
    monkeypatch.setattr(api_module, "db", test_db)

    client = TestClient(api_module.app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_ds = client.get("/datasets/status")
    assert r_ds.status_code == 200
    assert "optc" in r_ds.json()["datasets"]

    # Run demo detection (trains baseline automatically if not present)
    r_demo = client.post("/detect/demo", json={"max_rows": 40, "dataset_name": "API Demo Test"})
    assert r_demo.status_code == 200
    demo_payload = r_demo.json()
    session_id = demo_payload["session_id"]
    assert demo_payload["summary"]["total_events"] == 40

    # Upload CSV detection
    csv_df = generate_synthetic_apt_dataset(n_samples=25, random_state=99)
    csv_bytes = csv_df.to_csv(index=False).encode("utf-8")
    r_up = client.post(
        "/detect/upload",
        files={"file": ("uploaded_demo.csv", csv_bytes, "text/csv")},
        data={"dataset_hint": "synthetic_demo"},
    )
    assert r_up.status_code == 200
    assert r_up.json()["summary"]["total_events"] == 25

    # Local SHAP explanation endpoint
    row_dict = csv_df.iloc[0].dropna().to_dict()
    r_exp = client.post("/explain/local", json={"event_record": row_dict})
    assert r_exp.status_code == 200
    assert "human_readable_explanation" in r_exp.json()

    # History & reports endpoints
    r_hist = client.get("/history/sessions")
    assert r_hist.status_code == 200
    assert len(r_hist.json()["sessions"]) >= 2

    r_csv = client.get(f"/reports/{session_id}/csv")
    assert r_csv.status_code == 200
    assert "text/csv" in r_csv.headers["content-type"]

    r_pdf = client.get(f"/reports/{session_id}/pdf")
    assert r_pdf.status_code == 200
    assert r_pdf.content.startswith(b"%PDF")
