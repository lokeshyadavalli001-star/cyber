"""SQLite persistence layer for datasets, experiments, detection sessions, and event history.

Stores structured detection summaries, experiment configurations, and model
metadata while avoiding storage of unnecessary raw packet or payload data.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from src.config import DB_PATH


class DatabaseManager:
    """Thread-safe SQLite helper using short-lived connections per operation."""

    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def initialize_schema(self) -> None:
        """Create required tables if they do not exist."""
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS datasets (
                    dataset_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    adapter_type TEXT NOT NULL,
                    row_count INTEGER NOT NULL,
                    feature_count INTEGER NOT NULL,
                    is_synthetic INTEGER NOT NULL DEFAULT 0,
                    notes TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS experiments (
                    experiment_id TEXT PRIMARY KEY,
                    dataset_name TEXT NOT NULL,
                    is_synthetic INTEGER NOT NULL DEFAULT 0,
                    model_type TEXT NOT NULL,
                    rf_config_json TEXT NOT NULL,
                    prep_config_json TEXT NOT NULL,
                    metrics_json TEXT NOT NULL,
                    cv_json TEXT,
                    ablation_json TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS detection_sessions (
                    session_id TEXT PRIMARY KEY,
                    dataset_name TEXT NOT NULL,
                    is_synthetic INTEGER NOT NULL DEFAULT 0,
                    total_events INTEGER NOT NULL,
                    benign_count INTEGER NOT NULL,
                    suspicious_count INTEGER NOT NULL,
                    malicious_count INTEGER NOT NULL,
                    high_risk_count INTEGER NOT NULL,
                    medium_risk_count INTEGER NOT NULL,
                    low_risk_count INTEGER NOT NULL,
                    summary_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS detection_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    event_id TEXT NOT NULL,
                    event_timestamp TEXT,
                    host_id TEXT,
                    user_id TEXT,
                    predicted_class TEXT NOT NULL,
                    true_label TEXT,
                    original_label TEXT,
                    probabilities_json TEXT NOT NULL,
                    threat_confidence REAL NOT NULL,
                    risk_score REAL NOT NULL,
                    severity_level TEXT NOT NULL,
                    apt_stages_json TEXT NOT NULL,
                    top_shap_json TEXT NOT NULL,
                    explanation TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES detection_sessions(session_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_detection_events_session ON detection_events(session_id);
                CREATE INDEX IF NOT EXISTS idx_detection_events_severity ON detection_events(severity_level);
                CREATE INDEX IF NOT EXISTS idx_detection_events_pred ON detection_events(predicted_class);
                """
            )

    @staticmethod
    def _now_iso() -> str:
        return datetime.now(timezone.utc).isoformat()

    def record_dataset(
        self,
        name: str,
        adapter_type: str,
        row_count: int,
        feature_count: int,
        is_synthetic: bool,
        notes: str = "",
    ) -> str:
        dataset_id = f"ds_{uuid.uuid4().hex[:12]}"
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO datasets (dataset_id, name, adapter_type, row_count, feature_count, is_synthetic, notes, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (dataset_id, name, adapter_type, int(row_count), int(feature_count), int(is_synthetic), notes, self._now_iso()),
            )
        return dataset_id

    def record_experiment(self, metadata: Dict[str, Any]) -> str:
        exp_id = f"exp_{uuid.uuid4().hex[:12]}"
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO experiments (
                    experiment_id, dataset_name, is_synthetic, model_type,
                    rf_config_json, prep_config_json, metrics_json, cv_json, ablation_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    exp_id,
                    metadata.get("dataset_name", "Unknown Dataset"),
                    int(bool(metadata.get("is_synthetic", False))),
                    "RandomForestClassifier",
                    json.dumps(metadata.get("rf_config", {})),
                    json.dumps(metadata.get("preprocessing_config", {})),
                    json.dumps(metadata.get("evaluation_metrics", {})),
                    json.dumps(metadata.get("cross_validation", {})),
                    json.dumps(metadata.get("ablation_results", [])),
                    metadata.get("trained_at_utc", self._now_iso()),
                ),
            )
        return exp_id

    def save_detection_session(
        self,
        dataset_name: str,
        summary: Dict[str, Any],
        predictions: List[Dict[str, Any]],
    ) -> str:
        session_id = f"sess_{uuid.uuid4().hex[:12]}"
        now = self._now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO detection_sessions (
                    session_id, dataset_name, is_synthetic, total_events,
                    benign_count, suspicious_count, malicious_count,
                    high_risk_count, medium_risk_count, low_risk_count,
                    summary_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    dataset_name,
                    int(bool(summary.get("is_synthetic", False))),
                    int(summary.get("total_events", len(predictions))),
                    int(summary.get("benign_count", 0)),
                    int(summary.get("suspicious_count", 0)),
                    int(summary.get("malicious_count", 0)),
                    int(summary.get("high_risk_count", 0)),
                    int(summary.get("medium_risk_count", 0)),
                    int(summary.get("low_risk_count", 0)),
                    json.dumps(summary),
                    now,
                ),
            )

            event_rows = [
                (
                    session_id,
                    str(item.get("event_id", "")),
                    item.get("timestamp"),
                    item.get("host_id"),
                    item.get("user_id"),
                    str(item.get("predicted_class", "Suspicious")),
                    item.get("true_label"),
                    item.get("original_label"),
                    json.dumps(item.get("class_probabilities", {})),
                    float(item.get("threat_confidence", 0.0)),
                    float(item.get("risk_score", 0.0)),
                    str(item.get("severity_level", "Low")),
                    json.dumps(item.get("apt_stages", [])),
                    json.dumps(item.get("top_contributing_features", [])),
                    str(item.get("human_readable_explanation", "")),
                    now,
                )
                for item in predictions
            ]
            conn.executemany(
                """
                INSERT INTO detection_events (
                    session_id, event_id, event_timestamp, host_id, user_id,
                    predicted_class, true_label, original_label, probabilities_json,
                    threat_confidence, risk_score, severity_level, apt_stages_json,
                    top_shap_json, explanation, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                event_rows,
            )
        return session_id

    def list_sessions(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM detection_sessions ORDER BY created_at DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        results: List[Dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            d["is_synthetic"] = bool(d["is_synthetic"])
            d["summary"] = json.loads(d.pop("summary_json", "{}"))
            results.append(d)
        return results

    def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM detection_sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        if row is None:
            return None
        d = dict(row)
        d["is_synthetic"] = bool(d["is_synthetic"])
        d["summary"] = json.loads(d.pop("summary_json", "{}"))
        return d

    def query_events(
        self,
        session_id: Optional[str] = None,
        predicted_class: Optional[str] = None,
        severity_level: Optional[str] = None,
        search_text: Optional[str] = None,
        limit: int = 500,
    ) -> List[Dict[str, Any]]:
        clauses = []
        params: List[Any] = []
        if session_id:
            clauses.append("session_id = ?")
            params.append(session_id)
        if predicted_class and predicted_class != "All":
            clauses.append("predicted_class = ?")
            params.append(predicted_class)
        if severity_level and severity_level != "All":
            clauses.append("severity_level = ?")
            params.append(severity_level)
        if search_text:
            like = f"%{search_text}%"
            clauses.append(
                "(event_id LIKE ? OR COALESCE(host_id, '') LIKE ? OR COALESCE(user_id, '') LIKE ? OR explanation LIKE ?)"
            )
            params.extend([like, like, like, like])

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM detection_events {where_sql} ORDER BY id DESC LIMIT ?"
        params.append(int(limit))

        with self._connect() as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()

        results: List[Dict[str, Any]] = []
        for r in rows:
            results.append(
                {
                    "id": r["id"],
                    "session_id": r["session_id"],
                    "event_id": r["event_id"],
                    "timestamp": r["event_timestamp"],
                    "host_id": r["host_id"],
                    "user_id": r["user_id"],
                    "predicted_class": r["predicted_class"],
                    "true_label": r["true_label"],
                    "original_label": r["original_label"],
                    "class_probabilities": json.loads(r["probabilities_json"]),
                    "threat_confidence": r["threat_confidence"],
                    "risk_score": r["risk_score"],
                    "severity_level": r["severity_level"],
                    "apt_stages": json.loads(r["apt_stages_json"]),
                    "top_contributing_features": json.loads(r["top_shap_json"]),
                    "human_readable_explanation": r["explanation"],
                    "created_at": r["created_at"],
                }
            )
        return results

    def list_experiments(self, limit: int = 25) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM experiments ORDER BY created_at DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        out: List[Dict[str, Any]] = []
        for r in rows:
            out.append(
                {
                    "experiment_id": r["experiment_id"],
                    "dataset_name": r["dataset_name"],
                    "is_synthetic": bool(r["is_synthetic"]),
                    "model_type": r["model_type"],
                    "rf_config": json.loads(r["rf_config_json"]),
                    "prep_config": json.loads(r["prep_config_json"]),
                    "metrics": json.loads(r["metrics_json"]),
                    "cv": json.loads(r["cv_json"] or "{}"),
                    "ablation": json.loads(r["ablation_json"] or "[]"),
                    "created_at": r["created_at"],
                }
            )
        return out
