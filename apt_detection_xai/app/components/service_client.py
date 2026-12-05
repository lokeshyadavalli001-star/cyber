"""Backend client connecting Streamlit dashboard to FastAPI REST API (with in-process fallback)."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import httpx
import pandas as pd

from backend import api as backend_api
from backend.schemas import DemoDetectRequest, LocalExplainRequest, TrainRequest
from src.datasets import load_structured_file
from src.predict import ThreatDetectionPipeline
from src.preprocessing import PreprocessingConfig
from src.config import RandomForestConfig
from src.train import train_pipeline


API_BASE_URL = os.environ.get("APT_API_URL", "http://127.0.0.1:8000").rstrip("/")


class BackendClient:
    """Unified client that talks to FastAPI over HTTP when running, or directly in-process."""

    def __init__(self, base_url: str = API_BASE_URL) -> None:
        self.base_url = base_url

    def _api_reachable(self) -> bool:
        try:
            resp = httpx.get(f"{self.base_url}/health", timeout=1.5)
            return resp.status_code == 200
        except Exception:
            return False

    def get_health(self) -> Dict[str, Any]:
        if self._api_reachable():
            return httpx.get(f"{self.base_url}/health", timeout=5.0).json()
        return backend_api.health_check().model_dump()

    def get_datasets_status(self) -> Dict[str, Any]:
        if self._api_reachable():
            return httpx.get(f"{self.base_url}/datasets/status", timeout=10.0).json()
        return backend_api.datasets_status()

    def get_model_status(self) -> Dict[str, Any]:
        if self._api_reachable():
            return httpx.get(f"{self.base_url}/model/status", timeout=60.0).json()
        return backend_api.model_status()

    def train_model(self, params: Dict[str, Any]) -> Dict[str, Any]:
        if self._api_reachable():
            resp = httpx.post(f"{self.base_url}/train", json=params, timeout=180.0)
            resp.raise_for_status()
            return resp.json()
        req = TrainRequest(**params)
        return backend_api.train_model(req)

    def train_uploaded_dataset(
        self,
        file_bytes: bytes,
        filename: str,
        dataset_hint: Optional[str],
        n_estimators: int,
        max_depth: Optional[int],
        split_strategy: str,
        use_smote: bool,
    ) -> Dict[str, Any]:
        if self._api_reachable():
            files = {"file": (filename, file_bytes)}
            data = {
                "n_estimators": str(n_estimators),
                "split_strategy": split_strategy,
                "use_smote": str(use_smote).lower(),
            }
            if max_depth is not None:
                data["max_depth"] = str(max_depth)
            if dataset_hint:
                data["dataset_hint"] = dataset_hint
            resp = httpx.post(f"{self.base_url}/train/upload", files=files, data=data, timeout=180.0)
            resp.raise_for_status()
            return resp.json()

        df = load_structured_file(file_bytes, filename=filename)
        rf_cfg = RandomForestConfig(n_estimators=n_estimators, max_depth=max_depth)
        prep_cfg = PreprocessingConfig(split_strategy=split_strategy, use_smote=use_smote)
        res = train_pipeline(
            df=df,
            dataset_name=filename,
            dataset_hint=dataset_hint,
            rf_config=rf_cfg,
            prep_config=prep_cfg,
            run_cv=True,
            run_ablation=True,
            save_artifacts=True,
        )
        exp_id = backend_api.db.record_experiment(res["metadata"])
        return {"experiment_id": exp_id, "metadata": res["metadata"]}

    def detect_demo(self, max_rows: int = 300) -> Dict[str, Any]:
        if self._api_reachable():
            resp = httpx.post(
                f"{self.base_url}/detect/demo",
                json={"max_rows": max_rows, "dataset_name": "Synthetic APT Demonstration Dataset"},
                timeout=120.0,
            )
            resp.raise_for_status()
            return resp.json()
        return backend_api.detect_demo(DemoDetectRequest(max_rows=max_rows))

    def detect_uploaded(
        self,
        file_bytes: bytes,
        filename: str,
        dataset_hint: Optional[str] = None,
    ) -> Dict[str, Any]:
        if self._api_reachable():
            files = {"file": (filename, file_bytes)}
            data = {"dataset_hint": dataset_hint} if dataset_hint else {}
            resp = httpx.post(f"{self.base_url}/detect/upload", files=files, data=data, timeout=120.0)
            resp.raise_for_status()
            return resp.json()

        pipeline = backend_api._get_pipeline()
        df = load_structured_file(file_bytes, filename=filename)
        output = pipeline.predict_batch(df, dataset_hint=dataset_hint, compute_shap=True)
        session_id = backend_api.db.save_detection_session(
            dataset_name=filename,
            summary=output["summary"],
            predictions=output["predictions"],
        )
        return {
            "session_id": session_id,
            "summary": output["summary"],
            "predictions": output["predictions"],
            "apt_analysis": {
                "stage_definitions": output["apt_analysis"]["stage_definitions"],
                "stage_counts": output["apt_analysis"]["stage_counts"],
                "correlated_sequences": output["apt_analysis"]["correlated_sequences"],
                "timeline": output["apt_analysis"]["timeline"],
                "attribution_disclaimer": output["apt_analysis"]["attribution_disclaimer"],
            },
        }

    def explain_local_event(self, event_record: Dict[str, Any], target_class: Optional[str] = None) -> Dict[str, Any]:
        if self._api_reachable():
            resp = httpx.post(
                f"{self.base_url}/explain/local",
                json={"event_record": event_record, "target_class": target_class},
                timeout=60.0,
            )
            resp.raise_for_status()
            return resp.json()
        return backend_api.explain_local_event(
            LocalExplainRequest(event_record=event_record, target_class=target_class)
        )

    def get_sessions(self, limit: int = 50) -> List[Dict[str, Any]]:
        if self._api_reachable():
            return httpx.get(f"{self.base_url}/history/sessions", params={"limit": limit}, timeout=15.0).json()["sessions"]
        return backend_api.history_sessions(limit=limit)["sessions"]

    def get_events(
        self,
        session_id: Optional[str] = None,
        predicted_class: Optional[str] = None,
        severity_level: Optional[str] = None,
        search_text: Optional[str] = None,
        limit: int = 500,
    ) -> List[Dict[str, Any]]:
        if self._api_reachable():
            params: Dict[str, Any] = {"limit": limit}
            if session_id:
                params["session_id"] = session_id
            if predicted_class and predicted_class != "All":
                params["predicted_class"] = predicted_class
            if severity_level and severity_level != "All":
                params["severity_level"] = severity_level
            if search_text:
                params["search_text"] = search_text
            return httpx.get(f"{self.base_url}/history/events", params=params, timeout=20.0).json()["events"]
        return backend_api.history_events(
            session_id=session_id,
            predicted_class=predicted_class,
            severity_level=severity_level,
            search_text=search_text,
            limit=limit,
        )["events"]

    def get_experiments(self, limit: int = 25) -> List[Dict[str, Any]]:
        if self._api_reachable():
            return httpx.get(f"{self.base_url}/history/experiments", params={"limit": limit}, timeout=15.0).json()["experiments"]
        return backend_api.history_experiments(limit=limit)["experiments"]

    def download_csv_bytes(self, session_id: str) -> bytes:
        if self._api_reachable():
            resp = httpx.get(f"{self.base_url}/reports/{session_id}/csv", timeout=30.0)
            resp.raise_for_status()
            return resp.content
        return backend_api.download_session_csv(session_id).body

    def download_pdf_bytes(self, session_id: str) -> bytes:
        if self._api_reachable():
            resp = httpx.get(f"{self.base_url}/reports/{session_id}/pdf", timeout=30.0)
            resp.raise_for_status()
            return resp.content
        return backend_api.download_session_pdf(session_id).body
