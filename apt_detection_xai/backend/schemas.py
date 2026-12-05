"""Pydantic schemas for FastAPI request and response validation."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class TrainRequest(BaseModel):
    dataset_choice: str = Field(default="synthetic_demo", description="Dataset key or 'synthetic_demo'")
    n_estimators: int = Field(default=200, ge=10, le=1000)
    max_depth: Optional[int] = Field(default=16, ge=2, le=64)
    min_samples_split: int = Field(default=5, ge=2, le=50)
    min_samples_leaf: int = Field(default=2, ge=1, le=25)
    class_weight: Optional[str] = Field(default="balanced_subsample")
    split_strategy: str = Field(default="auto")
    use_smote: bool = Field(default=True)
    scale_numeric: bool = Field(default=False)
    random_state: int = Field(default=42)
    run_cv: bool = Field(default=True)
    run_ablation: bool = Field(default=True)


class DemoDetectRequest(BaseModel):
    max_rows: int = Field(default=300, ge=10, le=2400)
    dataset_name: str = Field(default="Synthetic APT Demonstration Dataset")


class LocalExplainRequest(BaseModel):
    event_record: Dict[str, Any]
    target_class: Optional[str] = Field(default=None)


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    database_path: str
    selected_features_count: int
