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
    train_all_models: bool = Field(default=True)
    regenerate_synthetic: bool = Field(default=False)
    n_samples: int = Field(default=2400, ge=300, le=10000)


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


class BenchmarkRunRequest(BaseModel):
    attack_key: str = Field(default="portmap")
    model_keys: Optional[List[str]] = Field(default=None)
    lime_num_samples: int = Field(default=300, ge=50, le=5000)


class BenchmarkExplainRequest(BaseModel):
    attack_key: str = Field(default="portmap")
    model_key: str = Field(default="xgboost")
    feature_subset_label: str = Field(default="Top 10")
    sample_offset: int = Field(default=0, ge=0, le=500)
    lime_num_samples: int = Field(default=1500, ge=100, le=5000)
