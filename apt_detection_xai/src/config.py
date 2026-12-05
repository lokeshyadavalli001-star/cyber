"""Central configuration for the Explainable AI APT Detection system."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
APP_DIR: Path = PROJECT_ROOT / "app"
BACKEND_DIR: Path = PROJECT_ROOT / "backend"
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
SAMPLE_DATA_DIR: Path = DATA_DIR / "sample"
MODELS_DIR: Path = PROJECT_ROOT / "models"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
DB_PATH: Path = BACKEND_DIR / "apt_detection.db"

DEFAULT_RF_MODEL_PATH: Path = MODELS_DIR / "random_forest.pkl"
DEFAULT_PREPROCESSING_PATH: Path = MODELS_DIR / "preprocessing.pkl"
DEFAULT_METADATA_PATH: Path = MODELS_DIR / "model_metadata.json"

CLASS_NAMES: List[str] = ["Benign", "Suspicious", "Malicious"]
LABEL_TO_ID: Dict[str, int] = {name: idx for idx, name in enumerate(CLASS_NAMES)}
ID_TO_LABEL: Dict[int, str] = {idx: name for idx, name in enumerate(CLASS_NAMES)}

DEFAULT_RANDOM_STATE: int = 42

# Identifier / leakage columns excluded from model training features
NON_FEATURE_COLUMNS: List[str] = [
    "event_id",
    "timestamp",
    "host_id",
    "user_id",
    "src_ip",
    "dst_ip",
    "campaign_id",
    "label",
    "original_label",
    "attack_category",
    "dataset_source",
    "is_synthetic",
]

# Logical feature groups used for ablation studies and APT interpretation
FEATURE_GROUPS: Dict[str, List[str]] = {
    "network": [
        "protocol",
        "src_port",
        "dst_port",
        "connection_duration_sec",
        "bytes_sent",
        "bytes_received",
        "packet_count",
        "connection_frequency_per_min",
        "external_ip_flag",
        "dns_query_entropy",
        "bytes_ratio",
        "bytes_per_packet",
    ],
    "authentication": [
        "failed_auth_count",
        "unusual_login_hour_flag",
        "auth_failure_rate",
    ],
    "endpoint_privilege_persistence": [
        "privilege_escalation_attempts",
        "process_spawn_count",
        "parent_child_anomaly_score",
        "registry_or_service_mod_count",
        "file_access_frequency",
    ],
    "lateral_movement": [
        "lateral_smb_rdp_count",
        "is_privileged_port",
    ],
    "temporal_behavioural": [
        "hour_of_day",
        "is_off_hours",
        "inter_event_interval_sec",
        "session_event_burst",
    ],
}


@dataclass
class RandomForestConfig:
    """Configuration for Random Forest training."""

    n_estimators: int = 200
    max_depth: int | None = 16
    min_samples_split: int = 5
    min_samples_leaf: int = 2
    class_weight: str | None = "balanced_subsample"
    random_state: int = DEFAULT_RANDOM_STATE
    n_jobs: int = -1


@dataclass
class RiskScoringConfig:
    """Transparent, configurable weights for heuristic threat risk scoring (0-100).

    Note: The resulting risk score is an operational prioritization score,
    NOT a statistically calibrated probability.
    """

    weight_model_probability: float = 0.45
    weight_shap_magnitude: float = 0.25
    weight_apt_indicators: float = 0.20
    weight_event_frequency: float = 0.10
    low_threshold: float = 35.0
    high_threshold: float = 70.0
    severity_labels: Dict[str, str] = field(
        default_factory=lambda: {
            "Low": "Normal or low-risk activity",
            "Medium": "Suspicious activity requiring investigation",
            "High": "Strong malicious indicators requiring analyst attention",
        }
    )


def ensure_directories() -> None:
    """Create required project directories if they do not exist."""
    for directory in (
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        SAMPLE_DATA_DIR,
        MODELS_DIR,
        REPORTS_DIR,
        BACKEND_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
