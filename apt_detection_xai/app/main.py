"""Application initialization and CLI orchestration module."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("NUMBA_DISABLE_JIT", "1")
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.database import DatabaseManager
from src.config import DEFAULT_METADATA_PATH, DEFAULT_RF_MODEL_PATH, ensure_directories
from src.datasets import generate_synthetic_apt_dataset, load_or_create_demo_dataset
from src.train import train_pipeline


def initialize_system(force_retrain: bool = False) -> None:
    """Ensure directories, SQLite schema, sample demo dataset, and baseline model exist."""
    ensure_directories()
    db = DatabaseManager()
    if force_retrain:
        generate_synthetic_apt_dataset(save_to_sample_dir=True)
    else:
        load_or_create_demo_dataset()

    if force_retrain or not DEFAULT_RF_MODEL_PATH.exists() or not DEFAULT_METADATA_PATH.exists():
        res = train_pipeline(
            dataset_name="Synthetic APT Demonstration Dataset",
            dataset_hint="synthetic_demo",
            run_cv=True,
            run_ablation=True,
            train_all_models=True,
            save_artifacts=True,
        )
        db.record_experiment(res["metadata"])


if __name__ == "__main__":
    initialize_system(force_retrain="--retrain" in sys.argv)
    print("System initialization complete.")
