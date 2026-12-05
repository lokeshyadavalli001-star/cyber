"""Random Forest model training, experiment tracking, CV, and ablation runner."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from .config import (
    DEFAULT_METADATA_PATH,
    DEFAULT_PREPROCESSING_PATH,
    DEFAULT_RANDOM_STATE,
    DEFAULT_RF_MODEL_PATH,
    RandomForestConfig,
    ensure_directories,
)
from .datasets import adapt_dataset, load_or_create_demo_dataset
from .evaluation import evaluate_classifier, run_ablation_study, run_cross_validation
from .explainability import SHAPExplainerService
from .preprocessing import CybersecurityPreprocessor, PreprocessingConfig


def train_pipeline(
    df: Optional[pd.DataFrame] = None,
    dataset_name: str = "Synthetic APT Demonstration Dataset",
    dataset_hint: Optional[str] = None,
    rf_config: Optional[RandomForestConfig] = None,
    prep_config: Optional[PreprocessingConfig] = None,
    run_cv: bool = True,
    run_ablation: bool = True,
    save_artifacts: bool = True,
    model_path: Path = DEFAULT_RF_MODEL_PATH,
    prep_path: Path = DEFAULT_PREPROCESSING_PATH,
    metadata_path: Path = DEFAULT_METADATA_PATH,
) -> Dict[str, Any]:
    """Train Random Forest end-to-end with leakage-safe splitting, SMOTE, SHAP, and evaluation."""
    ensure_directories()
    rf_cfg = rf_config or RandomForestConfig()
    prep_cfg = prep_config or PreprocessingConfig(random_state=rf_cfg.random_state)

    if df is None:
        raw_df = load_or_create_demo_dataset()
    else:
        raw_df = df.copy()

    adapted_df, adapter_meta = adapt_dataset(raw_df, dataset_hint=dataset_hint)
    if "label" not in adapted_df.columns:
        raise ValueError(
            "Training requires a ground-truth label column (e.g., `label`, `Label`, `attack_cat`, `redteam`)."
        )

    cleaned_df, clean_stats = CybersecurityPreprocessor.clean_dataframe(
        adapted_df, drop_duplicates=prep_cfg.drop_duplicates
    )

    preprocessor = CybersecurityPreprocessor(prep_cfg)
    train_df, test_df, split_report = preprocessor.split_data(cleaned_df, target_col="label")

    preprocessor.fit(train_df, target_col="label")
    X_train_raw = preprocessor.transform_dataframe(train_df)
    y_train_raw = preprocessor.encode_labels(train_df["label"])

    X_test = preprocessor.transform_dataframe(test_df)
    y_test = preprocessor.encode_labels(test_df["label"])

    # Handle class imbalance strictly on training fold
    X_train_res, y_train_res, resampling_report = preprocessor.apply_resampling(X_train_raw, y_train_raw)

    rf_model = RandomForestClassifier(
        n_estimators=rf_cfg.n_estimators,
        max_depth=rf_cfg.max_depth,
        min_samples_split=rf_cfg.min_samples_split,
        min_samples_leaf=rf_cfg.min_samples_leaf,
        class_weight=rf_cfg.class_weight,
        random_state=rf_cfg.random_state,
        n_jobs=rf_cfg.n_jobs,
    )
    rf_model.fit(X_train_res, y_train_res)

    eval_metrics = evaluate_classifier(
        rf_model,
        X_test,
        y_test,
        class_names=preprocessor.classes_,
        calibration_applied=False,
    )

    # Feature importances from Gini impurity reduction
    rf_importances = [
        {"feature": fname, "importance": float(imp)}
        for fname, imp in zip(preprocessor.selected_feature_names_, rf_model.feature_importances_)
    ]
    rf_importances.sort(key=lambda x: x["importance"], reverse=True)

    cv_results: Dict[str, Any] = {"performed": False, "reason": "Disabled"}
    if run_cv:
        group_col = split_report.get("group_column")
        groups = train_df[group_col] if group_col and group_col in train_df.columns else None
        cv_estimator = RandomForestClassifier(
            n_estimators=min(100, rf_cfg.n_estimators),
            max_depth=rf_cfg.max_depth,
            min_samples_split=rf_cfg.min_samples_split,
            min_samples_leaf=rf_cfg.min_samples_leaf,
            class_weight=rf_cfg.class_weight,
            random_state=rf_cfg.random_state,
            n_jobs=rf_cfg.n_jobs,
        )
        cv_results = run_cross_validation(
            cv_estimator,
            X_train_raw,
            y_train_raw,
            groups=groups,
            n_splits=5,
            random_state=rf_cfg.random_state,
        )

    ablation_results = []
    if run_ablation and len(preprocessor.selected_feature_names_) >= 3:
        ablation_est = RandomForestClassifier(
            n_estimators=min(100, rf_cfg.n_estimators),
            max_depth=rf_cfg.max_depth,
            min_samples_split=rf_cfg.min_samples_split,
            min_samples_leaf=rf_cfg.min_samples_leaf,
            class_weight=rf_cfg.class_weight,
            random_state=rf_cfg.random_state,
            n_jobs=rf_cfg.n_jobs,
        )
        ablation_results = run_ablation_study(
            ablation_est,
            X_train_res,
            y_train_res,
            X_test,
            y_test,
            class_names=preprocessor.classes_,
        )

    # Compute global SHAP summary on test split for research inspection
    shap_service = SHAPExplainerService(
        model=rf_model,
        class_names=preprocessor.classes_,
        feature_names=preprocessor.selected_feature_names_,
    )
    global_shap = shap_service.explain_global(
        X_test,
        max_samples=min(250, len(X_test)),
        generate_plots=True,
    )

    is_synthetic = bool(adapted_df.get("is_synthetic", pd.Series([False])).astype(bool).any())

    metadata: Dict[str, Any] = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_name": dataset_name,
        "adapter_metadata": adapter_meta,
        "is_synthetic": is_synthetic,
        "cleaning_stats": clean_stats,
        "split_report": split_report,
        "resampling_report": resampling_report,
        "rf_config": asdict(rf_cfg),
        "preprocessing_config": asdict(prep_cfg),
        "selected_features": preprocessor.selected_feature_names_,
        "engineered_features": preprocessor.engineered_columns_,
        "class_names": preprocessor.classes_,
        "evaluation_metrics": eval_metrics,
        "rf_feature_importances": rf_importances,
        "cross_validation": cv_results,
        "ablation_results": ablation_results,
        "global_shap_rankings": global_shap["feature_rankings"],
        "global_shap_base_values": global_shap["base_values"],
        "global_shap_beeswarm_points": global_shap["beeswarm_points"],
        "global_shap_plots": global_shap["plots"],
        "global_shap_note": global_shap["scientific_note"],
    }

    if save_artifacts:
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(rf_model, model_path)
        preprocessor.save(prep_path)
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return {
        "model": rf_model,
        "preprocessor": preprocessor,
        "metadata": metadata,
        "X_test": X_test,
        "y_test": y_test,
        "test_df": test_df,
    }


if __name__ == "__main__":
    result = train_pipeline()
    metrics = result["metadata"]["evaluation_metrics"]
    print("Training complete.")
    print(f"Dataset: {result['metadata']['dataset_name']} (synthetic={result['metadata']['is_synthetic']})")
    print(f"Accuracy: {metrics['accuracy']:.4f} | Macro F1: {metrics['f1_macro']:.4f} | ROC-AUC: {metrics['roc_auc_macro']}")
