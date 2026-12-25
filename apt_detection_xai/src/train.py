"""Random Forest model training, experiment tracking, CV, and ablation runner."""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

os.environ.setdefault("NUMBA_DISABLE_JIT", "1")

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import MinMaxScaler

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
from .model_zoo import MODEL_SPECS, build_model
from .preprocessing import CybersecurityPreprocessor, PreprocessingConfig

try:
    from lime.lime_tabular import LimeTabularExplainer
    HAS_LIME = True
except Exception:
    HAS_LIME = False


def evaluate_all_models_on_split(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    class_names: List[str],
    random_state: int = DEFAULT_RANDOM_STATE,
    fast_dl_epochs: int = 14,
    lime_num_samples: int = 250,
) -> List[Dict[str, Any]]:
    """Train and evaluate all 26 ML + DL models on the exact same leakage-safe split,
    including per-class metrics, confusion matrix, SHAP, and LIME consistency.
    """
    scaler = MinMaxScaler()
    X_tr_sc = scaler.fit_transform(X_train.values)
    X_te_sc = scaler.transform(X_test.values)
    feat_names = list(X_train.columns)

    # Pick one representative non-benign (threat) test row for local SHAP + LIME comparison
    benign_idx = class_names.index("Benign") if "Benign" in class_names else 0
    threat_rows = np.where(y_test != benign_idx)[0]
    sample_idx = int(threat_rows[0]) if len(threat_rows) > 0 else 0
    x_sample_sc = X_te_sc[sample_idx]
    x_sample_raw = X_test.values[sample_idx]

    bg_k = min(15, len(X_tr_sc))
    rng = np.random.default_rng(random_state)
    bg_indices = rng.choice(len(X_tr_sc), size=bg_k, replace=False)
    bg_sc = X_tr_sc[bg_indices]
    bg_raw = X_train.values[bg_indices]

    lime_explainer = (
        LimeTabularExplainer(
            training_data=X_tr_sc,
            feature_names=feat_names,
            class_names=class_names,
            mode="classification",
            discretize_continuous=True,
            random_state=random_state,
        )
        if HAS_LIME
        else None
    )

    results: List[Dict[str, Any]] = []
    for spec in MODEL_SPECS:
        model, m_meta = build_model(spec.key, random_state=random_state, fast_dl_epochs=fast_dl_epochs)
        use_scaled = not m_meta["supports_treeshap"]
        X_tr_in = X_tr_sc if use_scaled else X_train.values
        X_te_in = X_te_sc if use_scaled else X_test.values
        x_row_in = x_sample_sc if use_scaled else x_sample_raw
        bg_in = bg_sc if use_scaled else bg_raw

        t0 = time.perf_counter()
        model.fit(X_tr_in, y_train)
        train_time_s = time.perf_counter() - t0

        t_inf = time.perf_counter()
        metrics = evaluate_classifier(
            model,
            X_te_in,
            y_test,
            class_names=class_names,
            calibration_applied=False,
        )
        infer_time_ms = ((time.perf_counter() - t_inf) / max(1, len(X_te_in))) * 1000.0

        # Predict target class for the local sample
        sample_proba = model.predict_proba(x_row_in.reshape(1, -1))[0]
        pred_cls_idx = int(np.argmax(sample_proba))

        # Local SHAP timing + top-5
        t_shap = time.perf_counter()
        shap_vec: Optional[np.ndarray] = None
        if m_meta["supports_treeshap"]:
            try:
                t_exp = shap.TreeExplainer(model)
                raw_sv = t_exp.shap_values(x_row_in.reshape(1, -1))
                if isinstance(raw_sv, list):
                    shap_vec = np.asarray(raw_sv[pred_cls_idx], dtype=float).reshape(-1)
                else:
                    arr = np.asarray(raw_sv, dtype=float)
                    if arr.ndim == 3:
                        shap_vec = arr[0, :, pred_cls_idx]
                    else:
                        shap_vec = arr.reshape(-1)
            except Exception:
                shap_vec = None

        if shap_vec is None:
            def _pred_target(arr: np.ndarray) -> np.ndarray:
                return model.predict_proba(arr)[:, pred_cls_idx]

            k_exp = shap.KernelExplainer(_pred_target, bg_in)
            raw_sv = k_exp.shap_values(x_row_in.reshape(1, -1), nsamples=48, silent=True)
            shap_vec = np.asarray(raw_sv, dtype=float).reshape(-1)

        shap_time_s = time.perf_counter() - t_shap
        shap_order = np.argsort(np.abs(shap_vec))[::-1]
        shap_top_5 = [
            {"feature": feat_names[i], "shap_value": round(float(shap_vec[i]), 5)}
            for i in shap_order[:5]
        ]

        # Local LIME timing + top-5
        t_lime = time.perf_counter()
        lime_top_5: List[Dict[str, Any]] = []
        if lime_explainer is not None:
            def _lime_pred_fn(arr: np.ndarray) -> np.ndarray:
                # LIME perturbs in scaled space; invert if model was trained unscaled
                inp = arr if use_scaled else scaler.inverse_transform(arr)
                return model.predict_proba(inp)

            l_exp = lime_explainer.explain_instance(
                x_sample_sc,
                _lime_pred_fn,
                labels=(pred_cls_idx,),
                num_features=min(5, len(feat_names)),
                num_samples=lime_num_samples,
            )
            for rule_str, wt in l_exp.as_list(label=pred_cls_idx):
                matched = next(
                    (fn for fn in sorted(feat_names, key=len, reverse=True) if fn in rule_str),
                    rule_str,
                )
                lime_top_5.append({"feature": matched, "rule": rule_str, "weight": round(float(wt), 5)})
        lime_time_s = time.perf_counter() - t_lime

        s_set = [c["feature"] for c in shap_top_5]
        l_set = [c["feature"] for c in lime_top_5]
        l_den = min(5, len(s_set), len(l_set))
        kappa = round(len([f for f in s_set if f in set(l_set)]) / l_den, 4) if l_den > 0 else 0.0

        results.append(
            {
                "model_key": m_meta["key"],
                "model_name": m_meta["display_name"],
                "model_family": m_meta["family"],
                "model_category": m_meta["category"],
                "backend": m_meta["backend"],
                "train_time_s": round(train_time_s, 4),
                "infer_time_ms_per_sample": round(infer_time_ms, 4),
                "shap_time_s": round(shap_time_s, 4),
                "lime_time_s": round(lime_time_s, 4),
                "kappa_consistency": kappa,
                "shap_top_5": shap_top_5,
                "lime_top_5": lime_top_5,
                "sample_predicted_class": class_names[pred_cls_idx],
                **metrics,
            }
        )

    results.sort(key=lambda r: r["f1_macro"], reverse=True)
    return results


def train_pipeline(
    df: Optional[pd.DataFrame] = None,
    dataset_name: str = "Synthetic APT Demonstration Dataset",
    dataset_hint: Optional[str] = None,
    rf_config: Optional[RandomForestConfig] = None,
    prep_config: Optional[PreprocessingConfig] = None,
    run_cv: bool = True,
    run_ablation: bool = True,
    train_all_models: bool = True,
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

    all_models_eval: List[Dict[str, Any]] = []
    if train_all_models:
        all_models_eval = evaluate_all_models_on_split(
            X_train=X_train_res,
            y_train=y_train_res,
            X_test=X_test,
            y_test=y_test,
            class_names=preprocessor.classes_,
            random_state=rf_cfg.random_state,
        )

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
        "all_models_evaluation": all_models_eval,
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
