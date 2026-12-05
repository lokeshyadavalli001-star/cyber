"""Threat detection inference pipeline combining Random Forest, SHAP, APT analysis, and Risk Scoring."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd

from .apt_analysis import analyze_apt_behaviours
from .config import (
    DEFAULT_METADATA_PATH,
    DEFAULT_PREPROCESSING_PATH,
    DEFAULT_RF_MODEL_PATH,
    RiskScoringConfig,
)
from .datasets import adapt_dataset
from .explainability import SHAPExplainerService
from .preprocessing import CybersecurityPreprocessor
from .risk_scoring import RiskScoringEngine


class ThreatDetectionPipeline:
    """Loads persisted Random Forest + preprocessing artifacts and executes explainable inference."""

    def __init__(
        self,
        model: Any,
        preprocessor: CybersecurityPreprocessor,
        metadata: Optional[Dict[str, Any]] = None,
        risk_config: Optional[RiskScoringConfig] = None,
    ) -> None:
        self.model = model
        self.preprocessor = preprocessor
        self.metadata = metadata or {}
        self.risk_engine = RiskScoringEngine(risk_config)
        self.shap_service = SHAPExplainerService(
            model=self.model,
            class_names=self.preprocessor.classes_,
            feature_names=self.preprocessor.selected_feature_names_,
        )

    @classmethod
    def load_default(
        cls,
        model_path: Path = DEFAULT_RF_MODEL_PATH,
        prep_path: Path = DEFAULT_PREPROCESSING_PATH,
        metadata_path: Path = DEFAULT_METADATA_PATH,
    ) -> "ThreatDetectionPipeline":
        if not model_path.exists() or not prep_path.exists():
            raise FileNotFoundError(
                f"Model artifacts not found at {model_path} / {prep_path}. Run training first."
            )
        model = joblib.load(model_path)
        preprocessor = CybersecurityPreprocessor.load(prep_path)
        metadata: Dict[str, Any] = {}
        if metadata_path.exists():
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        return cls(model=model, preprocessor=preprocessor, metadata=metadata)

    def predict_batch(
        self,
        df: pd.DataFrame,
        dataset_hint: Optional[str] = None,
        compute_shap: bool = True,
        max_local_plots: int = 0,
    ) -> Dict[str, Any]:
        """Run end-to-end prediction, SHAP attribution, APT correlation, and risk prioritization."""
        adapted_df, adapter_meta = adapt_dataset(df, dataset_hint=dataset_hint)
        cleaned_df, clean_stats = CybersecurityPreprocessor.clean_dataframe(
            adapted_df, drop_duplicates=False
        )

        X_proc = self.preprocessor.transform_dataframe(cleaned_df)
        y_pred_ids = self.model.predict(X_proc)
        y_proba = self.model.predict_proba(X_proc)
        class_names = self.preprocessor.classes_
        predicted_labels = self.preprocessor.decode_labels(y_pred_ids)

        # Compute SHAP values across the batch for accurate threat attribution & risk scoring
        shap_3d: Optional[np.ndarray] = None
        base_vals: Optional[np.ndarray] = None
        if compute_shap and len(X_proc) > 0:
            shap_3d, base_vals = self.shap_service.compute_shap_3d(X_proc)

        apt_report = analyze_apt_behaviours(cleaned_df, predictions=predicted_labels)
        freq_norms = self.risk_engine.compute_event_frequency_norms(cleaned_df)

        # Normalize SHAP threat magnitude relative to batch max positive threat contribution
        threat_indices = [
            idx for idx, cname in enumerate(class_names) if cname in ("Suspicious", "Malicious")
        ]
        if not threat_indices:
            threat_indices = [len(class_names) - 1]

        raw_shap_threat_sums = np.zeros(len(X_proc), dtype=float)
        if shap_3d is not None:
            for i in range(len(X_proc)):
                pos_sum = 0.0
                for c_idx in threat_indices:
                    vec = shap_3d[i, :, c_idx]
                    pos_sum = max(pos_sum, float(np.sum(np.maximum(vec, 0.0))))
                raw_shap_threat_sums[i] = pos_sum
            scale_ref = float(np.percentile(raw_shap_threat_sums, 95)) if len(raw_shap_threat_sums) > 0 else 0.5
            scale_ref = max(scale_ref, 0.25)
            norm_shap_magnitudes = np.clip(raw_shap_threat_sums / scale_ref, 0.0, 1.0)
        else:
            norm_shap_magnitudes = np.zeros(len(X_proc), dtype=float)

        records: List[Dict[str, Any]] = []
        feat_names = self.preprocessor.selected_feature_names_

        for i in range(len(cleaned_df)):
            pred_idx = int(y_pred_ids[i])
            pred_label = predicted_labels[i]
            probs_dict = {
                cls_name: round(float(y_proba[i, c_idx]), 4)
                for c_idx, cls_name in enumerate(class_names)
            }
            confidence = round(float(np.max(y_proba[i])), 4)

            apt_event = apt_report["event_results"][i]
            risk_info = self.risk_engine.score_event(
                class_probs=probs_dict,
                shap_threat_magnitude=float(norm_shap_magnitudes[i]),
                apt_indicator_score=float(apt_event["indicator_score"]),
                event_frequency_norm=float(freq_norms[i]),
            )

            top_contribs: List[Dict[str, Any]] = []
            narrative = "SHAP explanation not computed for this batch."
            if shap_3d is not None:
                vec = shap_3d[i, :, pred_idx]
                row_vals = X_proc.iloc[i].values
                order = np.argsort(np.abs(vec))[::-1][:6]
                for f_idx in order:
                    fname = feat_names[f_idx]
                    top_contribs.append(
                        {
                            "feature": fname,
                            "feature_value": round(float(row_vals[f_idx]), 4),
                            "shap_value": round(float(vec[f_idx]), 4),
                        }
                    )
                pos = [
                    {
                        "feature": c["feature"],
                        "label": c["feature"].replace("_", " "),
                        "feature_value": c["feature_value"],
                        "shap_value": c["shap_value"],
                    }
                    for c in top_contribs
                    if c["shap_value"] > 0
                ]
                neg = [
                    {
                        "feature": c["feature"],
                        "label": c["feature"].replace("_", " "),
                        "feature_value": c["feature_value"],
                        "shap_value": c["shap_value"],
                    }
                    for c in top_contribs
                    if c["shap_value"] < 0
                ]
                narrative = self.shap_service.build_human_readable_explanation(
                    predicted_class=pred_label,
                    predicted_prob=probs_dict.get(pred_label, confidence),
                    positive_contribs=pos,
                    negative_contribs=neg,
                )

            raw_row = cleaned_df.iloc[i]
            event_id = str(raw_row["event_id"]) if "event_id" in cleaned_df.columns else f"EVT-{i+1:06d}"
            timestamp = str(raw_row["timestamp"]) if "timestamp" in cleaned_df.columns else None
            host_id = str(raw_row["host_id"]) if "host_id" in cleaned_df.columns else None
            user_id = str(raw_row["user_id"]) if "user_id" in cleaned_df.columns else None
            true_label = str(raw_row["label"]) if "label" in cleaned_df.columns else None
            orig_label = str(raw_row["original_label"]) if "original_label" in cleaned_df.columns else None

            records.append(
                {
                    "row_index": i,
                    "event_id": event_id,
                    "timestamp": timestamp,
                    "host_id": host_id,
                    "user_id": user_id,
                    "true_label": true_label,
                    "original_label": orig_label,
                    "predicted_class": pred_label,
                    "class_probabilities": probs_dict,
                    "threat_confidence": confidence,
                    "risk_score": risk_info["risk_score"],
                    "severity_level": risk_info["severity_level"],
                    "score_breakdown": risk_info["score_breakdown"],
                    "apt_stages": apt_event["triggered_stages"],
                    "apt_indicator_score": round(float(apt_event["indicator_score"]), 4),
                    "top_contributing_features": top_contribs,
                    "human_readable_explanation": narrative,
                }
            )

        summary = {
            "total_events": int(len(records)),
            "benign_count": int(sum(1 for r in records if r["predicted_class"] == "Benign")),
            "suspicious_count": int(sum(1 for r in records if r["predicted_class"] == "Suspicious")),
            "malicious_count": int(sum(1 for r in records if r["predicted_class"] == "Malicious")),
            "low_risk_count": int(sum(1 for r in records if r["severity_level"] == "Low")),
            "medium_risk_count": int(sum(1 for r in records if r["severity_level"] == "Medium")),
            "high_risk_count": int(sum(1 for r in records if r["severity_level"] == "High")),
            "is_synthetic": bool(adapter_meta.get("is_synthetic", False)),
            "adapter_metadata": adapter_meta,
            "cleaning_stats": clean_stats,
            "probability_disclaimer": (
                "Predicted class probabilities represent uncalibrated Random Forest tree-vote proportions. "
                "Risk scores are operational prioritization heuristics."
            ),
        }

        return {
            "summary": summary,
            "predictions": records,
            "apt_analysis": apt_report,
            "X_processed": X_proc,
        }

    def explain_single_row(
        self,
        raw_df_single: pd.DataFrame,
        target_class_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Produce full local SHAP explanation with waterfall and force plots for 1 event."""
        if len(raw_df_single) != 1:
            raise ValueError("explain_single_row requires a DataFrame with exactly 1 row.")
        adapted_df, _ = adapt_dataset(raw_df_single)
        cleaned_df, _ = CybersecurityPreprocessor.clean_dataframe(adapted_df, drop_duplicates=False)
        X_proc = self.preprocessor.transform_dataframe(cleaned_df)
        proba = self.model.predict_proba(X_proc)[0]
        pred_idx = int(np.argmax(proba))
        if target_class_name and target_class_name in self.preprocessor.classes_:
            explain_idx = self.preprocessor.classes_.index(target_class_name)
        else:
            explain_idx = pred_idx

        local_exp = self.shap_service.explain_local(
            X_proc,
            predicted_class_idx=explain_idx,
            predicted_proba=proba,
            generate_plots=True,
        )
        local_exp["model_predicted_class"] = self.preprocessor.classes_[pred_idx]
        local_exp["class_probabilities"] = {
            cls_name: round(float(proba[idx]), 4)
            for idx, cls_name in enumerate(self.preprocessor.classes_)
        }
        return local_exp
