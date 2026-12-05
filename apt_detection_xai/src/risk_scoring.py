"""Transparent, configurable Risk Scoring and Threat Prioritization module.

Combines:
1. Model class probabilities (Suspicious + Malicious threat score)
2. Local SHAP contribution magnitude toward threat classes
3. Dataset-supported APT behavioural indicator score
4. Event / burst frequency factor

Produces a 0-100 risk score and severity level (Low / Medium / High).
Explicitly documented as a heuristic prioritization score, NOT a calibrated probability.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from .config import RiskScoringConfig


class RiskScoringEngine:
    """Computes documented, deterministic threat prioritization risk scores."""

    def __init__(self, config: Optional[RiskScoringConfig] = None) -> None:
        self.config = config or RiskScoringConfig()

    def score_event(
        self,
        class_probs: Dict[str, float],
        shap_threat_magnitude: float,
        apt_indicator_score: float,
        event_frequency_norm: float,
    ) -> Dict[str, Any]:
        """Compute risk score (0-100), severity level, and transparent breakdown."""
        p_susp = float(class_probs.get("Suspicious", 0.0))
        p_mal = float(class_probs.get("Malicious", 0.0))
        # Malicious contributes full weight; Suspicious contributes 0.55 weight
        model_component = float(np.clip(p_mal + 0.55 * p_susp, 0.0, 1.0))
        shap_component = float(np.clip(shap_threat_magnitude, 0.0, 1.0))
        apt_component = float(np.clip(apt_indicator_score, 0.0, 1.0))
        freq_component = float(np.clip(event_frequency_norm, 0.0, 1.0))

        w_sum = (
            self.config.weight_model_probability
            + self.config.weight_shap_magnitude
            + self.config.weight_apt_indicators
            + self.config.weight_event_frequency
        )
        denom = w_sum if w_sum > 0 else 1.0

        weighted_fraction = (
            self.config.weight_model_probability * model_component
            + self.config.weight_shap_magnitude * shap_component
            + self.config.weight_apt_indicators * apt_component
            + self.config.weight_event_frequency * freq_component
        ) / denom

        risk_score = round(float(np.clip(weighted_fraction * 100.0, 0.0, 100.0)), 2)

        if risk_score >= self.config.high_threshold:
            severity = "High"
        elif risk_score >= self.config.low_threshold:
            severity = "Medium"
        else:
            severity = "Low"

        return {
            "risk_score": risk_score,
            "severity_level": severity,
            "severity_description": self.config.severity_labels.get(severity, ""),
            "score_breakdown": {
                "model_threat_component": round(model_component * 100.0, 2),
                "shap_contribution_component": round(shap_component * 100.0, 2),
                "apt_behaviour_component": round(apt_component * 100.0, 2),
                "event_frequency_component": round(freq_component * 100.0, 2),
                "weights": {
                    "model_probability": self.config.weight_model_probability,
                    "shap_magnitude": self.config.weight_shap_magnitude,
                    "apt_indicators": self.config.weight_apt_indicators,
                    "event_frequency": self.config.weight_event_frequency,
                },
            },
            "methodology_note": (
                "Risk score (0-100) is a weighted operational prioritization index combining "
                "Random Forest threat vote proportions, local SHAP attribution magnitude, "
                "APT behavioural indicators, and normalized event frequency. It is NOT a calibrated probability."
            ),
        }

    @staticmethod
    def compute_event_frequency_norms(df: pd.DataFrame) -> np.ndarray:
        """Compute normalized [0, 1] event frequency factors from available frequency/burst fields."""
        n = len(df)
        if n == 0:
            return np.array([], dtype=float)

        scores = np.zeros(n, dtype=float)
        signals = 0

        for col in ("connection_frequency_per_min", "session_event_burst", "file_access_frequency"):
            if col in df.columns:
                vals = pd.to_numeric(df[col], errors="coerce").fillna(0.0).values
                p95 = float(np.percentile(vals, 95)) if len(vals) > 0 else 1.0
                denom = p95 if p95 > 0 else 1.0
                scores += np.clip(vals / denom, 0.0, 1.0)
                signals += 1

        if signals == 0 and "host_id" in df.columns:
            counts = df["host_id"].map(df["host_id"].value_counts()).fillna(1).values.astype(float)
            max_c = float(counts.max()) if counts.max() > 0 else 1.0
            scores = np.clip(counts / max_c, 0.0, 1.0)
            signals = 1

        if signals > 0:
            return np.clip(scores / signals, 0.0, 1.0)
        return np.full(n, 0.15, dtype=float)
