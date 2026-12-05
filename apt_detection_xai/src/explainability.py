"""Explainable AI (XAI) module using SHAP TreeExplainer for Random Forest.

Handles multiclass SHAP output shapes reliably, generates global and local
SHAP visualizations (summary/beeswarm, importance, waterfall, force), and
produces human-readable explanations strictly grounded in observed feature
values and computed SHAP contributions.
"""

from __future__ import annotations

import base64
import io
import os
from typing import Any, Dict, List, Optional, Tuple

# Prevent numba JIT DLL loading failures under Windows Application Control policies;
# TreeExplainer uses shap._cext directly and does not require numba JIT.
os.environ.setdefault("NUMBA_DISABLE_JIT", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap


FEATURE_HUMAN_LABELS: Dict[str, str] = {
    "failed_auth_count": "failed authentication count",
    "unusual_login_hour_flag": "unusual login hour indicator",
    "auth_failure_rate": "authentication failure rate",
    "privilege_escalation_attempts": "privilege escalation attempts",
    "process_spawn_count": "process spawn frequency",
    "parent_child_anomaly_score": "parent-child process anomaly score",
    "registry_or_service_mod_count": "registry/service modification count",
    "lateral_smb_rdp_count": "lateral SMB/RDP connection activity",
    "file_access_frequency": "file access frequency",
    "connection_frequency_per_min": "network connection frequency",
    "connection_duration_sec": "connection duration",
    "bytes_sent": "outbound bytes transferred",
    "bytes_received": "inbound bytes received",
    "bytes_ratio": "outbound-to-inbound byte ratio",
    "bytes_per_packet": "average bytes per packet",
    "packet_count": "packet count",
    "dns_query_entropy": "DNS query entropy",
    "external_ip_flag": "external destination IP indicator",
    "dst_port": "destination port",
    "src_port": "source port",
    "is_privileged_port": "privileged destination port indicator",
    "hour_of_day": "hour of day",
    "is_off_hours": "off-hours activity indicator",
    "inter_event_interval_sec": "inter-event time interval",
    "session_event_burst": "session event burst count",
}


def _humanize_feature_name(feature_name: str) -> str:
    if feature_name in FEATURE_HUMAN_LABELS:
        return FEATURE_HUMAN_LABELS[feature_name]
    if feature_name.startswith("protocol_"):
        return f"network protocol ({feature_name.split('protocol_', 1)[1]})"
    return feature_name.replace("_", " ")


def _fig_to_base64_png(fig: plt.Figure) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


class SHAPExplainerService:
    """Wrapper around shap.TreeExplainer for multiclass Random Forest models."""

    def __init__(self, model: Any, class_names: List[str], feature_names: List[str]) -> None:
        self.model = model
        self.class_names = class_names
        self.feature_names = feature_names
        self.explainer = shap.TreeExplainer(model)

    def compute_shap_3d(self, X: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Compute SHAP values normalized to shape (n_samples, n_features, n_classes)
        and base values normalized to shape (n_classes,).
        """
        X_ordered = X[self.feature_names]
        raw_shap = self.explainer.shap_values(X_ordered)
        expected = self.explainer.expected_value

        n_samples, n_features = X_ordered.shape
        n_classes = len(self.class_names)

        if isinstance(raw_shap, list):
            # Classic SHAP list: [array(n_samples, n_features), ...]
            stacked = np.stack([np.asarray(arr, dtype=float) for arr in raw_shap], axis=-1)
        else:
            arr = np.asarray(raw_shap, dtype=float)
            if arr.ndim == 2:
                # Binary single-output edge case -> construct complementary class
                stacked = np.stack([-arr, arr], axis=-1)
            elif arr.ndim == 3:
                if arr.shape[1] == n_features and arr.shape[2] == n_classes:
                    stacked = arr
                elif arr.shape[0] == n_classes and arr.shape[1] == n_samples:
                    stacked = np.transpose(arr, (1, 2, 0))
                else:
                    stacked = arr
            else:
                raise ValueError(f"Unexpected SHAP array shape: {arr.shape}")

        exp_arr = np.asarray(expected, dtype=float).reshape(-1)
        if exp_arr.size == 1 and n_classes == 2:
            exp_arr = np.array([1.0 - exp_arr[0], exp_arr[0]], dtype=float)
        elif exp_arr.size != n_classes:
            exp_arr = np.resize(exp_arr, n_classes)

        if stacked.shape != (n_samples, n_features, n_classes):
            raise ValueError(
                f"Normalized SHAP shape {stacked.shape} does not match expected "
                f"({n_samples}, {n_features}, {n_classes})."
            )
        return stacked, exp_arr

    def explain_global(
        self,
        X: pd.DataFrame,
        max_samples: int = 300,
        target_class_idx: Optional[int] = None,
        generate_plots: bool = True,
    ) -> Dict[str, Any]:
        """Compute global SHAP importance rankings, beeswarm sample records, and plots."""
        if len(X) > max_samples:
            X_sample = X.sample(n=max_samples, random_state=42)
        else:
            X_sample = X.copy()

        shap_3d, base_vals = self.compute_shap_3d(X_sample)
        # Mean absolute SHAP across all samples and classes
        mean_abs_overall = np.mean(np.abs(shap_3d), axis=(0, 2))
        per_class_mean_abs = np.mean(np.abs(shap_3d), axis=0)  # (n_features, n_classes)

        order = np.argsort(mean_abs_overall)[::-1]
        rankings: List[Dict[str, Any]] = []
        for rank, feat_idx in enumerate(order, start=1):
            fname = self.feature_names[feat_idx]
            row: Dict[str, Any] = {
                "rank": rank,
                "feature": fname,
                "label": _humanize_feature_name(fname),
                "mean_abs_shap": float(mean_abs_overall[feat_idx]),
                "per_class_mean_abs_shap": {
                    cls_name: float(per_class_mean_abs[feat_idx, c_idx])
                    for c_idx, cls_name in enumerate(self.class_names)
                },
            }
            rankings.append(row)

        # Class focus for beeswarm (default Malicious if present, else last class)
        if target_class_idx is None:
            target_class_idx = (
                self.class_names.index("Malicious")
                if "Malicious" in self.class_names
                else len(self.class_names) - 1
            )
        focus_class = self.class_names[target_class_idx]
        focus_shap = shap_3d[:, :, target_class_idx]

        # Prepare structured beeswarm data for interactive Plotly visualization (top 15 features)
        top_indices = order[:15]
        beeswarm_points: List[Dict[str, Any]] = []
        for feat_idx in top_indices:
            fname = self.feature_names[feat_idx]
            vals = X_sample[fname].values.astype(float)
            vmin, vmax = float(np.nanmin(vals)), float(np.nanmax(vals))
            denom = (vmax - vmin) if vmax > vmin else 1.0
            for s_idx in range(len(X_sample)):
                beeswarm_points.append(
                    {
                        "feature": fname,
                        "shap_value": float(focus_shap[s_idx, feat_idx]),
                        "feature_value": float(vals[s_idx]),
                        "normalized_value": float((vals[s_idx] - vmin) / denom),
                    }
                )

        plots: Dict[str, str] = {}
        if generate_plots:
            plots["summary_beeswarm_b64"] = self._render_beeswarm_plot(
                focus_shap, X_sample[self.feature_names], focus_class
            )
            plots["global_importance_b64"] = self._render_global_bar_plot(rankings[:15])

        return {
            "sample_count": int(len(X_sample)),
            "focus_class": focus_class,
            "base_values": {
                cls_name: float(base_vals[c_idx])
                for c_idx, cls_name in enumerate(self.class_names)
            },
            "feature_rankings": rankings,
            "beeswarm_points": beeswarm_points,
            "plots": plots,
            "scientific_note": (
                "Global SHAP values measure average feature attribution toward model predictions "
                "across the evaluated sample. High attribution reflects predictive association in the "
                "trained Random Forest rather than causal proof."
            ),
        }

    def explain_local(
        self,
        X_row: pd.DataFrame,
        predicted_class_idx: int,
        predicted_proba: np.ndarray,
        generate_plots: bool = True,
        top_k: int = 10,
    ) -> Dict[str, Any]:
        """Generate local SHAP explanation, plots, and grounded prose for a single event."""
        if len(X_row) != 1:
            raise ValueError(f"explain_local expects exactly 1 row, got {len(X_row)}.")

        shap_3d, base_vals = self.compute_shap_3d(X_row)
        class_name = self.class_names[predicted_class_idx]
        shap_vec = shap_3d[0, :, predicted_class_idx]
        base_val = float(base_vals[predicted_class_idx])
        feat_vals = X_row[self.feature_names].iloc[0].values.astype(float)

        contributions: List[Dict[str, Any]] = []
        for idx, fname in enumerate(self.feature_names):
            contributions.append(
                {
                    "feature": fname,
                    "label": _humanize_feature_name(fname),
                    "feature_value": float(feat_vals[idx]),
                    "shap_value": float(shap_vec[idx]),
                    "abs_shap": float(abs(shap_vec[idx])),
                    "direction": "increases_likelihood" if shap_vec[idx] >= 0 else "decreases_likelihood",
                }
            )

        contributions.sort(key=lambda item: item["abs_shap"], reverse=True)
        positive = [c for c in contributions if c["shap_value"] > 0][:top_k]
        negative = [c for c in contributions if c["shap_value"] < 0][:top_k]

        narrative = self.build_human_readable_explanation(
            predicted_class=class_name,
            predicted_prob=float(predicted_proba[predicted_class_idx]),
            positive_contribs=positive,
            negative_contribs=negative,
        )

        plots: Dict[str, str] = {}
        if generate_plots:
            plots["waterfall_b64"] = self._render_waterfall_plot(
                shap_vec, base_val, feat_vals, class_name
            )
            plots["force_b64"] = self._render_force_plot(
                shap_vec, base_val, feat_vals, class_name
            )

        return {
            "predicted_class": class_name,
            "predicted_probability": float(predicted_proba[predicted_class_idx]),
            "base_value": base_val,
            "shap_sum_plus_base": float(base_val + np.sum(shap_vec)),
            "top_contributions": contributions[:top_k],
            "positive_contributions": positive,
            "negative_contributions": negative,
            "all_contributions": contributions,
            "human_readable_explanation": narrative,
            "plots": plots,
        }

    @staticmethod
    def build_human_readable_explanation(
        predicted_class: str,
        predicted_prob: float,
        positive_contribs: List[Dict[str, Any]],
        negative_contribs: List[Dict[str, Any]],
    ) -> str:
        """Construct an analyst-friendly explanation strictly from computed SHAP values."""
        pos_phrases = []
        for item in positive_contribs[:3]:
            val = item["feature_value"]
            val_str = f"{val:.2f}" if abs(val) < 1000 and val % 1 != 0 else f"{val:,.0f}" if val % 1 == 0 else f"{val:,.2f}"
            pos_phrases.append(
                f"{item['label']} ({item['feature']}={val_str}, SHAP={item['shap_value']:+.3f})"
            )

        neg_phrases = []
        for item in negative_contribs[:2]:
            val = item["feature_value"]
            val_str = f"{val:.2f}" if abs(val) < 1000 and val % 1 != 0 else f"{val:,.0f}" if val % 1 == 0 else f"{val:,.2f}"
            neg_phrases.append(
                f"{item['label']} ({item['feature']}={val_str}, SHAP={item['shap_value']:+.3f})"
            )

        if pos_phrases:
            drivers_text = ", ".join(pos_phrases)
            sentence_1 = (
                f"The event was classified as {predicted_class} (model score {predicted_prob:.2f}) "
                f"primarily due to positive model contributions from {drivers_text}."
            )
        else:
            sentence_1 = (
                f"The event was classified as {predicted_class} (model score {predicted_prob:.2f}) "
                "based on the overall baseline feature profile."
            )

        sentence_2 = ""
        if neg_phrases:
            sentence_2 = f" Conversely, {', '.join(neg_phrases)} pulled the score away from {predicted_class}."

        disclaimer = (
            " Note: SHAP attributions reflect statistical feature contributions in the trained "
            "Random Forest model and do not independently establish causal proof."
        )
        return sentence_1 + sentence_2 + disclaimer

    def _render_beeswarm_plot(
        self, shap_values_2d: np.ndarray, X_vals: pd.DataFrame, focus_class: str
    ) -> str:
        plt.figure(figsize=(8.5, 5.2))
        shap.summary_plot(
            shap_values_2d,
            X_vals,
            feature_names=self.feature_names,
            max_display=15,
            show=False,
        )
        fig = plt.gcf()
        fig.suptitle(f"SHAP Summary Beeswarm ({focus_class} Class)", fontsize=12, fontweight="bold", y=1.02)
        return _fig_to_base64_png(fig)

    def _render_global_bar_plot(self, top_rankings: List[Dict[str, Any]]) -> str:
        fig, ax = plt.subplots(figsize=(8.0, 4.8))
        ordered = list(reversed(top_rankings))
        names = [item["feature"] for item in ordered]
        vals = [item["mean_abs_shap"] for item in ordered]
        ax.barh(names, vals, color="#38bdf8", edgecolor="#0f172a")
        ax.set_xlabel("Mean |SHAP value| (Average Impact on Model Output)")
        ax.set_title("Global SHAP Feature Importance (Top 15 Features)", fontweight="bold")
        ax.grid(axis="x", linestyle="--", alpha=0.35)
        fig.tight_layout()
        return _fig_to_base64_png(fig)

    def _render_waterfall_plot(
        self, shap_vec: np.ndarray, base_val: float, feat_vals: np.ndarray, class_name: str
    ) -> str:
        exp = shap.Explanation(
            values=shap_vec,
            base_values=base_val,
            data=feat_vals,
            feature_names=self.feature_names,
        )
        plt.figure(figsize=(8.2, 5.0))
        shap.plots.waterfall(exp, max_display=12, show=False)
        fig = plt.gcf()
        fig.suptitle(f"Local SHAP Waterfall ({class_name} Class)", fontsize=11, fontweight="bold", y=1.02)
        return _fig_to_base64_png(fig)

    def _render_force_plot(
        self, shap_vec: np.ndarray, base_val: float, feat_vals: np.ndarray, class_name: str
    ) -> str:
        try:
            shap.plots.force(
                base_val,
                shap_vec,
                np.round(feat_vals, 3),
                feature_names=self.feature_names,
                matplotlib=True,
                show=False,
            )
            fig = plt.gcf()
            fig.set_size_inches(9.5, 2.8)
            fig.suptitle(f"SHAP Force Attribution ({class_name})", fontsize=10, fontweight="bold", y=1.08)
            return _fig_to_base64_png(fig)
        except Exception:
            # Clean fallback horizontal diverging contribution bar chart if matplotlib force plot fails
            idx = np.argsort(np.abs(shap_vec))[-10:]
            fig, ax = plt.subplots(figsize=(8.2, 3.8))
            colors = ["#ef4444" if shap_vec[i] > 0 else "#3b82f6" for i in idx]
            ax.barh([self.feature_names[i] for i in idx], shap_vec[idx], color=colors)
            ax.axvline(0.0, color="#64748b", linewidth=1)
            ax.set_title(f"Local Feature Push ({class_name} vs Base {base_val:.3f})")
            ax.set_xlabel("SHAP Contribution")
            fig.tight_layout()
            return _fig_to_base64_png(fig)
