"""CSV and PDF research report generator for detection sessions and model evaluations."""

from __future__ import annotations

import base64
import io
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from fpdf import FPDF


def _safe_ascii(text: Any) -> str:
    """Sanitize strings for built-in PDF Helvetica font."""
    s = str(text)
    return s.encode("latin-1", errors="replace").decode("latin-1")


def generate_csv_report(predictions: List[Dict[str, Any]], output_path: Optional[Path] = None) -> bytes:
    """Serialize detection results and top SHAP drivers into a downloadable CSV."""
    rows: List[Dict[str, Any]] = []
    for item in predictions:
        top_feats = ", ".join(
            f"{c['feature']}={c['feature_value']} (SHAP {c['shap_value']:+.3f})"
            for c in item.get("top_contributing_features", [])[:4]
        )
        probs = item.get("class_probabilities", {})
        rows.append(
            {
                "event_id": item.get("event_id"),
                "timestamp": item.get("timestamp"),
                "host_id": item.get("host_id"),
                "user_id": item.get("user_id"),
                "predicted_class": item.get("predicted_class"),
                "true_label": item.get("true_label"),
                "original_label": item.get("original_label"),
                "prob_benign": probs.get("Benign"),
                "prob_suspicious": probs.get("Suspicious"),
                "prob_malicious": probs.get("Malicious"),
                "threat_confidence": item.get("threat_confidence"),
                "risk_score": item.get("risk_score"),
                "severity_level": item.get("severity_level"),
                "apt_stages": "; ".join(item.get("apt_stages", [])),
                "top_shap_features": top_feats,
                "explanation": item.get("human_readable_explanation"),
            }
        )

    df = pd.DataFrame(rows)
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(csv_bytes)
    return csv_bytes


class ResearchPDF(FPDF):
    """Academic-styled PDF report template."""

    def header(self) -> None:
        self.set_font("Helvetica", "B", 10)
        self.set_text_color(30, 58, 138)
        self.cell(
            0,
            7,
            "Explainable AI for APT Detection (Random Forest + SHAP) - Research Report",
            align="L",
            new_x="LMARGIN",
            new_y="NEXT",
        )
        self.set_draw_color(203, 213, 225)
        self.line(10, 17, 200, 17)
        self.ln(3)

    def footer(self) -> None:
        self.set_y(-13)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(100, 116, 139)
        self.cell(0, 8, f"Page {self.page_no()} | Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}", align="C")


def generate_pdf_report(
    session_summary: Dict[str, Any],
    predictions: List[Dict[str, Any]],
    model_metadata: Dict[str, Any],
    output_path: Optional[Path] = None,
) -> bytes:
    """Build a multi-section academic PDF report with dataset, model, SHAP, and detection findings."""
    pdf = ResearchPDF()
    pdf.set_auto_page_break(auto=True, margin=16)
    pdf.add_page()

    # Title
    pdf.set_x(pdf.l_margin)
    pdf.set_font("Helvetica", "B", 16)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(pdf.epw, 10, "APT Threat Detection & Explainable AI Evaluation Report", new_x="LMARGIN", new_y="NEXT")
    pdf.set_x(pdf.l_margin)
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(71, 85, 105)
    is_synth = session_summary.get("is_synthetic", model_metadata.get("is_synthetic", False))
    dataset_label = model_metadata.get("dataset_name", "Uploaded Dataset")
    if is_synth:
        pdf.set_text_color(180, 83, 9)
        pdf.multi_cell(
            pdf.epw,
            6,
            _safe_ascii(f"DATA NOTICE: {dataset_label} [SYNTHETIC DEMONSTRATION DATA - NOT REAL TELEMETRY]"),
            new_x="LMARGIN",
            new_y="NEXT",
        )
    else:
        pdf.multi_cell(pdf.epw, 6, _safe_ascii(f"Dataset: {dataset_label}"), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)

    def _write_block(text: str, h: float = 5.2) -> None:
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(pdf.epw, h, _safe_ascii(text), new_x="LMARGIN", new_y="NEXT")

    def _section_heading(title: str) -> None:
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", "B", 12)
        pdf.set_text_color(15, 23, 42)
        pdf.set_fill_color(241, 245, 249)
        pdf.cell(pdf.epw, 8, _safe_ascii(title), fill=True, new_x="LMARGIN", new_y="NEXT")
        pdf.ln(2)
        pdf.set_font("Helvetica", "", 9.5)
        pdf.set_text_color(30, 41, 59)

    # 1. Detection Summary
    _section_heading("1. Detection Session Summary")
    summary_lines = [
        f"Total Events Analyzed: {session_summary.get('total_events', len(predictions))}",
        f"Predicted Distribution: Benign={session_summary.get('benign_count', 0)}, "
        f"Suspicious={session_summary.get('suspicious_count', 0)}, "
        f"Malicious={session_summary.get('malicious_count', 0)}",
        f"Risk Severity Distribution: Low={session_summary.get('low_risk_count', 0)}, "
        f"Medium={session_summary.get('medium_risk_count', 0)}, "
        f"High={session_summary.get('high_risk_count', 0)}",
    ]
    for line in summary_lines:
        _write_block(line, 5.5)
    pdf.ln(3)

    # 2. Model & Experiment Configuration
    _section_heading("2. Model & Experiment Configuration")
    rf_cfg = model_metadata.get("rf_config", {})
    split_rep = model_metadata.get("split_report", {})
    resamp = model_metadata.get("resampling_report", {})
    cfg_lines = [
        f"Algorithm: RandomForestClassifier (n_estimators={rf_cfg.get('n_estimators')}, "
        f"max_depth={rf_cfg.get('max_depth')}, min_samples_split={rf_cfg.get('min_samples_split')}, "
        f"class_weight={rf_cfg.get('class_weight')}, random_state={rf_cfg.get('random_state')})",
        f"Leakage Prevention Split: {split_rep.get('applied_strategy', 'N/A')} "
        f"(group_col={split_rep.get('group_column')}, overlap={split_rep.get('group_overlap_count', 'N/A')})",
        f"Imbalance Handling (Train Only): {resamp.get('method', 'N/A')}",
        f"Selected Features Count: {len(model_metadata.get('selected_features', []))}",
    ]
    for line in cfg_lines:
        _write_block(line, 5.2)
    pdf.ln(2)

    # 3. Model Performance Metrics
    _section_heading("3. Experimental Performance Metrics (Test Split)")
    eval_m = model_metadata.get("evaluation_metrics", {})
    if eval_m:
        roc_str = f"{eval_m['roc_auc_macro']:.4f}" if eval_m.get("roc_auc_macro") is not None else "N/A"
        pr_str = f"{eval_m['pr_auc_macro']:.4f}" if eval_m.get("pr_auc_macro") is not None else "N/A"
        perf_line = (
            f"Accuracy: {eval_m.get('accuracy', 0):.4f} | Macro Precision: {eval_m.get('precision_macro', 0):.4f} | "
            f"Macro Recall: {eval_m.get('recall_macro', 0):.4f} | Macro F1: {eval_m.get('f1_macro', 0):.4f} | "
            f"ROC-AUC: {roc_str} | PR-AUC: {pr_str} | Alert FPR: {eval_m.get('overall_false_positive_rate', 0):.4f}"
        )
        _write_block(perf_line, 5.2)
        pdf.ln(1)
        per_cls = eval_m.get("per_class_metrics", {})
        for cls_name, stats in per_cls.items():
            cls_line = (
                f"  - {cls_name}: Precision={stats.get('precision', 0):.3f}, "
                f"Recall={stats.get('recall', 0):.3f}, F1={stats.get('f1_score', 0):.3f}, "
                f"FPR={stats.get('false_positive_rate', 0):.3f}, Support={stats.get('support', 0)}"
            )
            _write_block(cls_line, 5.0)
    else:
        _write_block("No test-split evaluation metrics recorded.", 5.5)
    pdf.ln(3)

    # 4. Top Global SHAP Features
    _section_heading("4. Top Global SHAP Feature Attributions")
    rankings = model_metadata.get("global_shap_rankings", [])[:10]
    for r in rankings:
        _write_block(
            f"  {r['rank']}. {r['feature']} ({r['label']}): mean |SHAP| = {r['mean_abs_shap']:.4f}",
            5.0,
        )
    # Embed global SHAP importance bar chart if available
    global_bar_b64 = model_metadata.get("global_shap_plots", {}).get("global_importance_b64")
    if global_bar_b64:
        try:
            img_bytes = base64.b64decode(global_bar_b64)
            pdf.ln(2)
            pdf.set_x(pdf.l_margin)
            pdf.image(io.BytesIO(img_bytes), x=pdf.l_margin, w=165)
            pdf.set_x(pdf.l_margin)
        except Exception:
            pass
    pdf.ln(3)

    # 5. High-Risk & Flagged Detection Highlights
    _section_heading("5. Top Flagged Detection Events (Prioritized by Risk Score)")
    flagged = sorted(predictions, key=lambda x: x.get("risk_score", 0.0), reverse=True)[:10]
    for evt in flagged:
        line = (
            f"[{evt.get('severity_level')}] {evt.get('event_id')} | Pred: {evt.get('predicted_class')} | "
            f"Risk: {evt.get('risk_score')}/100 | Stages: {', '.join(evt.get('apt_stages', [])) or 'None'}"
        )
        pdf.set_font("Helvetica", "B", 9)
        _write_block(line, 5.0)
        pdf.set_font("Helvetica", "", 8.5)
        _write_block(evt.get("human_readable_explanation", ""), 4.5)
        pdf.ln(1.5)

    # 6. Scientific Limitations & Interpretation Notes
    _section_heading("6. Limitations & Scientific Interpretation Notes")
    notes = [
        "- Predicted class probabilities are raw Random Forest tree-vote proportions, not statistically calibrated probabilities.",
        "- Risk scores (0-100) are transparent analyst prioritization heuristics and should not be interpreted as failure probabilities.",
        "- SHAP TreeExplainer values quantify feature contributions to model output (statistical association), not causal proof.",
        "- APT behavioural stage indicators assist defensive triage and cannot definitively attribute activity to a specific APT group.",
    ]
    if is_synth:
        notes.insert(0, "- This run used SYNTHETIC demonstration data; findings validate pipeline mechanics rather than real-world detection rates.")
    for n in notes:
        _write_block(n, 4.8)

    pdf_bytes = bytes(pdf.output())
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(pdf_bytes)
    return pdf_bytes
