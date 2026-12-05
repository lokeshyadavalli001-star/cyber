"""Page 5: Model Performance, Cross-Validation & Ablation Experiments."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.components.service_client import BackendClient
from app.components.styling import render_kpi_card, render_page_header, render_synthetic_notice


def render(client: BackendClient) -> None:
    render_page_header(
        "Model Performance & Experimental Evaluation",
        "Held-out test metrics, per-class recall and false-positive rate analysis, ROC/PR curves, cross-validation, and feature-group ablation experiments.",
    )

    meta = client.get_model_status()
    render_synthetic_notice(meta.get("is_synthetic", False), meta.get("dataset_name", ""))

    metrics = meta.get("evaluation_metrics", {})
    if not metrics:
        st.warning("No evaluation metrics found. Train a Random Forest model first.")
        return

    roc_macro = metrics.get("roc_auc_macro")
    pr_macro = metrics.get("pr_auc_macro")

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("Accuracy", f"{metrics['accuracy']:.4f}", f"n={metrics['test_samples']} test events", "#38bdf8")
    with k2:
        render_kpi_card("Macro F1", f"{metrics['f1_macro']:.4f}", f"Weighted F1: {metrics['f1_weighted']:.4f}", "#818cf8")
    with k3:
        render_kpi_card("Macro Recall", f"{metrics['recall_macro']:.4f}", "Emphasized for threat coverage", "#10b981")
    with k4:
        render_kpi_card(
            "ROC-AUC (OvR)",
            f"{roc_macro:.4f}" if roc_macro is not None else "N/A",
            f"PR-AUC: {f'{pr_macro:.4f}' if pr_macro is not None else 'N/A'}",
            "#38bdf8",
        )
    with k5:
        render_kpi_card(
            "Alert FPR",
            f"{metrics['overall_false_positive_rate']:.4f}",
            "Benign flagged non-benign",
            "#f59e0b",
        )

    st.caption(metrics.get("probability_calibration_note", ""))

    # Confusion Matrix & Per-Class Classification Report
    cm_col, rep_col = st.columns([1.0, 1.25])
    class_names = metrics.get("class_names", ["Benign", "Suspicious", "Malicious"])
    cm = metrics.get("confusion_matrix", [])

    with cm_col:
        if cm:
            fig_cm = px.imshow(
                cm,
                x=class_names,
                y=class_names,
                text_auto=True,
                color_continuous_scale="Blues",
                labels=dict(x="Predicted Class", y="True Class", color="Count"),
                title="Confusion Matrix (Test Split)",
            )
            fig_cm.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="#e2e8f0",
                height=370,
            )
            st.plotly_chart(fig_cm, use_container_width=True)

    with rep_col:
        st.subheader("Per-Class Security Evaluation Metrics")
        per_cls = metrics.get("per_class_metrics", {})
        cls_rows = []
        for cname in class_names:
            d = per_cls.get(cname, {})
            cls_rows.append(
                {
                    "Class": cname,
                    "Precision": round(d.get("precision", 0.0), 4),
                    "Recall (TPR)": round(d.get("recall", 0.0), 4),
                    "F1-Score": round(d.get("f1_score", 0.0), 4),
                    "False Positive Rate": round(d.get("false_positive_rate", 0.0), 4),
                    "ROC-AUC": round(d["roc_auc"], 4) if "roc_auc" in d else None,
                    "PR-AUC": round(d["pr_auc"], 4) if "pr_auc" in d else None,
                    "Support": d.get("support", 0),
                }
            )
        st.dataframe(pd.DataFrame(cls_rows), use_container_width=True, hide_index=True)

        split_rep = meta.get("split_report", {})
        resamp = meta.get("resampling_report", {})
        st.markdown(
            f"""
            **Dataset Split & Imbalance Protocol**
            - **Split Strategy:** `{split_rep.get('applied_strategy')}` (Group: `{split_rep.get('group_column')}`, Overlap: `{split_rep.get('group_overlap_count', 0)}`)
            - **Train / Test Rows:** `{split_rep.get('train_rows')}` / `{split_rep.get('test_rows')}`
            - **Train Distribution Before Resampling:** `{resamp.get('before')}`
            - **Resampling Applied (Train Only):** `{resamp.get('method')}` -> `{resamp.get('after')}`
            """
        )

    # ROC & Precision-Recall Curves
    roc_curves = metrics.get("roc_curves", {})
    pr_curves = metrics.get("pr_curves", {})
    if roc_curves or pr_curves:
        rc1, rc2 = st.columns(2)
        with rc1:
            fig_roc = go.Figure()
            for cname, pts in roc_curves.items():
                fig_roc.add_trace(
                    go.Scatter(
                        x=pts["fpr"],
                        y=pts["tpr"],
                        mode="lines",
                        name=f"{cname} (AUC={pts['auc']:.3f})",
                    )
                )
            fig_roc.add_trace(
                go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random Baseline", line=dict(dash="dash", color="#64748b"))
            )
            fig_roc.update_layout(
                title="One-vs-Rest ROC Curves",
                xaxis_title="False Positive Rate",
                yaxis_title="True Positive Rate (Recall)",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="#e2e8f0",
                height=350,
            )
            st.plotly_chart(fig_roc, use_container_width=True)

        with rc2:
            fig_pr = go.Figure()
            for cname, pts in pr_curves.items():
                fig_pr.add_trace(
                    go.Scatter(
                        x=pts["recall"],
                        y=pts["precision"],
                        mode="lines",
                        name=f"{cname} (AP={pts['ap']:.3f})",
                    )
                )
            fig_pr.update_layout(
                title="Precision-Recall Curves",
                xaxis_title="Recall",
                yaxis_title="Precision",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="#e2e8f0",
                height=350,
            )
            st.plotly_chart(fig_pr, use_container_width=True)

    # Cross-Validation & Ablation Studies
    cv = meta.get("cross_validation", {})
    st.subheader("Cross-Validation & Feature-Group Ablation Study")
    if cv.get("performed"):
        st.markdown(
            f"**Method:** `{cv.get('cv_method')}` | "
            f"**Accuracy:** `{cv.get('accuracy_mean', 0):.4f} ± {cv.get('accuracy_std', 0):.4f}` | "
            f"**Macro F1:** `{cv.get('f1_macro_mean', 0):.4f} ± {cv.get('f1_macro_std', 0):.4f}` | "
            f"**Macro Recall:** `{cv.get('recall_macro_mean', 0):.4f} ± {cv.get('recall_macro_std', 0):.4f}`"
        )
    else:
        st.caption(f"Cross-validation skipped: {cv.get('reason', 'N/A')}")

    ablation = meta.get("ablation_results", [])
    if ablation:
        abl_df = pd.DataFrame(ablation)
        fig_abl = px.bar(
            abl_df,
            x="f1_macro",
            y="experiment",
            orientation="h",
            color="recall_macro",
            color_continuous_scale="Tealgrn",
            title="Feature-Group Ablation: Macro F1 & Recall Impact",
        )
        fig_abl.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#e2e8f0",
            height=420,
        )
        st.plotly_chart(fig_abl, use_container_width=True)
        st.dataframe(abl_df, use_container_width=True, hide_index=True)

    # Experiment Log History
    experiments = client.get_experiments(limit=15)
    if experiments:
        st.subheader("Saved Experiment Runs (SQLite)")
        exp_df = pd.DataFrame(
            [
                {
                    "Experiment ID": e["experiment_id"],
                    "Timestamp": e["created_at"],
                    "Dataset": e["dataset_name"],
                    "Synthetic": e["is_synthetic"],
                    "n_estimators": e["rf_config"].get("n_estimators"),
                    "max_depth": e["rf_config"].get("max_depth"),
                    "Accuracy": round(e["metrics"].get("accuracy", 0.0), 4),
                    "Macro F1": round(e["metrics"].get("f1_macro", 0.0), 4),
                    "Macro Recall": round(e["metrics"].get("recall_macro", 0.0), 4),
                }
                for e in experiments
            ]
        )
        st.dataframe(exp_df, use_container_width=True, hide_index=True)
