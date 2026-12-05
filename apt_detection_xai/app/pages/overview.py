"""Page 1: Overview Dashboard."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.components.service_client import BackendClient
from app.components.styling import render_kpi_card, render_page_header, render_synthetic_notice
from src.datasets import load_or_create_demo_dataset


def render(client: BackendClient) -> None:
    render_page_header(
        "Overview Dashboard",
        "Operational summary of analyzed events, threat classification distribution, recent high-risk alerts, and Random Forest model status.",
    )

    model_meta = client.get_model_status()
    sessions = client.get_sessions(limit=25)
    active_result = st.session_state.get("latest_detection")

    is_synth = bool(
        (active_result and active_result["summary"].get("is_synthetic"))
        or model_meta.get("is_synthetic", False)
    )
    render_synthetic_notice(is_synth, model_meta.get("dataset_name", "Synthetic Demo"))

    # Aggregate totals across SQLite sessions (or active session if present)
    if sessions:
        total_events = sum(s["total_events"] for s in sessions)
        benign_events = sum(s["benign_count"] for s in sessions)
        suspicious_events = sum(s["suspicious_count"] for s in sessions)
        malicious_events = sum(s["malicious_count"] for s in sessions)
        high_risk_events = sum(s["high_risk_count"] for s in sessions)
        med_risk_events = sum(s["medium_risk_count"] for s in sessions)
        low_risk_events = sum(s["low_risk_count"] for s in sessions)
    else:
        total_events = benign_events = suspicious_events = malicious_events = high_risk_events = med_risk_events = low_risk_events = 0

    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        render_kpi_card("Total Events Analyzed", f"{total_events:,}", f"Across {len(sessions)} session(s)", "#38bdf8")
    with col2:
        render_kpi_card("Benign Events", f"{benign_events:,}", "Normal baseline activity", "#10b981")
    with col3:
        render_kpi_card("Suspicious Events", f"{suspicious_events:,}", "Requires analyst triage", "#f59e0b")
    with col4:
        render_kpi_card("Malicious Events", f"{malicious_events:,}", "Strong APT-like indicators", "#ef4444")
    with col5:
        render_kpi_card("High-Risk Events", f"{high_risk_events:,}", "Risk score >= 70/100", "#f43f5e")

    if not sessions:
        st.info("No detection sessions recorded yet. Run a demonstration batch below or upload a dataset on the Threat Detection page.")
        if st.button("Run Baseline Demonstration Detection (300 Events)", type="primary"):
            with st.spinner("Running Random Forest + SHAP TreeExplainer + APT correlation..."):
                res = client.detect_demo(max_rows=300)
                st.session_state["latest_detection"] = res
                st.session_state["latest_raw_df"] = load_or_create_demo_dataset().tail(300).reset_index(drop=True)
            st.rerun()

    left, right = st.columns([1.2, 1.0])

    with left:
        st.subheader("Detection & Severity Distribution")
        if total_events > 0:
            dist_df = pd.DataFrame(
                {
                    "Class": ["Benign", "Suspicious", "Malicious"],
                    "Count": [benign_events, suspicious_events, malicious_events],
                }
            )
            fig = px.pie(
                dist_df,
                names="Class",
                values="Count",
                hole=0.52,
                color="Class",
                color_discrete_map={
                    "Benign": "#10b981",
                    "Suspicious": "#f59e0b",
                    "Malicious": "#ef4444",
                },
                title="Predicted Event Classification Share",
            )
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="#e2e8f0",
                margin=dict(t=45, b=10, l=10, r=10),
                height=310,
            )
            st.plotly_chart(fig, use_container_width=True)

            sev_fig = go.Figure(
                data=[
                    go.Bar(
                        x=["Low", "Medium", "High"],
                        y=[low_risk_events, med_risk_events, high_risk_events],
                        marker_color=["#10b981", "#f59e0b", "#ef4444"],
                    )
                ]
            )
            sev_fig.update_layout(
                title="Risk Prioritization Severity Counts",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="#e2e8f0",
                margin=dict(t=40, b=15, l=10, r=10),
                height=240,
            )
            st.plotly_chart(sev_fig, use_container_width=True)
        else:
            st.caption("Run a detection session to populate distribution charts.")

    with right:
        st.subheader("Active Model Status")
        eval_m = model_meta.get("evaluation_metrics", {})
        rf_cfg = model_meta.get("rf_config", {})
        split_rep = model_meta.get("split_report", {})
        roc_val = eval_m.get("roc_auc_macro")
        st.markdown(
            f"""
            - **Primary Algorithm:** `RandomForestClassifier` (`n_estimators={rf_cfg.get('n_estimators', 'N/A')}`, `max_depth={rf_cfg.get('max_depth', 'N/A')}`)
            - **Training Dataset:** `{model_meta.get('dataset_name', 'N/A')}` {"*(Synthetic)*" if model_meta.get("is_synthetic") else ""}
            - **Leakage-Safe Split:** `{split_rep.get('applied_strategy', 'N/A')}` (Group column: `{split_rep.get('group_column', 'None')}`, Overlap: `{split_rep.get('group_overlap_count', 0)}`)
            - **Selected Features:** `{len(model_meta.get('selected_features', []))}`
            - **Test Accuracy:** `{eval_m.get('accuracy', 0.0):.4f}` | **Macro F1:** `{eval_m.get('f1_macro', 0.0):.4f}`
            - **Macro Recall:** `{eval_m.get('recall_macro', 0.0):.4f}` | **ROC-AUC (OvR):** `{f'{roc_val:.4f}' if roc_val is not None else 'N/A'}`
            - **Alert False Positive Rate:** `{eval_m.get('overall_false_positive_rate', 0.0):.4f}`
            - **Last Trained (UTC):** `{model_meta.get('trained_at_utc', 'N/A')}`
            """
        )
        st.markdown(
            """
            <div class="science-note">
                <strong>Calibration & Probability Note:</strong> Random Forest class probabilities represent
                uncalibrated tree-vote proportions, and risk scores (0–100) are heuristic triage indices.
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.subheader("Recent Suspicious & Malicious Activity")
    recent_events = client.get_events(limit=200)
    flagged = [e for e in recent_events if e["predicted_class"] in ("Suspicious", "Malicious")]
    if flagged:
        table_df = pd.DataFrame(
            [
                {
                    "Event ID": e["event_id"],
                    "Timestamp": e["timestamp"],
                    "Host": e["host_id"],
                    "User": e["user_id"],
                    "Predicted": e["predicted_class"],
                    "Risk Score": e["risk_score"],
                    "Severity": e["severity_level"],
                    "APT Stages": ", ".join(e["apt_stages"]) if e["apt_stages"] else "None",
                    "Top SHAP Driver": (
                        f"{e['top_contributing_features'][0]['feature']} ({e['top_contributing_features'][0]['shap_value']:+.3f})"
                        if e.get("top_contributing_features")
                        else "N/A"
                    ),
                }
                for e in flagged[:25]
            ]
        )
        st.dataframe(table_df, use_container_width=True, hide_index=True)
    else:
        st.caption("No suspicious or malicious events logged in history yet.")
