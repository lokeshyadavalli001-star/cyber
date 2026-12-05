"""Page 2: Threat Detection, Dataset Management & Model Training."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.components.service_client import BackendClient
from app.components.styling import render_page_header, render_synthetic_notice
from src.datasets import load_or_create_demo_dataset, load_structured_file


def render(client: BackendClient) -> None:
    render_page_header(
        "Threat Detection & Dataset Pipeline",
        "Select a supported research dataset (DARPA OpTC preferred) or upload structured logs (CSV/JSON/JSONL/Parquet) to train or run Random Forest + SHAP detection.",
    )

    ds_status = client.get_datasets_status()
    datasets = ds_status.get("datasets", {})

    with st.expander("Research Dataset Availability & Acquisition Instructions", expanded=False):
        for key in ("optc", "lanl", "cicids2018", "synthetic_demo"):
            info = datasets.get(key, {})
            avail_tag = "AVAILABLE" if info.get("available") else "NOT DOWNLOADED"
            synth_tag = " [SYNTHETIC DEMO]" if info.get("is_synthetic") else ""
            st.markdown(f"**{info.get('display_name', key)}** — `{avail_tag}`{synth_tag}")
            st.caption(f"Reference: {info.get('source_url', '')}")
            st.text(info.get("instructions", ""))
            st.markdown("---")

    mode_tab_detect, mode_tab_train = st.tabs(["Run Threat Detection", "Train / Retrain Random Forest Model"])

    with mode_tab_detect:
        col_src, col_opt = st.columns([1.4, 1.0])
        with col_src:
            source_mode = st.radio(
                "Select Detection Data Source",
                options=["Upload Dataset File (CSV / JSON / JSONL / Parquet)", "Synthetic Demonstration Dataset"],
                horizontal=False,
            )
        with col_opt:
            dataset_hint = st.selectbox(
                "Dataset Schema Adapter",
                options=["auto", "optc", "lanl", "cicids2018", "generic", "synthetic_demo"],
                index=0,
                help="Auto-detects DARPA OpTC, LANL, CSE-CIC-IDS2018, or generic cybersecurity tables.",
            )
            hint_val = None if dataset_hint == "auto" else dataset_hint

        if source_mode.startswith("Upload"):
            uploaded = st.file_uploader(
                "Upload Telemetry File",
                type=["csv", "json", "jsonl", "parquet"],
                key="detect_uploader",
            )
            if uploaded is not None and st.button("Run Detection on Uploaded File", type="primary"):
                with st.spinner("Adapting schema, running Random Forest, SHAP TreeExplainer, and APT correlation..."):
                    file_bytes = uploaded.getvalue()
                    raw_df = load_structured_file(file_bytes, filename=uploaded.name)
                    res = client.detect_uploaded(file_bytes, uploaded.name, dataset_hint=hint_val)
                    st.session_state["latest_detection"] = res
                    st.session_state["latest_raw_df"] = raw_df
                    st.success(f"Detection complete! Session `{res['session_id']}` saved to SQLite.")
        else:
            demo_rows = st.slider("Number of demonstration events to analyze", min_value=50, max_value=1200, value=300, step=50)
            if st.button("Run Detection on Synthetic Demo Dataset", type="primary"):
                with st.spinner("Running Random Forest + SHAP TreeExplainer + Risk Scoring..."):
                    res = client.detect_demo(max_rows=demo_rows)
                    st.session_state["latest_detection"] = res
                    st.session_state["latest_raw_df"] = load_or_create_demo_dataset().tail(demo_rows).reset_index(drop=True)
                    st.success(f"Demo detection complete! Session `{res['session_id']}` saved to SQLite.")

    with mode_tab_train:
        st.markdown("Configure and retrain the primary **Random Forest Classifier** with leakage-safe splitting and optional SMOTE resampling.")
        c1, c2, c3 = st.columns(3)
        with c1:
            n_est = st.slider("n_estimators", 50, 500, 200, step=25)
            max_depth = st.slider("max_depth", 4, 32, 16, step=2)
        with c2:
            min_split = st.slider("min_samples_split", 2, 20, 5)
            min_leaf = st.slider("min_samples_leaf", 1, 10, 2)
        with c3:
            split_strat = st.selectbox("Leakage-Prevention Split", ["auto", "group", "time", "stratified"])
            class_weight = st.selectbox("Class Weight", ["balanced_subsample", "balanced", "none"])
            use_smote = st.checkbox("Apply SMOTE (Train Fold Only)", value=True)

        train_upload = st.file_uploader(
            "Optional: Upload Labelled Training Dataset (leave empty to train on selected local/demo dataset)",
            type=["csv", "json", "jsonl", "parquet"],
            key="train_uploader",
        )
        available_local = [k for k, v in datasets.items() if v.get("available")]
        local_choice = st.selectbox("Or Select Available Local Dataset", options=available_local, index=0)

        if st.button("Train Random Forest & Compute SHAP/Ablation", type="primary"):
            with st.spinner("Training Random Forest, running cross-validation, ablation study, and global SHAP..."):
                if train_upload is not None:
                    res = client.train_uploaded_dataset(
                        file_bytes=train_upload.getvalue(),
                        filename=train_upload.name,
                        dataset_hint=None,
                        n_estimators=n_est,
                        max_depth=max_depth,
                        split_strategy=split_strat,
                        use_smote=use_smote,
                    )
                else:
                    res = client.train_model(
                        {
                            "dataset_choice": local_choice,
                            "n_estimators": n_est,
                            "max_depth": max_depth,
                            "min_samples_split": min_split,
                            "min_samples_leaf": min_leaf,
                            "class_weight": None if class_weight == "none" else class_weight,
                            "split_strategy": split_strat,
                            "use_smote": use_smote,
                            "run_cv": True,
                            "run_ablation": True,
                        }
                    )
                m = res["metadata"]["evaluation_metrics"]
                st.success(
                    f"Model trained (`{res['experiment_id']}`). Test Accuracy={m['accuracy']:.4f}, Macro F1={m['f1_macro']:.4f}"
                )

    st.markdown("---")
    active = st.session_state.get("latest_detection")
    if not active:
        st.info("Run detection above to inspect predictions, filter suspicious events, and download reports.")
        return

    summary = active["summary"]
    predictions = active["predictions"]
    session_id = active["session_id"]

    render_synthetic_notice(summary.get("is_synthetic", False), summary.get("adapter_metadata", {}).get("detected_type", ""))

    # Summary strip
    s1, s2, s3, s4, s5 = st.columns(5)
    s1.metric("Events", summary["total_events"])
    s2.metric("Benign", summary["benign_count"])
    s3.metric("Suspicious", summary["suspicious_count"])
    s4.metric("Malicious", summary["malicious_count"])
    s5.metric("High Risk", summary["high_risk_count"])

    # Filters & Search
    f1, f2, f3 = st.columns([1.0, 1.0, 1.5])
    with f1:
        cls_filter = st.selectbox("Filter Predicted Class", ["All", "Malicious", "Suspicious", "Benign"])
    with f2:
        sev_filter = st.selectbox("Filter Risk Severity", ["All", "High", "Medium", "Low"])
    with f3:
        search_q = st.text_input("Search Event ID / Host / User / Explanation", value="").strip().lower()

    filtered = []
    for rec in predictions:
        if cls_filter != "All" and rec["predicted_class"] != cls_filter:
            continue
        if sev_filter != "All" and rec["severity_level"] != sev_filter:
            continue
        if search_q:
            blob = f"{rec.get('event_id','')} {rec.get('host_id','')} {rec.get('user_id','')} {rec.get('human_readable_explanation','')}".lower()
            if search_q not in blob:
                continue
        filtered.append(rec)

    st.caption(f"Showing {len(filtered)} of {len(predictions)} predicted events (Session `{session_id}`).")

    if filtered:
        display_df = pd.DataFrame(
            [
                {
                    "Event ID": r["event_id"],
                    "Timestamp": r["timestamp"],
                    "Host": r["host_id"],
                    "User": r["user_id"],
                    "Predicted Class": r["predicted_class"],
                    "True Label": r.get("true_label") or "-",
                    "Confidence": r["threat_confidence"],
                    "Risk Score": r["risk_score"],
                    "Severity": r["severity_level"],
                    "APT Stages": ", ".join(r["apt_stages"]) if r["apt_stages"] else "None",
                    "Top SHAP Feature": (
                        f"{r['top_contributing_features'][0]['feature']} ({r['top_contributing_features'][0]['shap_value']:+.3f})"
                        if r.get("top_contributing_features")
                        else "-"
                    ),
                }
                for r in filtered
            ]
        )
        st.dataframe(display_df, use_container_width=True, hide_index=True)

    # Downloadable CSV & PDF Reports
    d1, d2 = st.columns(2)
    with d1:
        csv_bytes = client.download_csv_bytes(session_id)
        st.download_button(
            label="Download Detection Results (CSV)",
            data=csv_bytes,
            file_name=f"apt_detection_{session_id}.csv",
            mime="text/csv",
        )
    with d2:
        pdf_bytes = client.download_pdf_bytes(session_id)
        st.download_button(
            label="Download Research Report (PDF)",
            data=pdf_bytes,
            file_name=f"apt_research_report_{session_id}.pdf",
            mime="application/pdf",
        )
