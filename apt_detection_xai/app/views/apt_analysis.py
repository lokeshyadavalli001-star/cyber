"""Page 4: APT Behaviour Analysis & Multi-Event Sequence Correlation."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.components.service_client import BackendClient
from app.components.styling import render_page_header, render_synthetic_notice
from src.datasets import load_or_create_demo_dataset


def render(client: BackendClient) -> None:
    render_page_header(
        "APT Behavioural Analysis & Sequence Correlation",
        "Dataset-supported adversarial behaviour indicators across authentication, privilege, lateral movement, persistence, C2, and data transfer stages.",
    )

    active = st.session_state.get("latest_detection")
    raw_df = st.session_state.get("latest_raw_df")

    if not active:
        st.info("No active detection batch loaded. Click below to run APT behavioural profiling on a demonstration batch.")
        if st.button("Run APT Behavioural Profiling (Demo Batch)", type="primary"):
            with st.spinner("Analyzing behavioural indicators and host/user correlations..."):
                res = client.detect_demo(max_rows=300)
                st.session_state["latest_detection"] = res
                st.session_state["latest_raw_df"] = load_or_create_demo_dataset().tail(300).reset_index(drop=True)
            st.rerun()
        return

    render_synthetic_notice(active["summary"].get("is_synthetic", False), "Active Detection Batch")

    apt = active.get("apt_analysis", {})
    st.markdown(
        f"""
        <div class="science-note">
            <strong>Defensive Research Scope:</strong> {apt.get("attribution_disclaimer", "")}
        </div>
        """,
        unsafe_allow_html=True,
    )

    stage_counts = apt.get("stage_counts", {})
    stage_defs = {s["name"]: s["description"] for s in apt.get("stage_definitions", [])}

    left, right = st.columns([1.2, 1.0])
    with left:
        if stage_counts:
            stage_df = pd.DataFrame(
                [
                    {"APT Behavioural Stage": k, "Triggered Events": v, "Description": stage_defs.get(k, "")}
                    for k, v in stage_counts.items()
                ]
            ).sort_values("Triggered Events", ascending=True)
            fig = px.bar(
                stage_df,
                x="Triggered Events",
                y="APT Behavioural Stage",
                orientation="h",
                color="Triggered Events",
                color_continuous_scale="YlOrRd",
                title="Observed APT Behavioural Stage Counts",
            )
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="#e2e8f0",
                coloraxis_showscale=False,
                height=380,
            )
            st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("Stage Indicator Reference")
        for s in apt.get("stage_definitions", []):
            cnt = stage_counts.get(s["name"], 0)
            st.markdown(f"**{s['name']}** (`{cnt}` events)")
            st.caption(s["description"])

    # Authentication & Network Communication Patterns (only using actual dataset columns)
    if raw_df is not None and not raw_df.empty:
        st.subheader("Authentication & Network Communication Patterns")
        preds_map = {p["row_index"]: p for p in active["predictions"]}
        plot_df = raw_df.copy()
        plot_df["predicted_class"] = [preds_map[i]["predicted_class"] for i in range(len(plot_df))]
        plot_df["risk_score"] = [preds_map[i]["risk_score"] for i in range(len(plot_df))]

        c1, c2 = st.columns(2)
        with c1:
            if {"failed_auth_count", "connection_frequency_per_min"}.issubset(plot_df.columns):
                fig_auth = px.scatter(
                    plot_df,
                    x="failed_auth_count",
                    y="connection_frequency_per_min",
                    color="predicted_class",
                    size="risk_score",
                    color_discrete_map={"Benign": "#10b981", "Suspicious": "#f59e0b", "Malicious": "#ef4444"},
                    title="Authentication Failures vs. Connection Frequency",
                )
                fig_auth.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font_color="#e2e8f0",
                    height=340,
                )
                st.plotly_chart(fig_auth, use_container_width=True)
        with c2:
            if {"bytes_sent", "lateral_smb_rdp_count"}.issubset(plot_df.columns):
                fig_lat = px.scatter(
                    plot_df,
                    x="lateral_smb_rdp_count",
                    y="bytes_sent",
                    color="predicted_class",
                    log_y=True,
                    color_discrete_map={"Benign": "#10b981", "Suspicious": "#f59e0b", "Malicious": "#ef4444"},
                    title="Lateral SMB/RDP Count vs. Outbound Bytes (Log Scale)",
                )
                fig_lat.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font_color="#e2e8f0",
                    height=340,
                )
                st.plotly_chart(fig_lat, use_container_width=True)

    # Behavioural Timeline
    timeline = apt.get("timeline", [])
    if timeline:
        st.subheader("Behavioural Activity Timeline (6-Hour Aggregation)")
        tl_df = pd.DataFrame(timeline)
        fig_tl = go.Figure()
        fig_tl.add_trace(
            go.Scatter(
                x=tl_df["time_bucket"],
                y=tl_df["flagged_events"],
                mode="lines+markers",
                name="Events with APT Indicators",
                line=dict(color="#f59e0b", width=2),
            )
        )
        fig_tl.add_trace(
            go.Scatter(
                x=tl_df["time_bucket"],
                y=tl_df["malicious_predicted"],
                mode="lines+markers",
                name="Malicious Predicted",
                line=dict(color="#ef4444", width=2),
            )
        )
        fig_tl.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#e2e8f0",
            height=300,
        )
        st.plotly_chart(fig_tl, use_container_width=True)

    # Multi-Event Correlated Sequences
    st.subheader("Correlated Multi-Event Behavioural Sequences")
    sequences = apt.get("correlated_sequences", [])
    if sequences:
        seq_df = pd.DataFrame(
            [
                {
                    "Entity Type": s["entity_type"],
                    "Entity ID": s["entity_id"],
                    "Flagged Events": s["flagged_event_count"],
                    "Malicious": s["malicious_events"],
                    "Suspicious": s["suspicious_events"],
                    "Distinct Stages": s["distinct_apt_stages"],
                    "Max Indicator Score": round(s["max_indicator_score"], 3),
                    "Observed Stage Progression": " -> ".join(s["observed_stage_sequence"]),
                    "First Seen": s["first_seen"],
                    "Last Seen": s["last_seen"],
                }
                for s in sequences
            ]
        )
        st.dataframe(seq_df, use_container_width=True, hide_index=True)
    else:
        st.caption("No multi-event entity correlations met the threshold in this batch.")
