"""Page 3: Explainable AI (SHAP Global & Local Explanations)."""

from __future__ import annotations

import base64

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.components.service_client import BackendClient
from app.components.styling import render_page_header, render_synthetic_notice
from src.datasets import load_or_create_demo_dataset


def _show_b64_image(b64_str: str, caption: str) -> None:
    img_bytes = base64.b64decode(b64_str)
    st.image(img_bytes, caption=caption, use_container_width=True)


def render(client: BackendClient) -> None:
    render_page_header(
        "Explainable AI (SHAP TreeExplainer)",
        "Global model attribution rankings, SHAP summary beeswarm plots, and event-level waterfall/force explanations grounded in actual Random Forest features.",
    )

    model_meta = client.get_model_status()
    render_synthetic_notice(model_meta.get("is_synthetic", False), model_meta.get("dataset_name", ""))

    st.markdown(
        """
        <div class="science-note">
            <strong>Correlation vs. Causation Notice:</strong> SHAP TreeExplainer values quantify how each observed
            feature shifted the Random Forest prediction relative to the training baseline. High feature attribution
            reflects learned predictive association rather than definitive causal proof of intrusion.
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_global, tab_local = st.tabs(["Global SHAP Explanations", "Individual Event Explanations"])

    with tab_global:
        rankings = model_meta.get("global_shap_rankings", [])
        plots = model_meta.get("global_shap_plots", {})
        beeswarm_pts = model_meta.get("global_shap_beeswarm_points", [])

        if not rankings:
            st.warning("No global SHAP rankings available yet. Train the model first.")
        else:
            rank_df = pd.DataFrame(
                [
                    {
                        "Rank": r["rank"],
                        "Feature": r["feature"],
                        "Description": r["label"],
                        "Mean |SHAP|": round(r["mean_abs_shap"], 5),
                        **{
                            f"{cls} |SHAP|": round(val, 5)
                            for cls, val in r.get("per_class_mean_abs_shap", {}).items()
                        },
                    }
                    for r in rankings
                ]
            )

            c_left, c_right = st.columns([1.15, 1.0])
            with c_left:
                top15 = rank_df.head(15).iloc[::-1]
                fig_bar = px.bar(
                    top15,
                    x="Mean |SHAP|",
                    y="Feature",
                    orientation="h",
                    color="Mean |SHAP|",
                    color_continuous_scale="Blues",
                    title="Global SHAP Feature Importance (Top 15)",
                )
                fig_bar.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font_color="#e2e8f0",
                    height=460,
                    coloraxis_showscale=False,
                )
                st.plotly_chart(fig_bar, use_container_width=True)

            with c_right:
                if plots.get("summary_beeswarm_b64"):
                    _show_b64_image(plots["summary_beeswarm_b64"], "SHAP Summary Beeswarm Plot (Malicious Class)")
                elif beeswarm_pts:
                    bs_df = pd.DataFrame(beeswarm_pts)
                    fig_bs = px.strip(
                        bs_df,
                        x="shap_value",
                        y="feature",
                        color="normalized_value",
                        title="Interactive SHAP Summary Distribution",
                    )
                    st.plotly_chart(fig_bs, use_container_width=True)

            st.subheader("Global Feature Contribution Ranking Table")
            st.dataframe(rank_df, use_container_width=True, hide_index=True)

    with tab_local:
        active = st.session_state.get("latest_detection")
        raw_df = st.session_state.get("latest_raw_df")

        if not active or raw_df is None:
            st.info("No active detection batch in session. Click below to run SHAP explanations on a demonstration batch.")
            if st.button("Load & Analyze Demonstration Batch", type="primary"):
                with st.spinner("Running detection + SHAP..."):
                    res = client.detect_demo(max_rows=200)
                    st.session_state["latest_detection"] = res
                    st.session_state["latest_raw_df"] = load_or_create_demo_dataset().tail(200).reset_index(drop=True)
                st.rerun()
            return

        predictions = active["predictions"]
        # Prioritize suspicious/malicious/high-risk rows first in selector
        sorted_preds = sorted(predictions, key=lambda x: x["risk_score"], reverse=True)
        options = {
            f"{p['event_id']} | {p['predicted_class']} | Risk {p['risk_score']} ({p['severity_level']}) | Host: {p.get('host_id', 'N/A')}": p["row_index"]
            for p in sorted_preds
        }

        sel_col1, sel_col2 = st.columns([2.2, 1.0])
        with sel_col1:
            selected_label = st.selectbox("Select Event to Explain (Sorted by Risk Score)", options=list(options.keys()))
            row_idx = options[selected_label]
        with sel_col2:
            target_cls = st.selectbox("Target SHAP Class", ["Predicted Class", "Malicious", "Suspicious", "Benign"])
            target_arg = None if target_cls == "Predicted Class" else target_cls

        selected_pred = next(p for p in predictions if p["row_index"] == row_idx)
        row_dict = raw_df.iloc[row_idx].where(pd.notna(raw_df.iloc[row_idx]), None).to_dict()

        with st.spinner("Computing exact TreeExplainer waterfall & force plots..."):
            local_exp = client.explain_local_event(row_dict, target_class=target_arg)

        # Narrative Box
        st.markdown("#### Human-Readable Explanation")
        st.success(local_exp["human_readable_explanation"])

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Model Prediction", local_exp["model_predicted_class"])
        m2.metric("Explained Class", local_exp["predicted_class"])
        m3.metric("Class Vote Share", f"{local_exp['predicted_probability']:.3f}")
        m4.metric("Risk Score", f"{selected_pred['risk_score']} ({selected_pred['severity_level']})")

        # Interactive Plotly Waterfall / Diverging Contribution Chart
        top_c = local_exp["top_contributions"]
        if top_c:
            ordered_c = list(reversed(top_c))
            colors = ["#ef4444" if c["shap_value"] > 0 else "#38bdf8" for c in ordered_c]
            fig_local = go.Figure(
                go.Bar(
                    x=[c["shap_value"] for c in ordered_c],
                    y=[f"{c['feature']} = {c['feature_value']:.3g}" for c in ordered_c],
                    orientation="h",
                    marker_color=colors,
                )
            )
            fig_local.add_vline(x=0.0, line_color="#94a3b8", line_width=1)
            fig_local.update_layout(
                title=f"Local Feature Contributions ({local_exp['predicted_class']} Class | Base={local_exp['base_value']:.3f})",
                xaxis_title="SHAP Contribution (+ increases class score, - decreases)",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="#e2e8f0",
                height=390,
            )
            st.plotly_chart(fig_local, use_container_width=True)

        p_left, p_right = st.columns(2)
        with p_left:
            if local_exp.get("plots", {}).get("waterfall_b64"):
                _show_b64_image(local_exp["plots"]["waterfall_b64"], "Official SHAP Waterfall Plot")
        with p_right:
            if local_exp.get("plots", {}).get("force_b64"):
                _show_b64_image(local_exp["plots"]["force_b64"], "SHAP Force Attribution Plot")

        pos_col, neg_col = st.columns(2)
        with pos_col:
            st.markdown("**Positive Contributors (Push Toward Class)**")
            st.dataframe(
                pd.DataFrame(local_exp["positive_contributions"])[
                    ["feature", "feature_value", "shap_value"]
                ]
                if local_exp["positive_contributions"]
                else pd.DataFrame(columns=["feature", "feature_value", "shap_value"]),
                use_container_width=True,
                hide_index=True,
            )
        with neg_col:
            st.markdown("**Negative Contributors (Push Away From Class)**")
            st.dataframe(
                pd.DataFrame(local_exp["negative_contributions"])[
                    ["feature", "feature_value", "shap_value"]
                ]
                if local_exp["negative_contributions"]
                else pd.DataFrame(columns=["feature", "feature_value", "shap_value"]),
                use_container_width=True,
                hide_index=True,
            )
