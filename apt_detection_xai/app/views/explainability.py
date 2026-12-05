"""Page 3: Explainable AI — Global SHAP, Local Event Inspector, Attack-Wise Summaries & SHAP vs LIME."""

from __future__ import annotations

import base64

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.components.benchmark_loader import load_benchmark_catalog_and_cache
from app.components.service_client import BackendClient
from app.components.styling import render_page_header, render_synthetic_notice
from src.datasets import load_or_create_demo_dataset


def _show_b64_image(b64_str: str, caption: str) -> None:
    img_bytes = base64.b64decode(b64_str)
    st.image(img_bytes, caption=caption, width="stretch")


def render(client: BackendClient) -> None:
    render_page_header(
        "Explainable AI (SHAP & LIME)",
        "Global SHAP summaries, event-level waterfall and force attributions, cross-attack feature importance (Portmap, SYN Flood, HTTP Flood, Slowloris, 5G PFCP), and SHAP–LIME consistency analysis.",
    )

    model_meta = client.get_model_status()
    render_synthetic_notice(model_meta.get("is_synthetic", False), model_meta.get("dataset_name", ""))

    st.markdown(
        """
        <div class="science-note">
            <strong>Correlation vs. Causation Notice:</strong> SHAP and LIME attributions quantify how observed
            features shifted the classifier prediction relative to the baseline. High attribution reflects
            learned predictive association rather than definitive causal proof of intrusion.
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_global, tab_local, tab_attack_shap, tab_shap_lime = st.tabs([
        "Global SHAP (Active Model)",
        "Local Event Inspector",
        "Attack-Wise Global SHAP & Feature Ranking",
        "SHAP vs. LIME Cross-Validation & Latency",
    ])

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
                st.plotly_chart(fig_bar, width="stretch")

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
                    st.plotly_chart(fig_bs, width="stretch")

            st.subheader("Global Feature Contribution Ranking Table")
            st.dataframe(rank_df, width="stretch", hide_index=True)

    with tab_local:
        active = st.session_state.get("latest_detection")
        raw_df = st.session_state.get("latest_raw_df")

        if not active or raw_df is None:
            st.info("No active detection batch in session. Load a demonstration batch to inspect event-level SHAP attributions.")
            if st.button("Load & Analyze Demonstration Batch", type="primary"):
                with st.spinner("Running detection + SHAP..."):
                    res = client.detect_demo(max_rows=200)
                    st.session_state["latest_detection"] = res
                    st.session_state["latest_raw_df"] = load_or_create_demo_dataset().tail(200).reset_index(drop=True)
                st.rerun()
        else:
            predictions = active["predictions"]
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

            st.markdown("#### Human-Readable Explanation")
            st.success(local_exp["human_readable_explanation"])

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Model Prediction", local_exp["model_predicted_class"])
            m2.metric("Explained Class", local_exp["predicted_class"])
            m3.metric("Class Vote Share", f"{local_exp['predicted_probability']:.3f}")
            m4.metric("Risk Score", f"{selected_pred['risk_score']} ({selected_pred['severity_level']})")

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
                st.plotly_chart(fig_local, width="stretch")

            p_left, p_right = st.columns(2)
            with p_left:
                if local_exp.get("plots", {}).get("waterfall_b64"):
                    _show_b64_image(local_exp["plots"]["waterfall_b64"], "SHAP Waterfall Plot")
            with p_right:
                if local_exp.get("plots", {}).get("force_b64"):
                    _show_b64_image(local_exp["plots"]["force_b64"], "SHAP Force Attribution Plot")

            pos_col, neg_col = st.columns(2)
            with pos_col:
                st.markdown("**Positive Contributors (Push Toward Class)**")
                st.dataframe(
                    pd.DataFrame(local_exp["positive_contributions"])[["feature", "feature_value", "shap_value"]]
                    if local_exp["positive_contributions"]
                    else pd.DataFrame(columns=["feature", "feature_value", "shap_value"]),
                    width="stretch",
                    hide_index=True,
                )
            with neg_col:
                st.markdown("**Negative Contributors (Push Away From Class)**")
                st.dataframe(
                    pd.DataFrame(local_exp["negative_contributions"])[["feature", "feature_value", "shap_value"]]
                    if local_exp["negative_contributions"]
                    else pd.DataFrame(columns=["feature", "feature_value", "shap_value"]),
                    width="stretch",
                    hide_index=True,
                )

    attacks, models, cache_mem = load_benchmark_catalog_and_cache(client)
    attack_map = {a["key"]: a for a in attacks}
    model_map = {m["key"]: m for m in models}

    with tab_attack_shap:
        if not attacks or not cache_mem:
            st.info("No attack SHAP summaries cached yet.")
        else:
            st.subheader("SHAP Global Summary Plots by Attack Type")
            cols = st.columns(2)
            for idx, a in enumerate(attacks):
                ak = a["key"]
                if ak not in cache_mem:
                    continue
                payload = cache_mem[ak]
                with cols[idx % 2]:
                    st.markdown(f"**{payload['attack_name']}** (`{payload['dataset_family']}`)")
                    if payload.get("global_beeswarm_b64"):
                        _show_b64_image(payload["global_beeswarm_b64"], f"{payload['attack_name']} Global SHAP Summary")

            st.markdown("---")
            avail_keys = [a["key"] for a in attacks if a["key"] in cache_mem]
            sel_ak = st.selectbox(
                "Select Attack for Top-30 Feature Ranking (40% ANOVA + 60% Global SHAP)",
                options=avail_keys,
                format_func=lambda k: f"{attack_map[k]['attack_name']} ({attack_map[k]['dataset_family']})",
                key="xai_top30_ak",
            )
            st.dataframe(
                pd.DataFrame(cache_mem[sel_ak]["top_features_table"]),
                width="stretch",
                hide_index=True,
            )

    with tab_shap_lime:
        if not attacks or not models or not cache_mem:
            st.info("No multi-model SHAP/LIME analysis available yet.")
        else:
            st.subheader("Live Local SHAP & LIME Comparison (Any Model & Attack)")
            c1, c2, c3, c4 = st.columns([1.2, 1.4, 0.9, 0.9])
            with c1:
                ak = st.selectbox(
                    "Attack",
                    options=[a["key"] for a in attacks],
                    format_func=lambda k: attack_map[k]["attack_name"],
                    key="live_xai_attack",
                )
            with c2:
                mk = st.selectbox(
                    "Classifier (ML / DL)",
                    options=[m["key"] for m in models],
                    format_func=lambda k: f"{model_map[k]['display_name']} [{model_map[k]['family']}]",
                    key="live_xai_model",
                )
            with c3:
                sub_opts = (
                    ["Top 10", "All Features", "Top 30", "Top 20", "Top 5"]
                    if attack_map[ak]["supports_feature_reduction"]
                    else ["All Features"]
                )
                sub_lbl = st.selectbox("Feature Set", sub_opts, key="live_xai_sub")
            with c4:
                samp_off = st.number_input("Attack Sample #", min_value=0, max_value=100, value=0, step=1)

            lime_n = st.slider("LIME Perturbations", min_value=200, max_value=5000, value=1500, step=100)

            if st.button("Generate Side-by-Side SHAP & LIME Explanations", type="primary"):
                with st.spinner(
                    f"Computing SHAP + LIME ({lime_n} samples) for {model_map[mk]['display_name']} on {attack_map[ak]['attack_name']}..."
                ):
                    st.session_state["live_xai_result"] = client.explain_benchmark_local(
                        attack_key=ak,
                        model_key=mk,
                        feature_subset_label=sub_lbl,
                        sample_offset=int(samp_off),
                        lime_num_samples=int(lime_n),
                    )

            exp_res = st.session_state.get("live_xai_result")
            if exp_res:
                m1, m2, m3, m4, m5 = st.columns(5)
                m1.metric("P(Attack)", f"{exp_res['probabilities']['Attack']:.3f}")
                m2.metric("SHAP Output (Base)", f"{exp_res['shap_output_value']:.3f} ({exp_res['shap_base_value']:.3f})")
                m3.metric("SHAP Time (s)", f"{exp_res['shap_time_s']:.4f}s")
                m4.metric("LIME Time (s)", f"{exp_res['lime_time_s']:.4f}s")
                cons = exp_res["consistency"]
                m5.metric("Consistency kappa", f"{cons['kappa']:.2f} (gamma={cons['gamma']})")

                p_left, p_right = st.columns(2)
                with p_left:
                    _show_b64_image(exp_res["shap_plot_b64"], "SHAP Local Attribution")
                    st.dataframe(pd.DataFrame(exp_res["shap_contributions"][:10]), width="stretch", hide_index=True)
                with p_right:
                    _show_b64_image(exp_res["lime_plot_b64"], "LIME Local Surrogate Attribution")
                    st.dataframe(pd.DataFrame(exp_res["lime_contributions"][:10]), width="stretch", hide_index=True)

                st.info(
                    f"Top-5 SHAP: `{cons.get('shap_top', [])}` | Top-5 LIME: `{cons.get('lime_top', [])}` | "
                    f"Agreement: `{cons.get('shared_features', [])}` (kappa = {cons['kappa']})"
                )

            st.markdown("---")
            avail_keys = [a["key"] for a in attacks if a["key"] in cache_mem]
            sel_ak_mat = st.selectbox(
                "Select Attack for All-Model Consistency & Latency Analysis",
                options=avail_keys,
                format_func=lambda k: f"{attack_map[k]['attack_name']} ({attack_map[k]['dataset_family']})",
                key="mat_ak",
            )
            payload = cache_mem[sel_ak_mat]
            local_list = payload.get("local_xai_comparisons", [])
            comp_rows = []
            for item in local_list:
                c = item["consistency"]
                comp_rows.append(
                    {
                        "Model": item["model_name"],
                        "Family": item["model_family"],
                        "Subset": item["feature_subset"],
                        "P(Attack)": item["probabilities"]["Attack"],
                        "SHAP Base": item["shap_base_value"],
                        "SHAP Out": item["shap_output_value"],
                        "SHAP Top-3": ", ".join(x["feature"] for x in item["shap_top_features"][:3]),
                        "LIME Top-3": ", ".join(x["feature"] for x in item["lime_top_features"][:3]),
                        "Kappa": c["kappa"],
                        "Flag gamma": c["gamma"],
                        "SHAP Time (s)": item["shap_time_s"],
                        "LIME Time (s)": item["lime_time_s"],
                    }
                )
            st.dataframe(pd.DataFrame(comp_rows), width="stretch", hide_index=True)

            t_df = pd.DataFrame(payload["model_results"])
            subset_order = ["All Features", "Top 30", "Top 20", "Top 10", "Top 5"]
            p_ord = [s for s in subset_order if s in t_df["feature_subset"].unique()]
            tc1, tc2 = st.columns(2)
            with tc1:
                fig_st = px.line(
                    t_df,
                    x="feature_subset",
                    y="shap_time_s",
                    color="model_name",
                    markers=True,
                    category_orders={"feature_subset": p_ord},
                    title=f"SHAP Execution Time (s) Across Feature Sets — {payload['attack_name']}",
                )
                fig_st.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#e2e8f0", height=400)
                st.plotly_chart(fig_st, width="stretch")
            with tc2:
                fig_lt = px.line(
                    t_df,
                    x="feature_subset",
                    y="lime_time_s",
                    color="model_name",
                    markers=True,
                    category_orders={"feature_subset": p_ord},
                    title=f"LIME Execution Time (s) Across Feature Sets — {payload['attack_name']}",
                )
                fig_lt.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#e2e8f0", height=400)
                st.plotly_chart(fig_lt, width="stretch")
