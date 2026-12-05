"""Page 5: Model Performance — Active Dataset (All 26 ML+DL) & Multi-Attack Benchmark."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.components.benchmark_loader import load_benchmark_catalog_and_cache
from app.components.service_client import BackendClient
from app.components.styling import render_kpi_card, render_page_header, render_synthetic_notice


def _render_individual_apt_model_detail(m_rec: dict, key_prefix: str = "sel") -> None:
    """Render detailed per-class metrics, confusion matrix, and SHAP/LIME summary for one model."""
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("Accuracy", f"{m_rec['accuracy']*100:.2f}%", f"{m_rec['model_family']} | {m_rec['model_category']}", "#38bdf8")
    with k2:
        render_kpi_card("Macro F1", f"{m_rec['f1_macro']*100:.2f}%", f"Weighted F1: {m_rec['f1_weighted']*100:.2f}%", "#818cf8")
    with k3:
        render_kpi_card("Macro Recall", f"{m_rec['recall_macro']*100:.2f}%", f"Precision: {m_rec['precision_macro']*100:.2f}%", "#10b981")
    with k4:
        roc_v = m_rec.get("roc_auc_macro")
        pr_v = m_rec.get("pr_auc_macro")
        render_kpi_card(
            "ROC-AUC (OvR)",
            f"{roc_v*100:.2f}%" if roc_v is not None else "N/A",
            f"PR-AUC: {f'{pr_v*100:.2f}%' if pr_v is not None else 'N/A'}",
            "#38bdf8",
        )
    with k5:
        render_kpi_card(
            "Alert FPR",
            f"{m_rec['overall_false_positive_rate']*100:.2f}%",
            f"Train: {m_rec['train_time_s']}s | Kappa: {m_rec['kappa_consistency']}",
            "#f59e0b",
        )

    cm_col, rep_col = st.columns([0.95, 1.3])
    cls_names = m_rec.get("class_names", ["Benign", "Suspicious", "Malicious"])
    cm = m_rec.get("confusion_matrix", [])

    with cm_col:
        if cm:
            fig_cm = px.imshow(
                cm,
                x=cls_names,
                y=cls_names,
                text_auto=True,
                color_continuous_scale="Blues",
                labels=dict(x="Predicted", y="Actual", color="Count"),
                title=f"Confusion Matrix — {m_rec['model_name']}",
            )
            fig_cm.update_layout(
                coloraxis_showscale=False,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="#e2e8f0",
                height=320,
            )
            st.plotly_chart(fig_cm, width="stretch", key=f"cm_{key_prefix}_{m_rec.get('model_key', m_rec['model_name'])}")

    with rep_col:
        st.markdown(f"**Per-Class Security Metrics — {m_rec['model_name']}**")
        per_cls = m_rec.get("per_class_metrics", {})
        cls_rows = []
        for cname in cls_names:
            d = per_cls.get(cname, {})
            cls_rows.append(
                {
                    "Class": cname,
                    "Precision (%)": round(d.get("precision", 0.0) * 100, 2),
                    "Recall (%)": round(d.get("recall", 0.0) * 100, 2),
                    "F1-Score (%)": round(d.get("f1_score", 0.0) * 100, 2),
                    "FPR (%)": round(d.get("false_positive_rate", 0.0) * 100, 2),
                    "ROC-AUC (%)": round(d["roc_auc"] * 100, 2) if "roc_auc" in d else None,
                    "PR-AUC (%)": round(d["pr_auc"] * 100, 2) if "pr_auc" in d else None,
                    "Support": d.get("support", 0),
                }
            )
        st.dataframe(pd.DataFrame(cls_rows), width="stretch", hide_index=True)

        x1, x2 = st.columns(2)
        with x1:
            st.caption(f"SHAP Top-5 ({m_rec.get('shap_time_s', 0)}s)")
            st.dataframe(pd.DataFrame(m_rec.get("shap_top_5", [])), width="stretch", hide_index=True)
        with x2:
            st.caption(f"LIME Top-5 ({m_rec.get('lime_time_s', 0)}s)")
            st.dataframe(pd.DataFrame(m_rec.get("lime_top_5", [])), width="stretch", hide_index=True)


def render(client: BackendClient) -> None:
    render_page_header(
        "Model Performance & Experimental Evaluation",
        "Comprehensive evaluation across all 26 ML & DL models: comparative tables, detailed per-model per-class breakdowns, feature-set trends, confusion matrices, SHAP/LIME consistency, and ablation experiments.",
    )

    meta = client.get_model_status()
    render_synthetic_notice(meta.get("is_synthetic", False), meta.get("dataset_name", ""))

    tab_apt, tab_multi, tab_trends, tab_cm = st.tabs([
        "Active Dataset — All 26 ML & DL Models",
        "Multi-Attack Comparison (Portmap, SYN, HTTP, Slowloris, 5G PFCP)",
        "Feature-Set Performance Trends",
        "Confusion Matrices & Ablation",
    ])

    with tab_apt:
        all_models_eval = meta.get("all_models_evaluation", [])
        metrics = meta.get("evaluation_metrics", {})

        if not all_models_eval and not metrics:
            st.warning("No evaluation metrics found. Train models on the Threat Detection page first.")
        else:
            if all_models_eval:
                st.subheader(f"All {len(all_models_eval)} ML & DL Models — Comparative Performance Table ({meta.get('dataset_name', '')})")
                fam_sel = st.multiselect("Filter Model Family", ["ML", "DL"], default=["ML", "DL"], key="apt_fam_filter")
                filtered_models = [m for m in all_models_eval if m["model_family"] in fam_sel]

                comp_df = pd.DataFrame(
                    [
                        {
                            "Model": m["model_name"],
                            "Family": m["model_family"],
                            "Category": m["model_category"],
                            "Accuracy (%)": round(m["accuracy"] * 100, 2),
                            "Precision (%)": round(m["precision_macro"] * 100, 2),
                            "Recall (%)": round(m["recall_macro"] * 100, 2),
                            "F1 Macro (%)": round(m["f1_macro"] * 100, 2),
                            "F1 Weighted (%)": round(m["f1_weighted"] * 100, 2),
                            "ROC-AUC (%)": round(m["roc_auc_macro"] * 100, 2) if m.get("roc_auc_macro") is not None else None,
                            "PR-AUC (%)": round(m["pr_auc_macro"] * 100, 2) if m.get("pr_auc_macro") is not None else None,
                            "Alert FPR (%)": round(m["overall_false_positive_rate"] * 100, 2),
                            "Train Time (s)": m["train_time_s"],
                            "Infer (ms/evt)": m["infer_time_ms_per_sample"],
                            "SHAP (s)": m["shap_time_s"],
                            "LIME (s)": m["lime_time_s"],
                            "Kappa": m["kappa_consistency"],
                        }
                        for m in filtered_models
                    ]
                )
                st.dataframe(comp_df, width="stretch", hide_index=True)

                fig_comp = px.bar(
                    comp_df.sort_values("F1 Macro (%)", ascending=True),
                    x="F1 Macro (%)",
                    y="Model",
                    color="Family",
                    orientation="h",
                    color_discrete_map={"ML": "#38bdf8", "DL": "#a78bfa"},
                    title="Macro F1 Score (%) Comparison — All ML & DL Models",
                )
                fig_comp.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#e2e8f0", height=620)
                st.plotly_chart(fig_comp, width="stretch")

                st.markdown("---")
                st.subheader("Detailed Individual Model View")
                model_names = [m["model_name"] for m in all_models_eval]
                chosen_name = st.selectbox("Select Any Individual ML or DL Model", model_names, key="apt_indiv_model")
                chosen_rec = next(m for m in all_models_eval if m["model_name"] == chosen_name)
                _render_individual_apt_model_detail(chosen_rec, key_prefix="selected")

                with st.expander("Expand Detailed Per-Class Tables for All 26 Models Individually", expanded=False):
                    for idx_m, m_rec in enumerate(all_models_eval):
                        st.markdown(f"### {m_rec['model_name']} (`{m_rec['model_family']}` — {m_rec['model_category']})")
                        _render_individual_apt_model_detail(m_rec, key_prefix=f"exp_{idx_m}")
                        st.markdown("---")

            elif metrics:
                st.info("Showing primary model metrics. Click **Generate Fresh Synthetic Data & Train All 26 ML + DL Models** on Threat Detection to populate all 26 models.")
                _render_individual_apt_model_detail(
                    {
                        "model_name": "Random Forest",
                        "model_family": "ML",
                        "model_category": "Bagged Trees",
                        "train_time_s": 0.0,
                        "kappa_consistency": 0.0,
                        "shap_top_5": [],
                        "lime_top_5": [],
                        **metrics,
                    }
                )

            if metrics:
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

                roc_curves = metrics.get("roc_curves", {})
                pr_curves = metrics.get("pr_curves", {})
                if roc_curves or pr_curves:
                    rc1, rc2 = st.columns(2)
                    with rc1:
                        fig_roc = go.Figure()
                        for cname, pts in roc_curves.items():
                            fig_roc.add_trace(
                                go.Scatter(x=pts["fpr"], y=pts["tpr"], mode="lines", name=f"{cname} (AUC={pts['auc']:.3f})")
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
                        st.plotly_chart(fig_roc, width="stretch")

                    with rc2:
                        fig_pr = go.Figure()
                        for cname, pts in pr_curves.items():
                            fig_pr.add_trace(
                                go.Scatter(x=pts["recall"], y=pts["precision"], mode="lines", name=f"{cname} (AP={pts['ap']:.3f})")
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
                        st.plotly_chart(fig_pr, width="stretch")

            cv = meta.get("cross_validation", {})
            if cv.get("performed"):
                st.subheader("Cross-Validation & Feature-Group Ablation Study")
                st.markdown(
                    f"**Method:** `{cv.get('cv_method')}` | "
                    f"**Accuracy:** `{cv.get('accuracy_mean', 0):.4f} ± {cv.get('accuracy_std', 0):.4f}` | "
                    f"**Macro F1:** `{cv.get('f1_macro_mean', 0):.4f} ± {cv.get('f1_macro_std', 0):.4f}` | "
                    f"**Macro Recall:** `{cv.get('recall_macro_mean', 0):.4f} ± {cv.get('recall_macro_std', 0):.4f}`"
                )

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
                fig_abl.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#e2e8f0", height=420)
                st.plotly_chart(fig_abl, width="stretch")
                st.dataframe(abl_df, width="stretch", hide_index=True)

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
                            "Accuracy": round(e["metrics"].get("accuracy", 0.0), 4),
                            "Macro F1": round(e["metrics"].get("f1_macro", 0.0), 4),
                            "Macro Recall": round(e["metrics"].get("recall_macro", 0.0), 4),
                        }
                        for e in experiments
                    ]
                )
                st.dataframe(exp_df, width="stretch", hide_index=True)

    # Shared multi-attack / multi-model data for Tabs 2, 3, 4
    attacks, _, cache_mem = load_benchmark_catalog_and_cache(client)
    attack_map = {a["key"]: a for a in attacks}
    avail_keys = [a["key"] for a in attacks if a["key"] in cache_mem]

    if not attacks or not avail_keys:
        with tab_multi:
            st.info("No multi-attack comparison datasets are available yet.")
        return

    with tab_multi:
        c1, c2, c3 = st.columns([1.3, 0.9, 1.3])
        with c1:
            sel_attack = st.selectbox(
                "Attack Dataset",
                options=avail_keys,
                format_func=lambda k: f"{attack_map[k]['attack_name']} ({attack_map[k]['dataset_family']} | {attack_map[k]['feature_count']} feats)",
                key="perf_sel_attack",
            )
        with c2:
            lime_samples = st.select_slider("LIME Perturbations", options=[200, 300, 500, 1000], value=300, key="perf_lime_n")
        with c3:
            st.write("")
            btn_one = st.button("Re-Run Selected Attack (All 26 Models)", type="primary")
            btn_all = st.button("Generate & Train All 26 Models (All 6 Attacks)")

        if btn_one:
            with st.spinner(f"Training & evaluating all 26 ML + DL models on {attack_map[sel_attack]['attack_name']}..."):
                cache_mem[sel_attack] = client.run_benchmark(attack_key=sel_attack, lime_num_samples=lime_samples)
            st.success(f"Updated {attack_map[sel_attack]['attack_name']} results across all 26 models.")

        if btn_all:
            prog = st.progress(0.0, text="Training all 26 models across all 6 attack datasets...")
            for idx, ak in enumerate(avail_keys):
                prog.progress(idx / len(avail_keys), text=f"Training 26 models on {attack_map[ak]['attack_name']}...")
                cache_mem[ak] = client.run_benchmark(attack_key=ak, lime_num_samples=lime_samples)
            prog.progress(1.0, text="All 6 attack benchmarks completed.")
            st.success("Trained all 26 ML + DL models across all 6 attacks!")

        with st.expander("Upload Real Dataset (CIC-DDoS2019 / CICIoT2023 / 5G PFCP)", expanded=False):
            up_file = st.file_uploader("Upload CSV / JSON / Parquet", type=["csv", "json", "jsonl", "parquet"], key="perf_up")
            if up_file is not None and st.button("Evaluate Uploaded Dataset Across All 26 Models"):
                with st.spinner("Running full 26-model ML + DL evaluation on uploaded file..."):
                    cache_mem[sel_attack] = client.upload_benchmark(sel_attack, up_file.getvalue(), up_file.name, lime_num_samples=lime_samples)
                st.success("Uploaded dataset evaluation complete!")

        active_res = cache_mem[sel_attack]
        res_df = pd.DataFrame(active_res["model_results"])
        subsets = active_res["feature_subsets_evaluated"]
        default_sub = "Top 10" if "Top 10" in subsets else subsets[0]

        f1_col, f2_col = st.columns([1.0, 1.0])
        with f1_col:
            chosen_sub = st.selectbox("Feature Subset", subsets, index=subsets.index(default_sub), key="perf_sub")
        with f2_col:
            fam_filter = st.multiselect("Model Family", ["ML", "DL"], default=["ML", "DL"], key="perf_fam")

        lb_df = res_df[(res_df["feature_subset"] == chosen_sub) & (res_df["model_family"].isin(fam_filter))].sort_values("f1_score", ascending=False)
        display_cols = [
            "model_name", "model_family", "model_category", "feature_count",
            "accuracy", "precision", "specificity", "recall", "f1_score", "roc_auc", "fpr",
            "train_time_s", "infer_time_ms_per_sample", "shap_time_s", "lime_time_s", "kappa_consistency",
        ]
        st.dataframe(lb_df[display_cols], width="stretch", hide_index=True)

        fig_lb = px.bar(
            lb_df.sort_values("f1_score", ascending=True),
            x="f1_score",
            y="model_name",
            color="model_family",
            orientation="h",
            color_discrete_map={"ML": "#38bdf8", "DL": "#a78bfa"},
            title=f"All 26 ML & DL Models F1 Score (%) — {active_res['attack_name']} ({chosen_sub})",
        )
        fig_lb.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#e2e8f0", height=620)
        st.plotly_chart(fig_lb, width="stretch")

        st.subheader("Individual Model Metrics Across Feature Subsets")
        all_model_names = list(dict.fromkeys(res_df["model_name"].tolist()))
        sel_model_name = st.selectbox("Select Model", all_model_names, key="perf_indiv_m")
        indiv_df = res_df[res_df["model_name"] == sel_model_name][
            ["feature_subset", "feature_count", "accuracy", "precision", "specificity", "recall", "f1_score", "roc_auc", "fpr", "train_time_s", "shap_time_s", "lime_time_s", "kappa_consistency"]
        ]
        st.dataframe(indiv_df, width="stretch", hide_index=True)

        with st.expander("View All 26 Individual Model Tables Together", expanded=False):
            for mname in all_model_names:
                st.markdown(f"**{mname}**")
                st.dataframe(
                    res_df[res_df["model_name"] == mname][
                        ["feature_subset", "feature_count", "accuracy", "precision", "specificity", "recall", "f1_score", "roc_auc", "fpr"]
                    ],
                    width="stretch",
                    hide_index=True,
                )

    with tab_trends:
        t1, t2 = st.columns([1.2, 1.0])
        with t1:
            sel_ak_tr = st.selectbox(
                "Attack Dataset",
                options=avail_keys,
                format_func=lambda k: f"{attack_map[k]['attack_name']} ({attack_map[k]['dataset_family']})",
                key="tr_ak",
            )
        with t2:
            metric_choice = st.selectbox(
                "Metric",
                ["f1_score", "accuracy", "recall", "precision", "specificity", "roc_auc"],
                key="tr_metric",
            )

        tr_res = cache_mem[sel_ak_tr]
        tr_df = pd.DataFrame(tr_res["model_results"])
        subset_order = ["All Features", "Top 5", "Top 10", "Top 20", "Top 30"]
        present_order = [s for s in subset_order if s in tr_df["feature_subset"].unique()]

        if len(present_order) > 1:
            fig_all = px.line(
                tr_df,
                x="feature_subset",
                y=metric_choice,
                color="model_name",
                markers=True,
                category_orders={"feature_subset": present_order},
                title=f"{metric_choice.upper()} Across Feature Subsets — All 26 ML & DL Models ({tr_res['attack_name']})",
            )
            fig_all.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#e2e8f0", height=520)
            st.plotly_chart(fig_all, width="stretch")

        ddos_loaded = [k for k in ("portmap", "syn_flood", "http_flood", "slowloris") if k in cache_mem]
        if ddos_loaded:
            st.subheader("Per-Model Trends Across Portmap, SYN Flood, HTTP Flood & Slowloris")
            all_models = list(dict.fromkeys(tr_df["model_name"].tolist()))
            sel_m = st.selectbox("Select Model for 4-Attack Trend Grid", all_models, key="trend_indiv_m")
            cols = st.columns(2)
            for idx, ak in enumerate(ddos_loaded):
                m_df = pd.DataFrame(cache_mem[ak]["model_results"])
                sub = m_df[m_df["model_name"] == sel_m].copy()
                p_ord = [s for s in subset_order if s in sub["feature_subset"].unique()]
                sub["feature_subset"] = pd.Categorical(sub["feature_subset"], categories=p_ord, ordered=True)
                sub = sub.sort_values("feature_subset")

                fig_m = go.Figure()
                fig_m.add_trace(go.Scatter(x=sub["feature_subset"], y=sub["accuracy"], mode="lines+markers", name="Accuracy (%)", line=dict(color="#f59e0b")))
                fig_m.add_trace(go.Scatter(x=sub["feature_subset"], y=sub["f1_score"], mode="lines+markers", name="F1 Score (%)", line=dict(color="#38bdf8")))
                fig_m.add_trace(go.Scatter(x=sub["feature_subset"], y=sub["recall"], mode="lines+markers", name="Recall (%)", line=dict(color="#10b981", dash="dot")))
                fig_m.update_layout(
                    title=f"{cache_mem[ak]['attack_name']} — {sel_m}",
                    yaxis_title="Score (%)",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font_color="#e2e8f0",
                    height=310,
                )
                with cols[idx % 2]:
                    st.plotly_chart(fig_m, width="stretch", key=f"trend_grid_{ak}_{idx}")

    with tab_cm:
        c_ak, c_sub = st.columns([1.2, 1.0])
        with c_ak:
            sel_ak_cm = st.selectbox(
                "Attack Dataset",
                options=avail_keys,
                format_func=lambda k: f"{attack_map[k]['attack_name']} ({attack_map[k]['dataset_family']})",
                key="cm_ak",
            )
        cm_res = cache_mem[sel_ak_cm]
        cm_df = pd.DataFrame(cm_res["model_results"])
        subsets = cm_res["feature_subsets_evaluated"]
        default_sub = "Top 10" if "Top 10" in subsets else subsets[0]
        with c_sub:
            cm_sub = st.selectbox("Feature Subset", subsets, index=subsets.index(default_sub), key="cm_sub")

        sub_df = cm_df[cm_df["feature_subset"] == cm_sub].copy()
        cm_rows = []
        for _, r in sub_df.iterrows():
            cm = r["confusion_matrix"]
            cm_rows.append(
                {
                    "Model": r["model_name"],
                    "Family": r["model_family"],
                    "TN": cm["tn"],
                    "FP": cm["fp"],
                    "FN": cm["fn"],
                    "TP": cm["tp"],
                    "Accuracy (%)": r["accuracy"],
                    "Recall (%)": r["recall"],
                    "Specificity (%)": r["specificity"],
                    "F1 (%)": r["f1_score"],
                }
            )
        st.dataframe(pd.DataFrame(cm_rows), width="stretch", hide_index=True)

        st.subheader(f"Confusion Matrices — All {len(sub_df)} Models ({cm_res['attack_name']} | {cm_sub})")
        grid_cols = st.columns(4)
        for idx, (_, r) in enumerate(sub_df.iterrows()):
            cm = r["confusion_matrix"]
            fig_cm = px.imshow(
                [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]],
                x=["Pred Benign", "Pred Attack"],
                y=["Actual Benign", "Actual Attack"],
                text_auto=True,
                color_continuous_scale="Blues",
                title=f"{r['model_name']} | F1={r['f1_score']:.2f}%",
            )
            fig_cm.update_layout(
                coloraxis_showscale=False,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="#e2e8f0",
                margin=dict(t=42, b=10, l=10, r=10),
                height=240,
            )
            with grid_cols[idx % 4]:
                st.plotly_chart(fig_cm, width="stretch", key=f"grid_cm_{cm_sub}_{r['model_key']}_{idx}")

        st.markdown("---")
        st.subheader(f"Feature Selector Ablation Study ({cm_res['attack_name']})")
        abl_df = pd.DataFrame(cm_res["ablation_results"])
        st.dataframe(
            abl_df[["model_name", "variant", "feature_count", "accuracy", "precision", "specificity", "recall", "f1_score", "shap_time_s", "lime_time_s", "kappa_consistency"]],
            width="stretch",
            hide_index=True,
        )
