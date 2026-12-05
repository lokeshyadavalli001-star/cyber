"""Multi-Model (24 ML+DL) XAI-IDS Benchmark Engine implementing the reference framework.

Implements:
- Stage 1 Preprocessing + MinMax scaling (train-fit only)
- Stage 2 Dual-stage ANOVA (40%) + Global SHAP (60%) feature ranking & Top-K subsets
- Stage 3 Multi-model (24 ML+DL) evaluation across All, Top-30, Top-20, Top-10, Top-5
- Stage 4 Local SHAP & LIME explanations, consistency coefficient (kappa), and runtime profiling
- Selector Ablation Study (Full, ANOVA-only, SHAP-only, ANOVA+SHAP, PCA, Mutual Information)
"""

from __future__ import annotations

import base64
import io
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("NUMBA_DISABLE_JIT", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.decomposition import PCA
from sklearn.feature_selection import f_classif, mutual_info_classif
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import MinMaxScaler

from .benchmark_datasets import (
    BENCHMARK_ATTACK_SPECS,
    load_benchmark_attack_data,
)
from .config import DEFAULT_RANDOM_STATE, PROCESSED_DATA_DIR, ensure_directories
from .model_zoo import MODEL_SPECS, MODEL_SPEC_MAP, build_model

try:
    from lime.lime_tabular import LimeTabularExplainer
    HAS_LIME = True
except Exception:
    HAS_LIME = False


def _fig_to_b64(fig: plt.Figure) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=140, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def _normalize_binary_shap(raw_shap: Any, expected_value: Any, n_samples: int, n_features: int) -> Tuple[np.ndarray, float]:
    """Normalize SHAP output across Tree/Linear/Kernel explainers to (n_samples, n_features) for Attack=1."""
    if isinstance(raw_shap, list):
        arr = np.asarray(raw_shap[1] if len(raw_shap) > 1 else raw_shap[0], dtype=float)
    else:
        arr = np.asarray(raw_shap, dtype=float)
        if arr.ndim == 3:
            # Take positive class index 1
            if arr.shape[2] == 2:
                arr = arr[:, :, 1]
            elif arr.shape[0] == 2:
                arr = arr[1, :, :]
            else:
                arr = arr[:, :, -1]

    if arr.ndim == 1:
        arr = arr.reshape(1, -1)

    exp_arr = np.asarray(expected_value, dtype=float).reshape(-1)
    base_val = float(exp_arr[1] if exp_arr.size > 1 else exp_arr[0])
    if arr.shape != (n_samples, n_features):
        arr = arr.reshape(n_samples, n_features)
    return arr, base_val


def _minmax_norm(arr: np.ndarray) -> np.ndarray:
    arr = np.nan_to_num(np.asarray(arr, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    lo, hi = float(arr.min()), float(arr.max())
    if hi <= lo:
        return np.zeros_like(arr)
    return (arr - lo) / (hi - lo)


def compute_feature_rankings_and_selectors(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> Dict[str, Any]:
    """Compute ANOVA F-scores, Global SHAP importances (from primary tree ensemble),
    40% ANOVA + 60% SHAP fusion, and Mutual Information rankings.
    """
    features = list(X_train.columns)
    X_arr = X_train.values

    # 1. ANOVA F-scores
    f_scores, _ = f_classif(X_arr, y_train.values)
    anova_norm = _minmax_norm(f_scores)

    # 2. Mutual Information
    mi_scores = mutual_info_classif(X_arr, y_train.values, random_state=random_state)
    mi_norm = _minmax_norm(mi_scores)

    # 3. Temporary primary model (XGBoost or HistGB fallback) for Global SHAP
    temp_model, _ = build_model("xgboost", random_state=random_state)
    temp_model.fit(X_arr, y_train.values)
    bg_sample = X_train.iloc[: min(300, len(X_train))]
    try:
        explainer = shap.TreeExplainer(temp_model)
        raw_sv = explainer.shap_values(bg_sample.values)
        shap_2d, _ = _normalize_binary_shap(
            raw_sv, explainer.expected_value, len(bg_sample), X_train.shape[1]
        )
    except Exception:
        # Safe fallback using RandomForest if XGBoost TreeExplainer fails on an environment
        rf_temp, _ = build_model("random_forest", random_state=random_state)
        rf_temp.fit(X_arr, y_train.values)
        explainer = shap.TreeExplainer(rf_temp)
        raw_sv = explainer.shap_values(bg_sample.values)
        shap_2d, _ = _normalize_binary_shap(
            raw_sv, explainer.expected_value, len(bg_sample), X_train.shape[1]
        )

    mean_abs_shap = np.mean(np.abs(shap_2d), axis=0)
    shap_norm = _minmax_norm(mean_abs_shap)

    # 4. Paper Stage 2 Fusion: 40% ANOVA + 60% Global SHAP
    fused_scores = 0.40 * anova_norm + 0.60 * shap_norm

    rows: List[Dict[str, Any]] = []
    for idx, fname in enumerate(features):
        rows.append(
            {
                "feature": fname,
                "anova_norm": float(anova_norm[idx]),
                "shap_mean_abs": float(mean_abs_shap[idx]),
                "shap_norm": float(shap_norm[idx]),
                "fused_score": float(fused_scores[idx]),
                "mi_norm": float(mi_norm[idx]),
            }
        )

    fused_sorted = sorted(rows, key=lambda r: r["fused_score"], reverse=True)
    for rank, item in enumerate(fused_sorted, start=1):
        item["rank"] = rank

    anova_order = [r["feature"] for r in sorted(rows, key=lambda r: r["anova_norm"], reverse=True)]
    shap_order = [r["feature"] for r in sorted(rows, key=lambda r: r["shap_norm"], reverse=True)]
    mi_order = [r["feature"] for r in sorted(rows, key=lambda r: r["mi_norm"], reverse=True)]
    fused_order = [r["feature"] for r in fused_sorted]

    # Render official SHAP beeswarm global summary plot on bg_sample
    plt.figure(figsize=(8.2, 5.4))
    shap.summary_plot(
        shap_2d,
        bg_sample,
        feature_names=features,
        max_display=min(20, len(features)),
        show=False,
    )
    beeswarm_b64 = _fig_to_b64(plt.gcf())

    # Also store interactive beeswarm sample points (top 15 features, max 200 rows)
    top_15_names = shap_order[: min(15, len(shap_order))]
    top_15_indices = [features.index(fn) for fn in top_15_names]
    beeswarm_points = []
    sub_n = min(180, len(bg_sample))
    for f_idx, fname in zip(top_15_indices, top_15_names):
        col_vals = bg_sample[fname].values[:sub_n]
        for s_idx in range(sub_n):
            beeswarm_points.append(
                {
                    "feature": fname,
                    "shap_value": float(shap_2d[s_idx, f_idx]),
                    "feature_value": float(col_vals[s_idx]),
                }
            )

    return {
        "ranking_table": fused_sorted,
        "fused_order": fused_order,
        "anova_order": anova_order,
        "shap_order": shap_order,
        "mi_order": mi_order,
        "global_beeswarm_b64": beeswarm_b64,
        "beeswarm_points": beeswarm_points,
    }


def evaluate_binary_predictions(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> Dict[str, Any]:
    """Compute Accuracy, Precision, Specificity, Recall, F1, ROC-AUC, FPR, and Confusion Matrix."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    try:
        roc_auc = float(roc_auc_score(y_true, y_prob))
    except Exception:
        roc_auc = 0.5

    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)) * 100.0, 3),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)) * 100.0, 3),
        "specificity": round(specificity * 100.0, 3),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)) * 100.0, 3),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)) * 100.0, 3),
        "roc_auc": round(roc_auc * 100.0, 3),
        "fpr": round(fpr * 100.0, 3),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def _explain_single_model_shap(
    model: Any,
    model_meta: Dict[str, Any],
    X_train_sub: np.ndarray,
    x_row: np.ndarray,
    feature_names: List[str],
) -> Tuple[np.ndarray, float, float]:
    """Compute local SHAP values for 1 sample across any ML or DL model, measuring latency."""
    t0 = time.perf_counter()
    n_features = len(feature_names)
    x_2d = x_row.reshape(1, -1)

    shap_vec: Optional[np.ndarray] = None
    base_val: float = 0.5

    if model_meta.get("supports_treeshap"):
        try:
            explainer = shap.TreeExplainer(model)
            raw_sv = explainer.shap_values(x_2d)
            sv_2d, base_val = _normalize_binary_shap(raw_sv, explainer.expected_value, 1, n_features)
            shap_vec = sv_2d[0]
        except Exception:
            shap_vec = None

    if shap_vec is None:
        # Model-agnostic KernelSHAP with compact background summary
        bg_k = min(15, len(X_train_sub))
        rng = np.random.default_rng(42)
        bg_idx = rng.choice(len(X_train_sub), size=bg_k, replace=False)
        bg = X_train_sub[bg_idx]

        def _pred_pos(arr: np.ndarray) -> np.ndarray:
            probs = model.predict_proba(arr)
            return probs[:, 1] if probs.shape[1] > 1 else probs[:, 0]

        explainer = shap.KernelExplainer(_pred_pos, bg)
        raw_sv = explainer.shap_values(x_2d, nsamples=64, silent=True)
        sv_2d, base_val = _normalize_binary_shap(raw_sv, explainer.expected_value, 1, n_features)
        shap_vec = sv_2d[0]

    elapsed = time.perf_counter() - t0
    return shap_vec, float(base_val), float(elapsed)


def _explain_single_model_lime(
    model: Any,
    X_train_sub: np.ndarray,
    x_row: np.ndarray,
    feature_names: List[str],
    num_samples: int = 500,
    random_state: int = 42,
) -> Tuple[Dict[str, float], List[Dict[str, Any]], float]:
    """Compute local LIME explanation for 1 sample across any ML or DL model, measuring latency."""
    t0 = time.perf_counter()

    def _pred_fn(arr: np.ndarray) -> np.ndarray:
        probs = model.predict_proba(arr)
        if probs.shape[1] == 1:
            return np.hstack([1.0 - probs, probs])
        return probs

    probs_row = _pred_fn(x_row.reshape(1, -1))[0]
    prob_dict = {"Benign": round(float(probs_row[0]), 4), "Attack": round(float(probs_row[1]), 4)}

    contributions: List[Dict[str, Any]] = []
    if HAS_LIME:
        explainer = LimeTabularExplainer(
            training_data=X_train_sub,
            feature_names=feature_names,
            class_names=["Benign", "Attack"],
            mode="classification",
            discretize_continuous=True,
            random_state=random_state,
        )
        exp = explainer.explain_instance(
            x_row,
            _pred_fn,
            num_features=min(10, len(feature_names)),
            num_samples=num_samples,
        )
        # Map rule strings back to exact feature names
        local_list = exp.as_list(label=1)
        for rule_str, weight in local_list:
            matched_feat = next(
                (fn for fn in sorted(feature_names, key=len, reverse=True) if fn in rule_str),
                rule_str,
            )
            contributions.append(
                {
                    "feature": matched_feat,
                    "rule": rule_str,
                    "weight": float(weight),
                }
            )
    else:
        # Pure sklearn perturbation + Ridge surrogate fallback
        rng = np.random.default_rng(random_state)
        stds = np.std(X_train_sub, axis=0) + 1e-6
        noise = rng.normal(0.0, 0.25, size=(num_samples, len(feature_names))) * stds
        perturbed = x_row + noise
        preds = _pred_fn(perturbed)[:, 1]
        dists = np.linalg.norm(noise / stds, axis=1)
        weights = np.exp(-(dists ** 2) / (0.75 * len(feature_names)))
        surrogate = Ridge(alpha=1.0).fit(perturbed, preds, sample_weight=weights)
        for idx, fn in enumerate(feature_names):
            contributions.append(
                {
                    "feature": fn,
                    "rule": f"{fn} = {x_row[idx]:.3f}",
                    "weight": float(surrogate.coef_[idx] * stds[idx]),
                }
            )
        contributions.sort(key=lambda c: abs(c["weight"]), reverse=True)
        contributions = contributions[: min(10, len(contributions))]

    elapsed = time.perf_counter() - t0
    return prob_dict, contributions, float(elapsed)


def compute_shap_lime_consistency(
    shap_contribs: List[Dict[str, Any]],
    lime_contribs: List[Dict[str, Any]],
    top_l: int = 5,
) -> Dict[str, Any]:
    """Compute consistency coefficient kappa = |S_SHAP intersect S_LIME| / l and flag gamma."""
    l_eff = min(top_l, len(shap_contribs), len(lime_contribs))
    if l_eff == 0:
        return {"kappa": 0.0, "gamma": 0, "top_l": 0, "shared_features": []}
    s_shap = [c["feature"] for c in sorted(shap_contribs, key=lambda x: abs(x["shap_value"]), reverse=True)[:l_eff]]
    s_lime = [c["feature"] for c in sorted(lime_contribs, key=lambda x: abs(x["weight"]), reverse=True)[:l_eff]]
    shared = [f for f in s_shap if f in set(s_lime)]
    kappa = float(len(shared) / l_eff)
    return {
        "kappa": round(kappa, 4),
        "gamma": int(kappa >= 0.50),
        "top_l": l_eff,
        "shap_top": s_shap,
        "lime_top": s_lime,
        "shared_features": shared,
    }


def explain_model_instance_live(
    attack_key: str,
    model_key: str,
    feature_subset_label: str = "Top 10",
    sample_offset: int = 0,
    lime_num_samples: int = 2000,
    uploaded_bytes: Optional[bytes] = None,
    uploaded_filename: Optional[str] = None,
) -> Dict[str, Any]:
    """Train a specific model on a specific attack + feature subset and produce full SHAP & LIME local plots."""
    X_df, y_s, data_meta = load_benchmark_attack_data(
        attack_key, uploaded_bytes=uploaded_bytes, uploaded_filename=uploaded_filename
    )
    X_tr_raw, X_te_raw, y_tr, y_te = train_test_split(
        X_df, y_s, test_size=0.25, stratify=y_s, random_state=DEFAULT_RANDOM_STATE
    )
    scaler = MinMaxScaler()
    X_tr_sc = pd.DataFrame(scaler.fit_transform(X_tr_raw), columns=X_df.columns)
    X_te_sc = pd.DataFrame(scaler.transform(X_te_raw), columns=X_df.columns)

    rankings = compute_feature_rankings_and_selectors(X_tr_sc, y_tr)
    all_cols = list(X_df.columns)
    if feature_subset_label == "Top 5":
        cols = rankings["fused_order"][: min(5, len(all_cols))]
    elif feature_subset_label == "Top 10":
        cols = rankings["fused_order"][: min(10, len(all_cols))]
    elif feature_subset_label == "Top 20":
        cols = rankings["fused_order"][: min(20, len(all_cols))]
    elif feature_subset_label == "Top 30":
        cols = rankings["fused_order"][: min(30, len(all_cols))]
    else:
        cols = all_cols

    model, model_meta = build_model(model_key, random_state=DEFAULT_RANDOM_STATE)
    model.fit(X_tr_sc[cols].values, y_tr.values)

    # Pick positive attack sample from test set
    attack_indices = np.where(y_te.values == 1)[0]
    chosen_pos = int(attack_indices[sample_offset % len(attack_indices)]) if len(attack_indices) > 0 else 0
    x_row = X_te_sc[cols].values[chosen_pos]
    x_row_raw = X_te_raw[cols].values[chosen_pos]

    shap_vec, base_val, shap_t = _explain_single_model_shap(
        model, model_meta, X_tr_sc[cols].values, x_row, cols
    )
    shap_contribs = sorted(
        [
            {
                "feature": fn,
                "scaled_value": round(float(x_row[i]), 4),
                "raw_value": round(float(x_row_raw[i]), 4),
                "shap_value": round(float(shap_vec[i]), 5),
            }
            for i, fn in enumerate(cols)
        ],
        key=lambda c: abs(c["shap_value"]),
        reverse=True,
    )

    prob_dict, lime_contribs, lime_t = _explain_single_model_lime(
        model, X_tr_sc[cols].values, x_row, cols, num_samples=lime_num_samples
    )
    consistency = compute_shap_lime_consistency(shap_contribs, lime_contribs, top_l=5)

    # Render SHAP local force-style bar plot & LIME bar plot
    top_s = list(reversed(shap_contribs[: min(10, len(shap_contribs))]))
    fig_s, ax_s = plt.subplots(figsize=(7.6, 3.8))
    ax_s.barh(
        [f"{c['feature']} = {c['raw_value']}" for c in top_s],
        [c["shap_value"] for c in top_s],
        color=["#ef4444" if c["shap_value"] > 0 else "#3b82f6" for c in top_s],
    )
    ax_s.axvline(0.0, color="#64748b", linewidth=1)
    ax_s.set_title(
        f"SHAP Local ({model_meta['display_name']} | {BENCHMARK_ATTACK_SPECS[attack_key].attack_name} | Base={base_val:.3f}, Out={base_val + float(np.sum(shap_vec)):.3f})",
        fontsize=9.5,
        fontweight="bold",
    )
    ax_s.set_xlabel("SHAP Contribution (+ Attack, - Benign)")
    fig_s.tight_layout()
    shap_plot_b64 = _fig_to_b64(fig_s)

    top_l = list(reversed(lime_contribs[: min(10, len(lime_contribs))]))
    fig_l, ax_l = plt.subplots(figsize=(7.6, 3.8))
    ax_l.barh(
        [c["rule"] for c in top_l],
        [c["weight"] for c in top_l],
        color=["#f97316" if c["weight"] > 0 else "#3b82f6" for c in top_l],
    )
    ax_l.axvline(0.0, color="#64748b", linewidth=1)
    ax_l.set_title(
        f"LIME Local ({model_meta['display_name']} | P(Attack)={prob_dict['Attack']:.2f}, P(Benign)={prob_dict['Benign']:.2f})",
        fontsize=9.5,
        fontweight="bold",
    )
    ax_l.set_xlabel("LIME Surrogate Weight (+ Attack, - Benign)")
    fig_l.tight_layout()
    lime_plot_b64 = _fig_to_b64(fig_l)

    return {
        "attack_key": attack_key,
        "attack_name": BENCHMARK_ATTACK_SPECS[attack_key].attack_name,
        "model_key": model_key,
        "model_name": model_meta["display_name"],
        "model_family": model_meta["family"],
        "feature_subset": feature_subset_label,
        "feature_count": len(cols),
        "is_synthetic": data_meta["is_synthetic"],
        "probabilities": prob_dict,
        "shap_base_value": round(base_val, 5),
        "shap_output_value": round(base_val + float(np.sum(shap_vec)), 5),
        "shap_time_s": round(shap_t, 4),
        "lime_time_s": round(lime_t, 4),
        "lime_num_samples": lime_num_samples,
        "shap_contributions": shap_contribs,
        "lime_contributions": lime_contribs,
        "consistency": consistency,
        "shap_plot_b64": shap_plot_b64,
        "lime_plot_b64": lime_plot_b64,
    }


def run_attack_benchmark(
    attack_key: str,
    model_keys: Optional[List[str]] = None,
    feature_subsets: Optional[List[str]] = None,
    lime_num_samples: int = 300,
    fast_dl_epochs: int = 16,
    uploaded_bytes: Optional[bytes] = None,
    uploaded_filename: Optional[str] = None,
    save_cache: bool = True,
) -> Dict[str, Any]:
    """Run full multi-model (default all 24 ML+DL) benchmark on one attack across feature subsets,
    including metrics, confusion matrices, performance trends, local SHAP & LIME, timing, and ablation.
    """
    ensure_directories()
    spec = BENCHMARK_ATTACK_SPECS[attack_key]
    selected_models = model_keys or [m.key for m in MODEL_SPECS]

    X_df, y_s, data_meta = load_benchmark_attack_data(
        attack_key,
        uploaded_bytes=uploaded_bytes,
        uploaded_filename=uploaded_filename,
    )

    # Stratified split: 80% train/val, 20% held-out test (matching paper protocol)
    X_tr_raw, X_te_raw, y_tr, y_te = train_test_split(
        X_df, y_s, test_size=0.20, stratify=y_s, random_state=DEFAULT_RANDOM_STATE
    )
    scaler = MinMaxScaler()
    X_tr_sc = pd.DataFrame(scaler.fit_transform(X_tr_raw), columns=X_df.columns)
    X_te_sc = pd.DataFrame(scaler.transform(X_te_raw), columns=X_df.columns)

    # Stage 2 Dual-stage Feature Selection + Global SHAP Summary
    feature_info = compute_feature_rankings_and_selectors(X_tr_sc, y_tr)
    fused_order = feature_info["fused_order"]
    all_cols = list(X_df.columns)

    if feature_subsets is None:
        if spec.supports_feature_reduction and len(all_cols) >= 30:
            subsets_to_eval = ["All Features", "Top 5", "Top 10", "Top 20", "Top 30"]
        elif len(all_cols) >= 10:
            subsets_to_eval = ["All Features", "Top 5", "Top 10"]
        else:
            subsets_to_eval = ["All Features"]
    else:
        subsets_to_eval = feature_subsets

    def _cols_for_subset(label: str) -> List[str]:
        if label == "All Features":
            return all_cols
        k = int(label.replace("Top ", "").strip())
        return fused_order[: min(k, len(all_cols))]

    # Pick one representative attack instance from test set for consistent cross-model local SHAP & LIME
    pos_idx = int(np.where(y_te.values == 1)[0][0]) if (y_te.values == 1).any() else 0

    model_results: List[Dict[str, Any]] = []
    local_xai_comparisons: List[Dict[str, Any]] = []

    # Pre-build Top-10 (or All for PFCP) columns for local SHAP/LIME comparison across every model
    xai_subset_label = "Top 10" if "Top 10" in subsets_to_eval else "All Features"
    xai_cols = _cols_for_subset(xai_subset_label)

    for m_key in selected_models:
        m_spec = MODEL_SPEC_MAP[m_key]
        for subset_label in subsets_to_eval:
            cols = _cols_for_subset(subset_label)
            X_tr_sub = X_tr_sc[cols].values
            X_te_sub = X_te_sc[cols].values

            model, m_meta = build_model(m_key, random_state=DEFAULT_RANDOM_STATE, fast_dl_epochs=fast_dl_epochs)
            t_train_0 = time.perf_counter()
            model.fit(X_tr_sub, y_tr.values)
            train_time = time.perf_counter() - t_train_0

            t_inf_0 = time.perf_counter()
            y_pred = model.predict(X_te_sub)
            y_proba = model.predict_proba(X_te_sub)
            y_prob_pos = y_proba[:, 1] if y_proba.shape[1] > 1 else y_proba[:, 0]
            infer_time_ms = ((time.perf_counter() - t_inf_0) / max(1, len(X_te_sub))) * 1000.0

            metrics = evaluate_binary_predictions(y_te.values, y_pred, y_prob_pos)

            # Measure SHAP & LIME timing across ALL feature subsets for every model (for Fig 12-13 trends!)
            x_row = X_te_sub[pos_idx]
            shap_vec, base_val, shap_t = _explain_single_model_shap(
                model, m_meta, X_tr_sub, x_row, cols
            )
            prob_dict, lime_contribs, lime_t = _explain_single_model_lime(
                model, X_tr_sub, x_row, cols, num_samples=lime_num_samples
            )
            shap_contribs = sorted(
                [
                    {
                        "feature": fn,
                        "raw_value": round(float(X_te_raw[cols].values[pos_idx, i]), 4),
                        "shap_value": round(float(shap_vec[i]), 5),
                    }
                    for i, fn in enumerate(cols)
                ],
                key=lambda c: abs(c["shap_value"]),
                reverse=True,
            )
            consistency = compute_shap_lime_consistency(shap_contribs, lime_contribs, top_l=5)

            model_results.append(
                {
                    "attack_key": attack_key,
                    "attack_name": spec.attack_name,
                    "model_key": m_key,
                    "model_name": m_meta["display_name"],
                    "model_family": m_meta["family"],
                    "model_category": m_meta["category"],
                    "backend": m_meta["backend"],
                    "feature_subset": subset_label,
                    "feature_count": len(cols),
                    "train_time_s": round(train_time, 4),
                    "infer_time_ms_per_sample": round(infer_time_ms, 4),
                    "shap_time_s": round(shap_t, 4),
                    "lime_time_s": round(lime_t, 4),
                    "kappa_consistency": consistency["kappa"],
                    "gamma_flag": consistency["gamma"],
                    **metrics,
                }
            )

            if subset_label == xai_subset_label:
                local_xai_comparisons.append(
                    {
                        "model_key": m_key,
                        "model_name": m_meta["display_name"],
                        "model_family": m_meta["family"],
                        "feature_subset": subset_label,
                        "probabilities": prob_dict,
                        "shap_base_value": round(base_val, 5),
                        "shap_output_value": round(base_val + float(np.sum(shap_vec)), 5),
                        "shap_time_s": round(shap_t, 4),
                        "lime_time_s": round(lime_t, 4),
                        "consistency": consistency,
                        "shap_top_features": shap_contribs[:10],
                        "lime_top_features": lime_contribs[:10],
                    }
                )

    # Selector Ablation Study matching Tables 16-21 (XGBoost + Primary baselines)
    ablation_rows: List[Dict[str, Any]] = []
    ablation_k = min(10, len(all_cols))
    selector_variants = [
        ("Full Features", all_cols, False),
        (f"ANOVA Top-{ablation_k}", feature_info["anova_order"][:ablation_k], False),
        (f"SHAP Top-{ablation_k}", feature_info["shap_order"][:ablation_k], False),
        (f"ANOVA + SHAP Top-{ablation_k}", fused_order[:ablation_k], False),
        (f"Mutual Info Top-{ablation_k}", feature_info["mi_order"][:ablation_k], False),
        (f"PCA Top-{ablation_k}", None, True),
    ]
    for abl_model_key in ("xgboost", "random_forest"):
        for variant_name, cols_sel, use_pca in selector_variants:
            if use_pca:
                pca = PCA(n_components=ablation_k, random_state=DEFAULT_RANDOM_STATE)
                X_tr_a = pca.fit_transform(X_tr_sc.values)
                X_te_a = pca.transform(X_te_sc.values)
                fnames_a = [f"PC{i+1}" for i in range(ablation_k)]
            else:
                X_tr_a = X_tr_sc[cols_sel].values
                X_te_a = X_te_sc[cols_sel].values
                fnames_a = list(cols_sel)

            clf, clf_meta = build_model(abl_model_key, random_state=DEFAULT_RANDOM_STATE)
            clf.fit(X_tr_a, y_tr.values)
            y_pred_a = clf.predict(X_te_a)
            y_prob_a = clf.predict_proba(X_te_a)[:, 1]
            m_a = evaluate_binary_predictions(y_te.values, y_pred_a, y_prob_a)

            sv_a, _, st_a = _explain_single_model_shap(clf, clf_meta, X_tr_a, X_te_a[pos_idx], fnames_a)
            _, lc_a, lt_a = _explain_single_model_lime(clf, X_tr_a, X_te_a[pos_idx], fnames_a, num_samples=lime_num_samples)
            sc_a = [{"feature": fnames_a[i], "shap_value": float(sv_a[i])} for i in range(len(fnames_a))]
            cons_a = compute_shap_lime_consistency(sc_a, lc_a, top_l=5)

            ablation_rows.append(
                {
                    "model_name": clf_meta["display_name"],
                    "variant": variant_name,
                    "feature_count": len(fnames_a),
                    "shap_time_s": round(st_a, 4),
                    "lime_time_s": round(lt_a, 4),
                    "kappa_consistency": cons_a["kappa"],
                    **m_a,
                }
            )

    payload = {
        "attack_key": attack_key,
        "attack_name": spec.attack_name,
        "dataset_family": spec.dataset_family,
        "category": spec.category,
        "dataset_metadata": data_meta,
        "is_synthetic": data_meta["is_synthetic"],
        "feature_subsets_evaluated": subsets_to_eval,
        "top_features_table": feature_info["ranking_table"][:30],
        "global_beeswarm_b64": feature_info["global_beeswarm_b64"],
        "beeswarm_points": feature_info["beeswarm_points"],
        "model_results": model_results,
        "local_xai_comparisons": local_xai_comparisons,
        "ablation_results": ablation_rows,
        "lime_num_samples": lime_num_samples,
    }

    if save_cache and uploaded_bytes is None:
        cache_path = PROCESSED_DATA_DIR / f"benchmark_cache_{attack_key}.json"
        cache_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return payload


def load_cached_benchmark(attack_key: str) -> Optional[Dict[str, Any]]:
    cache_path = PROCESSED_DATA_DIR / f"benchmark_cache_{attack_key}.json"
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))
    return None


if __name__ == "__main__":
    import sys
    targets = sys.argv[1:] or list(BENCHMARK_ATTACK_SPECS.keys())
    for ak in targets:
        t0 = time.perf_counter()
        res = run_attack_benchmark(ak, lime_num_samples=250, fast_dl_epochs=14, save_cache=True)
        print(f"Cached {ak}: {len(res['model_results'])} model-subset evaluations in {time.perf_counter() - t0:.1f}s", flush=True)
    print("BENCHMARK_CLI_DONE")
