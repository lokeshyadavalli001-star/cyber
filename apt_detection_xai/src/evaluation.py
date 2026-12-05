"""Rigorous evaluation framework for multiclass cybersecurity classification.

Computes:
- Accuracy, Macro/Weighted Precision, Recall, F1-score
- Per-class Precision, Recall, F1-score, Support, and False Positive Rate (FPR)
- Macro OvR ROC-AUC and Macro PR-AUC (Average Precision)
- Confusion matrix and ROC / Precision-Recall curve points
- Stratified / Group Cross-Validation
- Feature-group Ablation Experiments
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import label_binarize

from .config import DEFAULT_RANDOM_STATE, FEATURE_GROUPS


def compute_per_class_fpr(cm: np.ndarray, class_names: List[str]) -> Dict[str, float]:
    """Compute False Positive Rate (FP / (FP + TN)) per class from confusion matrix."""
    fpr_dict: Dict[str, float] = {}
    total = cm.sum()
    for idx, name in enumerate(class_names):
        tp = cm[idx, idx]
        fp = cm[:, idx].sum() - tp
        fn = cm[idx, :].sum() - tp
        tn = total - tp - fp - fn
        denom = fp + tn
        fpr_dict[name] = float(fp / denom) if denom > 0 else 0.0
    return fpr_dict


def evaluate_classifier(
    model: Any,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    class_names: List[str],
    calibration_applied: bool = False,
) -> Dict[str, Any]:
    """Evaluate a fitted classifier and return research metrics and curve data."""
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)
    n_classes = len(class_names)
    labels = list(range(n_classes))

    acc = float(accuracy_score(y_test, y_pred))
    prec_macro = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
    prec_weighted = float(precision_score(y_test, y_pred, average="weighted", zero_division=0))
    rec_macro = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
    rec_weighted = float(recall_score(y_test, y_pred, average="weighted", zero_division=0))
    f1_macro = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
    f1_weighted = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))

    cm = confusion_matrix(y_test, y_pred, labels=labels)
    per_class_fpr = compute_per_class_fpr(cm, class_names)
    cls_report = classification_report(
        y_test,
        y_pred,
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    per_class_metrics: Dict[str, Dict[str, float]] = {}
    for cls_name in class_names:
        entry = cls_report.get(cls_name, {})
        per_class_metrics[cls_name] = {
            "precision": float(entry.get("precision", 0.0)),
            "recall": float(entry.get("recall", 0.0)),
            "f1_score": float(entry.get("f1-score", 0.0)),
            "support": int(entry.get("support", 0)),
            "false_positive_rate": float(per_class_fpr.get(cls_name, 0.0)),
        }

    # ROC-AUC and PR-AUC + curve coordinates
    roc_auc_macro: Optional[float] = None
    pr_auc_macro: Optional[float] = None
    roc_curves: Dict[str, Dict[str, List[float]]] = {}
    pr_curves: Dict[str, Dict[str, List[float]]] = {}

    present_classes = np.unique(y_test)
    if len(present_classes) >= 2 and y_proba.shape[1] == n_classes:
        y_bin = label_binarize(y_test, classes=labels)
        if n_classes == 2 and y_bin.shape[1] == 1:
            y_bin = np.hstack([1 - y_bin, y_bin])

        roc_scores = []
        pr_scores = []
        for idx, cls_name in enumerate(class_names):
            if y_bin[:, idx].sum() == 0 or y_bin[:, idx].sum() == len(y_test):
                continue
            fpr_arr, tpr_arr, _ = roc_curve(y_bin[:, idx], y_proba[:, idx])
            prec_arr, rec_arr, _ = precision_recall_curve(y_bin[:, idx], y_proba[:, idx])
            cls_roc_auc = float(roc_auc_score(y_bin[:, idx], y_proba[:, idx]))
            cls_pr_auc = float(average_precision_score(y_bin[:, idx], y_proba[:, idx]))
            roc_scores.append(cls_roc_auc)
            pr_scores.append(cls_pr_auc)
            per_class_metrics[cls_name]["roc_auc"] = cls_roc_auc
            per_class_metrics[cls_name]["pr_auc"] = cls_pr_auc
            roc_curves[cls_name] = {
                "fpr": [round(float(x), 5) for x in fpr_arr],
                "tpr": [round(float(x), 5) for x in tpr_arr],
                "auc": cls_roc_auc,
            }
            # Downsample PR curve points if very large for clean JSON serialization
            step = max(1, len(prec_arr) // 120)
            pr_curves[cls_name] = {
                "precision": [round(float(x), 5) for x in prec_arr[::step]],
                "recall": [round(float(x), 5) for x in rec_arr[::step]],
                "ap": cls_pr_auc,
            }

        if roc_scores:
            roc_auc_macro = float(np.mean(roc_scores))
        if pr_scores:
            pr_auc_macro = float(np.mean(pr_scores))

    # Mean security false positive rate across non-benign detections vs benign true state
    benign_idx = class_names.index("Benign") if "Benign" in class_names else 0
    non_benign_mask = y_test == benign_idx
    if non_benign_mask.any():
        overall_alert_fpr = float((y_pred[non_benign_mask] != benign_idx).mean())
    else:
        overall_alert_fpr = 0.0

    return {
        "accuracy": acc,
        "precision_macro": prec_macro,
        "precision_weighted": prec_weighted,
        "recall_macro": rec_macro,
        "recall_weighted": rec_weighted,
        "f1_macro": f1_macro,
        "f1_weighted": f1_weighted,
        "roc_auc_macro": roc_auc_macro,
        "pr_auc_macro": pr_auc_macro,
        "overall_false_positive_rate": overall_alert_fpr,
        "confusion_matrix": cm.tolist(),
        "class_names": class_names,
        "per_class_metrics": per_class_metrics,
        "roc_curves": roc_curves,
        "pr_curves": pr_curves,
        "test_samples": int(len(y_test)),
        "probability_calibration_note": (
            "Calibrated probabilities enabled."
            if calibration_applied
            else "Random Forest predicted class probabilities are uncalibrated tree-vote proportions, not calibrated posterior probabilities."
        ),
    }


def run_cross_validation(
    estimator: RandomForestClassifier,
    X: pd.DataFrame,
    y: np.ndarray,
    groups: Optional[pd.Series] = None,
    n_splits: int = 5,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> Dict[str, Any]:
    """Run StratifiedGroupKFold (if groups provided) or StratifiedKFold cross-validation."""
    unique_classes, counts = np.unique(y, return_counts=True)
    effective_splits = min(n_splits, int(counts.min()))
    if effective_splits < 2:
        return {"performed": False, "reason": "Insufficient samples per class for cross-validation."}

    if groups is not None and groups.nunique(dropna=True) >= effective_splits:
        splitter = StratifiedGroupKFold(n_splits=effective_splits, shuffle=True, random_state=random_state)
        split_iter = list(splitter.split(X, y, groups.fillna("UNKNOWN").astype(str)))
        cv_type = f"StratifiedGroupKFold(k={effective_splits})"
    else:
        splitter = StratifiedKFold(n_splits=effective_splits, shuffle=True, random_state=random_state)
        split_iter = list(splitter.split(X, y))
        cv_type = f"StratifiedKFold(k={effective_splits})"

    accs, f1_macros, recalls = [], [], []
    for train_idx, val_idx in split_iter:
        clf = clone(estimator)
        clf.fit(X.iloc[train_idx], y[train_idx])
        preds = clf.predict(X.iloc[val_idx])
        accs.append(float(accuracy_score(y[val_idx], preds)))
        f1_macros.append(float(f1_score(y[val_idx], preds, average="macro", zero_division=0)))
        recalls.append(float(recall_score(y[val_idx], preds, average="macro", zero_division=0)))

    return {
        "performed": True,
        "cv_method": cv_type,
        "n_splits": effective_splits,
        "accuracy_mean": float(np.mean(accs)),
        "accuracy_std": float(np.std(accs)),
        "f1_macro_mean": float(np.mean(f1_macros)),
        "f1_macro_std": float(np.std(f1_macros)),
        "recall_macro_mean": float(np.mean(recalls)),
        "recall_macro_std": float(np.std(recalls)),
        "fold_f1_macros": f1_macros,
    }


def run_ablation_study(
    base_estimator: RandomForestClassifier,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    class_names: List[str],
) -> List[Dict[str, Any]]:
    """Measure contribution of each logical feature group via leave-one-group-out & group-only ablation."""
    all_cols = list(X_train.columns)
    results: List[Dict[str, Any]] = []

    def _fit_eval(cols: List[str], experiment_name: str, description: str) -> Dict[str, Any]:
        clf = clone(base_estimator)
        clf.fit(X_train[cols], y_train)
        metrics = evaluate_classifier(clf, X_test[cols], y_test, class_names)
        return {
            "experiment": experiment_name,
            "description": description,
            "feature_count": len(cols),
            "accuracy": metrics["accuracy"],
            "f1_macro": metrics["f1_macro"],
            "recall_macro": metrics["recall_macro"],
            "roc_auc_macro": metrics["roc_auc_macro"],
            "overall_false_positive_rate": metrics["overall_false_positive_rate"],
        }

    # Baseline with all features
    results.append(_fit_eval(all_cols, "All Features (Baseline)", "Full preprocessed feature set"))

    # Match encoded features back to logical groups by prefix/name containment
    for group_name, prefixes in FEATURE_GROUPS.items():
        group_cols = [
            col
            for col in all_cols
            if any(col == p or col.startswith(f"{p}_") for p in prefixes)
        ]
        if not group_cols:
            continue
        remaining_cols = [col for col in all_cols if col not in group_cols]
        if remaining_cols:
            results.append(
                _fit_eval(
                    remaining_cols,
                    f"Without {group_name}",
                    f"Leave-one-group-out removing {len(group_cols)} {group_name} feature(s)",
                )
            )
        results.append(
            _fit_eval(
                group_cols,
                f"Only {group_name}",
                f"Single-group evaluation using only {len(group_cols)} {group_name} feature(s)",
            )
        )

    return results
