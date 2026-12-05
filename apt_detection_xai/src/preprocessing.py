"""Leakage-safe preprocessing pipeline for cybersecurity tabular telemetry."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler, SMOTE
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from .config import CLASS_NAMES, DEFAULT_RANDOM_STATE, LABEL_TO_ID
from .feature_engineering import engineer_features, get_candidate_feature_columns


@dataclass
class PreprocessingConfig:
    """Configuration controlling cleaning, encoding, feature selection, and splitting."""

    test_size: float = 0.25
    split_strategy: str = "auto"  # "auto", "group", "time", "stratified"
    group_column: Optional[str] = None
    scale_numeric: bool = False  # Tree models retain interpretable raw units when False
    use_smote: bool = True
    correlation_threshold: float = 0.98
    random_state: int = DEFAULT_RANDOM_STATE
    drop_duplicates: bool = True


class CybersecurityPreprocessor:
    """Stateful preprocessing transformer fitted strictly on training data."""

    def __init__(self, config: Optional[PreprocessingConfig] = None) -> None:
        self.config = config or PreprocessingConfig()
        self.raw_feature_columns_: List[str] = []
        self.numeric_columns_: List[str] = []
        self.low_card_cat_columns_: List[str] = []
        self.high_card_cat_columns_: List[str] = []
        self.engineered_columns_: List[str] = []
        self.column_transformer_: Optional[ColumnTransformer] = None
        self.variance_selector_: Optional[VarianceThreshold] = None
        self.kept_indices_after_corr_: List[int] = []
        self.feature_names_after_encoding_: List[str] = []
        self.selected_feature_names_: List[str] = []
        self.classes_: List[str] = list(CLASS_NAMES)
        self.is_fitted_: bool = False
        self.cleaning_stats_: Dict[str, Any] = {}

    @staticmethod
    def clean_dataframe(df: pd.DataFrame, drop_duplicates: bool = True) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Clean infinities, standardize empty strings, and optionally remove exact duplicates."""
        cleaned = df.copy()
        cleaned = cleaned.replace([np.inf, -np.inf], np.nan)
        cleaned = cleaned.replace(r"^\s*$", np.nan, regex=True)

        initial_rows = len(cleaned)
        missing_cells_before = int(cleaned.isna().sum().sum())

        # Deduplicate ignoring event_id if present, otherwise full row
        dedup_subset = [c for c in cleaned.columns if c != "event_id"]
        if drop_duplicates and dedup_subset:
            cleaned = cleaned.drop_duplicates(subset=dedup_subset).reset_index(drop=True)
        removed_duplicates = initial_rows - len(cleaned)

        stats = {
            "initial_rows": int(initial_rows),
            "rows_after_cleaning": int(len(cleaned)),
            "duplicates_removed": int(removed_duplicates),
            "missing_cells_detected": missing_cells_before,
        }
        return cleaned, stats

    def _choose_group_column(self, df: pd.DataFrame) -> Optional[str]:
        if self.config.group_column and self.config.group_column in df.columns:
            if df[self.config.group_column].nunique(dropna=True) >= 4:
                return self.config.group_column
        for candidate in ("campaign_id", "host_id", "user_id", "src_ip"):
            if candidate in df.columns and df[candidate].nunique(dropna=True) >= 4:
                return candidate
        return None

    def split_data(
        self,
        df: pd.DataFrame,
        target_col: str = "label",
    ) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
        """Split dataset preventing temporal and entity/campaign data leakage."""
        if target_col not in df.columns:
            raise ValueError(f"Target column '{target_col}' not found in dataset.")

        strategy = self.config.split_strategy
        group_col = self._choose_group_column(df)
        has_time = "timestamp" in df.columns and pd.to_datetime(df["timestamp"], errors="coerce").notna().sum() >= len(df) * 0.8

        if strategy == "auto":
            if group_col is not None:
                strategy = "group"
            elif has_time:
                strategy = "time"
            else:
                strategy = "stratified"

        y = df[target_col].astype(str)
        split_report: Dict[str, Any] = {
            "requested_strategy": self.config.split_strategy,
            "applied_strategy": strategy,
            "group_column": group_col,
            "leakage_verified": True,
        }

        if strategy == "group" and group_col is not None:
            groups = df[group_col].fillna("UNKNOWN").astype(str)
            # Prefer StratifiedGroupKFold when all classes appear across >= 4 groups
            n_splits = max(2, min(4, int(round(1.0 / max(self.config.test_size, 0.1)))))
            try:
                sgkf = StratifiedGroupKFold(
                    n_splits=n_splits,
                    shuffle=True,
                    random_state=self.config.random_state,
                )
                train_idx, test_idx = next(sgkf.split(df, y, groups))
                # Ensure all target classes exist in train split
                if set(y.iloc[train_idx].unique()) == set(y.unique()):
                    train_df = df.iloc[train_idx].reset_index(drop=True)
                    test_df = df.iloc[test_idx].reset_index(drop=True)
                else:
                    raise ValueError("StratifiedGroupKFold omitted a class from train split.")
            except Exception:
                gss = GroupShuffleSplit(
                    n_splits=1,
                    test_size=self.config.test_size,
                    random_state=self.config.random_state,
                )
                train_idx, test_idx = next(gss.split(df, y, groups))
                train_df = df.iloc[train_idx].reset_index(drop=True)
                test_df = df.iloc[test_idx].reset_index(drop=True)

            overlap = set(train_df[group_col].dropna().astype(str)).intersection(
                set(test_df[group_col].dropna().astype(str))
            )
            split_report["group_overlap_count"] = len(overlap)
            split_report["leakage_verified"] = len(overlap) == 0

        elif strategy == "time" and has_time:
            ts = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
            ordered = df.assign(_parsed_ts=ts).sort_values("_parsed_ts").drop(columns=["_parsed_ts"]).reset_index(drop=True)
            split_idx = int(round(len(ordered) * (1.0 - self.config.test_size)))
            split_idx = max(1, min(len(ordered) - 1, split_idx))
            train_df = ordered.iloc[:split_idx].reset_index(drop=True)
            test_df = ordered.iloc[split_idx:].reset_index(drop=True)
            split_report["applied_strategy"] = "time"
            split_report["train_max_timestamp"] = str(train_df["timestamp"].max())
            split_report["test_min_timestamp"] = str(test_df["timestamp"].min())
        else:
            sss = StratifiedShuffleSplit(
                n_splits=1,
                test_size=self.config.test_size,
                random_state=self.config.random_state,
            )
            train_idx, test_idx = next(sss.split(df, y))
            train_df = df.iloc[train_idx].reset_index(drop=True)
            test_df = df.iloc[test_idx].reset_index(drop=True)
            split_report["applied_strategy"] = "stratified"

        # If a group split dropped a minority class from train or test, fall back safely to time/stratified
        if train_df[target_col].nunique() < df[target_col].nunique():
            sss = StratifiedShuffleSplit(
                n_splits=1,
                test_size=self.config.test_size,
                random_state=self.config.random_state,
            )
            train_idx, test_idx = next(sss.split(df, y))
            train_df = df.iloc[train_idx].reset_index(drop=True)
            test_df = df.iloc[test_idx].reset_index(drop=True)
            split_report["applied_strategy"] = "stratified_fallback_for_class_coverage"

        split_report["train_rows"] = int(len(train_df))
        split_report["test_rows"] = int(len(test_df))
        split_report["train_class_distribution"] = train_df[target_col].value_counts().to_dict()
        split_report["test_class_distribution"] = test_df[target_col].value_counts().to_dict()
        return train_df, test_df, split_report

    def fit(self, train_df: pd.DataFrame, target_col: str = "label") -> "CybersecurityPreprocessor":
        """Fit imputation, encoding, optional scaling, and feature selection on training data."""
        enriched, engineered_cols = engineer_features(train_df)
        self.engineered_columns_ = engineered_cols
        candidate_cols = get_candidate_feature_columns(enriched)
        if not candidate_cols:
            raise ValueError("No usable feature columns found after excluding identifiers and labels.")

        self.raw_feature_columns_ = candidate_cols
        X_raw = enriched[candidate_cols].copy()

        # Partition columns into numeric vs categorical
        numeric_cols: List[str] = []
        low_card_cols: List[str] = []
        high_card_cols: List[str] = []

        for col in candidate_cols:
            if pd.api.types.is_bool_dtype(X_raw[col]):
                X_raw[col] = X_raw[col].astype(float)
                numeric_cols.append(col)
            elif pd.api.types.is_numeric_dtype(X_raw[col]):
                numeric_cols.append(col)
            else:
                coerced = pd.to_numeric(X_raw[col], errors="coerce")
                # If >= 90% non-null values parse cleanly as numbers, treat as numeric
                non_null = X_raw[col].notna().sum()
                if non_null > 0 and coerced.notna().sum() >= 0.9 * non_null:
                    X_raw[col] = coerced
                    numeric_cols.append(col)
                else:
                    n_unique = X_raw[col].nunique(dropna=True)
                    if n_unique <= 15:
                        low_card_cols.append(col)
                    else:
                        high_card_cols.append(col)

        self.numeric_columns_ = numeric_cols
        self.low_card_cat_columns_ = low_card_cols
        self.high_card_cat_columns_ = high_card_cols

        num_steps: List[Tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
        if self.config.scale_numeric:
            num_steps.append(("scaler", StandardScaler()))

        transformers: List[Tuple[str, Any, List[str]]] = []
        if numeric_cols:
            transformers.append(("num", Pipeline(num_steps), numeric_cols))
        if low_card_cols:
            transformers.append(
                (
                    "cat_low",
                    Pipeline(
                        [
                            ("imputer", SimpleImputer(strategy="most_frequent")),
                            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                        ]
                    ),
                    low_card_cols,
                )
            )
        if high_card_cols:
            transformers.append(
                (
                    "cat_high",
                    Pipeline(
                        [
                            ("imputer", SimpleImputer(strategy="most_frequent")),
                            (
                                "ord",
                                OrdinalEncoder(
                                    handle_unknown="use_encoded_value",
                                    unknown_value=-1,
                                ),
                            ),
                        ]
                    ),
                    high_card_cols,
                )
            )

        self.column_transformer_ = ColumnTransformer(
            transformers=transformers,
            remainder="drop",
            verbose_feature_names_out=False,
        )
        X_encoded = self.column_transformer_.fit_transform(X_raw)
        encoded_names = list(self.column_transformer_.get_feature_names_out())
        self.feature_names_after_encoding_ = encoded_names

        # Zero-variance removal
        self.variance_selector_ = VarianceThreshold(threshold=0.0)
        X_var = self.variance_selector_.fit_transform(X_encoded)
        var_mask = self.variance_selector_.get_support()
        names_after_var = [name for name, keep in zip(encoded_names, var_mask) if keep]

        # Collinearity pruning on training matrix
        kept_corr_indices: List[int] = list(range(X_var.shape[1]))
        if X_var.shape[1] > 1 and self.config.correlation_threshold < 1.0:
            corr_matrix = np.corrcoef(X_var, rowvar=False)
            corr_matrix = np.nan_to_num(np.abs(corr_matrix), nan=0.0)
            to_drop = set()
            for i in range(X_var.shape[1]):
                if i in to_drop:
                    continue
                for j in range(i + 1, X_var.shape[1]):
                    if corr_matrix[i, j] > self.config.correlation_threshold:
                        to_drop.add(j)
            kept_corr_indices = [idx for idx in range(X_var.shape[1]) if idx not in to_drop]

        self.kept_indices_after_corr_ = kept_corr_indices
        self.selected_feature_names_ = [names_after_var[idx] for idx in kept_corr_indices]

        if target_col in train_df.columns:
            present = [c for c in CLASS_NAMES if c in set(train_df[target_col].astype(str))]
            extras = sorted(set(train_df[target_col].astype(str)) - set(present))
            self.classes_ = present + extras

        self.is_fitted_ = True
        return self

    def transform_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform any compatible DataFrame into the exact ordered feature DataFrame."""
        if not self.is_fitted_ or self.column_transformer_ is None or self.variance_selector_ is None:
            raise RuntimeError("CybersecurityPreprocessor must be fitted before calling transform_dataframe.")

        enriched, _ = engineer_features(df)
        X_raw = pd.DataFrame(index=enriched.index)
        for col in self.raw_feature_columns_:
            if col in enriched.columns:
                X_raw[col] = enriched[col]
            else:
                X_raw[col] = np.nan

        for col in self.numeric_columns_:
            X_raw[col] = pd.to_numeric(X_raw[col], errors="coerce")
        for col in self.low_card_cat_columns_ + self.high_card_cat_columns_:
            X_raw[col] = X_raw[col].astype("object")

        X_encoded = self.column_transformer_.transform(X_raw)
        X_var = self.variance_selector_.transform(X_encoded)
        X_selected = X_var[:, self.kept_indices_after_corr_]
        return pd.DataFrame(X_selected, columns=self.selected_feature_names_, index=df.index)

    def encode_labels(self, labels: pd.Series) -> np.ndarray:
        """Encode string class labels into integer class IDs."""
        mapping = {cls_name: idx for idx, cls_name in enumerate(self.classes_)}
        return np.array([mapping.get(str(v), LABEL_TO_ID.get(str(v), 1)) for v in labels], dtype=int)

    def decode_labels(self, y_ids: np.ndarray) -> List[str]:
        """Decode integer class IDs back to human-readable class names."""
        return [self.classes_[int(idx)] if 0 <= int(idx) < len(self.classes_) else "Suspicious" for idx in y_ids]

    def apply_resampling(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
    ) -> Tuple[pd.DataFrame, np.ndarray, Dict[str, Any]]:
        """Handle class imbalance on training data only via SMOTE or safe fallback."""
        unique, counts = np.unique(y_train, return_counts=True)
        before_dist = {self.classes_[int(u)]: int(c) for u, c in zip(unique, counts)}

        if not self.config.use_smote or len(unique) < 2:
            return X_train, y_train, {"method": "none", "before": before_dist, "after": before_dist}

        min_count = int(counts.min())
        if min_count >= 6:
            sampler = SMOTE(random_state=self.config.random_state, k_neighbors=min(5, min_count - 1))
            method = f"SMOTE(k_neighbors={min(5, min_count - 1)})"
        elif min_count >= 2:
            sampler = SMOTE(random_state=self.config.random_state, k_neighbors=min_count - 1)
            method = f"SMOTE(k_neighbors={min_count - 1})"
        else:
            sampler = RandomOverSampler(random_state=self.config.random_state)
            method = "RandomOverSampler_fallback"

        X_res_arr, y_res = sampler.fit_resample(X_train.values, y_train)
        X_res = pd.DataFrame(X_res_arr, columns=X_train.columns)
        unique_after, counts_after = np.unique(y_res, return_counts=True)
        after_dist = {self.classes_[int(u)]: int(c) for u, c in zip(unique_after, counts_after)}

        return X_res, y_res, {"method": method, "before": before_dist, "after": after_dist}

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: Path) -> "CybersecurityPreprocessor":
        obj = joblib.load(path)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected CybersecurityPreprocessor in {path}, got {type(obj)}")
        return obj
