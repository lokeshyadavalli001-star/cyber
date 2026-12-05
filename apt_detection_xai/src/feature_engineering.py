"""Feature engineering utilities strictly derived from observed dataset columns.

Never fabricates unavailable telemetry fields: derived ratios and temporal
indicators are computed only when their underlying source columns exist.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd

from .config import NON_FEATURE_COLUMNS


def engineer_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """Derive behavioural and statistical features from existing columns only.

    Returns:
        (enriched_df, newly_engineered_column_names)
    """
    out = df.copy()
    engineered: List[str] = []

    # Network ratio features (only if underlying columns exist)
    if {"bytes_sent", "bytes_received"}.issubset(out.columns):
        sent = pd.to_numeric(out["bytes_sent"], errors="coerce")
        recv = pd.to_numeric(out["bytes_received"], errors="coerce")
        out["bytes_ratio"] = np.where(
            sent.notna() & recv.notna(),
            sent / (np.maximum(recv, 0.0) + 1.0),
            np.nan,
        )
        engineered.append("bytes_ratio")

        if "packet_count" in out.columns:
            pkts = pd.to_numeric(out["packet_count"], errors="coerce")
            out["bytes_per_packet"] = np.where(
                pkts.notna(),
                (np.maximum(sent.fillna(0.0), 0.0) + np.maximum(recv.fillna(0.0), 0.0))
                / np.maximum(pkts, 1.0),
                np.nan,
            )
            engineered.append("bytes_per_packet")

    # Authentication ratio feature
    if {"failed_auth_count", "session_event_burst"}.issubset(out.columns):
        failed = pd.to_numeric(out["failed_auth_count"], errors="coerce")
        burst = pd.to_numeric(out["session_event_burst"], errors="coerce")
        out["auth_failure_rate"] = np.where(
            failed.notna() & burst.notna(),
            failed / np.maximum(burst, 1.0),
            np.nan,
        )
        engineered.append("auth_failure_rate")

    # Privileged port indicator
    if "dst_port" in out.columns:
        dst_port = pd.to_numeric(out["dst_port"], errors="coerce")
        out["is_privileged_port"] = np.where(
            dst_port.notna(),
            (dst_port <= 1024).astype(float),
            np.nan,
        )
        engineered.append("is_privileged_port")

    # Temporal extraction from timestamp if available and hour_of_day missing
    if "timestamp" in out.columns and "hour_of_day" not in out.columns:
        parsed_ts = pd.to_datetime(out["timestamp"], errors="coerce", utc=True)
        if parsed_ts.notna().any():
            out["hour_of_day"] = parsed_ts.dt.hour.astype(float)
            engineered.append("hour_of_day")

    if "hour_of_day" in out.columns:
        hour = pd.to_numeric(out["hour_of_day"], errors="coerce")
        out["is_off_hours"] = np.where(
            hour.notna(),
            ((hour < 6) | (hour >= 20)).astype(float),
            np.nan,
        )
        engineered.append("is_off_hours")

    return out, engineered


def get_candidate_feature_columns(df: pd.DataFrame) -> List[str]:
    """Return model feature columns excluding identifiers, labels, and leakage fields."""
    excluded = {c.lower() for c in NON_FEATURE_COLUMNS}
    return [col for col in df.columns if col.lower() not in excluded]
