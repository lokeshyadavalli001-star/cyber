"""APT behavioural indicator analysis and multi-event sequence correlation.

Evaluates only indicators supported by columns present in the supplied dataset
and correlates multi-stage suspicious activity by host/user/IP without claiming
definitive threat-actor attribution.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd


APT_STAGES: List[Dict[str, str]] = [
    {
        "key": "initial_access",
        "name": "Initial Access Indicators",
        "description": "External ingress paired with off-hours access or exposed remote service ports.",
    },
    {
        "key": "suspicious_authentication",
        "name": "Suspicious Authentication Behaviour",
        "description": "Elevated failed authentication counts, high failure ratios, or unusual login hours.",
    },
    {
        "key": "privilege_anomalies",
        "name": "Privilege-Related Anomalies",
        "description": "Privilege escalation attempts or anomalous parent-child process lineage.",
    },
    {
        "key": "lateral_movement",
        "name": "Lateral Movement Indicators",
        "description": "SMB/RDP/WinRM/SSH lateral connections or internal pivot attempts.",
    },
    {
        "key": "persistence_anomalies",
        "name": "Persistence-Related Anomalies",
        "description": "Registry or service modifications alongside elevated process spawning.",
    },
    {
        "key": "c2_communication",
        "name": "Command-and-Control (C2) Indicators",
        "description": "High DNS query entropy, external beaconing frequency, or long-lived external sessions.",
    },
    {
        "key": "unusual_data_transfer",
        "name": "Unusual Data Transfer Patterns",
        "description": "Asymmetric outbound byte volume or high outbound-to-inbound transfer ratios.",
    },
]


def _num_val(row: pd.Series, col: str) -> Optional[float]:
    if col not in row.index or pd.isna(row[col]):
        return None
    try:
        return float(row[col])
    except (TypeError, ValueError):
        return None


def evaluate_event_apt_indicators(
    row: pd.Series,
    baselines: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Evaluate all dataset-supported APT behavioural indicators for a single event row."""
    baselines = baselines or {}
    bytes_sent_p90 = baselines.get("bytes_sent_p90", 25_000.0)
    conn_freq_p90 = baselines.get("conn_freq_p90", 18.0)

    indicators_triggered: List[Dict[str, Any]] = []
    supported_stages: List[str] = []

    # 1. Initial Access
    ext_ip = _num_val(row, "external_ip_flag")
    unusual_hr = _num_val(row, "unusual_login_hour_flag")
    dst_port = _num_val(row, "dst_port")
    if ext_ip is not None or unusual_hr is not None or dst_port is not None:
        supported_stages.append("initial_access")
        if (ext_ip == 1 and unusual_hr == 1) or (ext_ip == 1 and dst_port in {22, 3389, 5985, 8443, 4444}):
            indicators_triggered.append(
                {
                    "stage_key": "initial_access",
                    "stage_name": "Initial Access Indicators",
                    "evidence": f"external_ip_flag={ext_ip}, dst_port={dst_port}, unusual_login_hour_flag={unusual_hr}",
                    "weight": 0.75,
                }
            )

    # 2. Suspicious Authentication
    failed_auth = _num_val(row, "failed_auth_count")
    auth_fail_rate = _num_val(row, "auth_failure_rate")
    if failed_auth is not None or unusual_hr is not None:
        supported_stages.append("suspicious_authentication")
        if (failed_auth is not None and failed_auth >= 2) or (
            auth_fail_rate is not None and auth_fail_rate >= 0.45
        ) or (unusual_hr == 1 and (failed_auth or 0) >= 1):
            indicators_triggered.append(
                {
                    "stage_key": "suspicious_authentication",
                    "stage_name": "Suspicious Authentication Behaviour",
                    "evidence": f"failed_auth_count={failed_auth}, unusual_login_hour_flag={unusual_hr}",
                    "weight": 0.80,
                }
            )

    # 3. Privilege-Related Anomalies
    priv_esc = _num_val(row, "privilege_escalation_attempts")
    pc_anom = _num_val(row, "parent_child_anomaly_score")
    if priv_esc is not None or pc_anom is not None:
        supported_stages.append("privilege_anomalies")
        if (priv_esc is not None and priv_esc >= 1) or (pc_anom is not None and pc_anom >= 0.55):
            indicators_triggered.append(
                {
                    "stage_key": "privilege_anomalies",
                    "stage_name": "Privilege-Related Anomalies",
                    "evidence": f"privilege_escalation_attempts={priv_esc}, parent_child_anomaly_score={pc_anom}",
                    "weight": 0.90,
                }
            )

    # 4. Lateral Movement
    lat_smb = _num_val(row, "lateral_smb_rdp_count")
    if lat_smb is not None or dst_port is not None:
        supported_stages.append("lateral_movement")
        if (lat_smb is not None and lat_smb >= 2) or (
            dst_port in {445, 3389, 5985, 5986} and (lat_smb is None or lat_smb >= 1)
        ):
            indicators_triggered.append(
                {
                    "stage_key": "lateral_movement",
                    "stage_name": "Lateral Movement Indicators",
                    "evidence": f"lateral_smb_rdp_count={lat_smb}, dst_port={dst_port}",
                    "weight": 0.90,
                }
            )

    # 5. Persistence-Related Anomalies
    reg_mod = _num_val(row, "registry_or_service_mod_count")
    proc_spawn = _num_val(row, "process_spawn_count")
    if reg_mod is not None or proc_spawn is not None:
        supported_stages.append("persistence_anomalies")
        if (reg_mod is not None and reg_mod >= 2) or (
            reg_mod is not None and reg_mod >= 1 and proc_spawn is not None and proc_spawn >= 8
        ):
            indicators_triggered.append(
                {
                    "stage_key": "persistence_anomalies",
                    "stage_name": "Persistence-Related Anomalies",
                    "evidence": f"registry_or_service_mod_count={reg_mod}, process_spawn_count={proc_spawn}",
                    "weight": 0.85,
                }
            )

    # 6. Command-and-Control
    dns_ent = _num_val(row, "dns_query_entropy")
    conn_freq = _num_val(row, "connection_frequency_per_min")
    conn_dur = _num_val(row, "connection_duration_sec")
    if dns_ent is not None or conn_freq is not None or conn_dur is not None:
        supported_stages.append("c2_communication")
        if (dns_ent is not None and dns_ent >= 3.55) or (
            ext_ip == 1 and conn_freq is not None and conn_freq >= conn_freq_p90
        ) or (ext_ip == 1 and conn_dur is not None and conn_dur >= 90.0):
            indicators_triggered.append(
                {
                    "stage_key": "c2_communication",
                    "stage_name": "Command-and-Control (C2) Indicators",
                    "evidence": f"dns_query_entropy={dns_ent}, connection_frequency_per_min={conn_freq}, external_ip_flag={ext_ip}",
                    "weight": 0.85,
                }
            )

    # 7. Unusual Data Transfer
    bytes_sent = _num_val(row, "bytes_sent")
    bytes_recv = _num_val(row, "bytes_received")
    if bytes_sent is not None:
        supported_stages.append("unusual_data_transfer")
        ratio = (bytes_sent / (bytes_recv + 1.0)) if bytes_recv is not None else None
        if bytes_sent >= bytes_sent_p90 or (ratio is not None and ratio >= 3.0 and bytes_sent >= 5000.0):
            indicators_triggered.append(
                {
                    "stage_key": "unusual_data_transfer",
                    "stage_name": "Unusual Data Transfer Patterns",
                    "evidence": f"bytes_sent={bytes_sent}, bytes_received={bytes_recv}",
                    "weight": 0.80,
                }
            )

    num_supported = max(1, len(set(supported_stages)))
    raw_score = sum(ind["weight"] for ind in indicators_triggered) / min(4.0, float(num_supported))
    indicator_score = float(np.clip(raw_score, 0.0, 1.0))

    return {
        "indicator_score": indicator_score,
        "triggered_count": len(indicators_triggered),
        "supported_stage_count": len(set(supported_stages)),
        "triggered_stages": [ind["stage_name"] for ind in indicators_triggered],
        "triggered_details": indicators_triggered,
    }


def analyze_apt_behaviours(
    df: pd.DataFrame,
    predictions: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Perform dataset-wide APT behavioural profiling and multi-event correlation."""
    work_df = df.copy()
    if predictions is not None and len(predictions) == len(work_df):
        work_df["predicted_class"] = predictions

    baselines: Dict[str, float] = {}
    if "bytes_sent" in work_df.columns:
        bs = pd.to_numeric(work_df["bytes_sent"], errors="coerce").dropna()
        if len(bs) > 0:
            baselines["bytes_sent_p90"] = float(np.percentile(bs, 85))
    if "connection_frequency_per_min" in work_df.columns:
        cf = pd.to_numeric(work_df["connection_frequency_per_min"], errors="coerce").dropna()
        if len(cf) > 0:
            baselines["conn_freq_p90"] = float(np.percentile(cf, 85))

    event_results = [evaluate_event_apt_indicators(row, baselines) for _, row in work_df.iterrows()]

    stage_counts: Dict[str, int] = {stage["name"]: 0 for stage in APT_STAGES}
    for res in event_results:
        for stage_name in res["triggered_stages"]:
            stage_counts[stage_name] = stage_counts.get(stage_name, 0) + 1

    work_df["apt_indicator_count"] = [r["triggered_count"] for r in event_results]
    work_df["apt_indicator_score"] = [r["indicator_score"] for r in event_results]
    work_df["apt_stages"] = [", ".join(r["triggered_stages"]) if r["triggered_stages"] else "None" for r in event_results]

    # Correlate suspicious/malicious events into host or user behavioural sequences
    correlations: List[Dict[str, Any]] = []
    entity_col = next((c for c in ("host_id", "user_id", "src_ip") if c in work_df.columns), None)

    if entity_col is not None:
        if "predicted_class" in work_df.columns:
            flagged = work_df[
                (work_df["predicted_class"].isin(["Suspicious", "Malicious"]))
                | (work_df["apt_indicator_count"] >= 2)
            ].copy()
        else:
            flagged = work_df[work_df["apt_indicator_count"] >= 1].copy()

        if not flagged.empty:
            if "timestamp" in flagged.columns:
                flagged = flagged.sort_values("timestamp")
            for entity, group in flagged.groupby(entity_col):
                unique_stages: List[str] = []
                for stages_str in group["apt_stages"]:
                    if stages_str and stages_str != "None":
                        for s in stages_str.split(", "):
                            if s not in unique_stages:
                                unique_stages.append(s)
                if len(group) >= 2 or len(unique_stages) >= 2:
                    correlations.append(
                        {
                            "entity_type": entity_col,
                            "entity_id": str(entity),
                            "flagged_event_count": int(len(group)),
                            "distinct_apt_stages": len(unique_stages),
                            "observed_stage_sequence": unique_stages,
                            "max_indicator_score": float(group["apt_indicator_score"].max()),
                            "first_seen": str(group["timestamp"].iloc[0]) if "timestamp" in group.columns else "N/A",
                            "last_seen": str(group["timestamp"].iloc[-1]) if "timestamp" in group.columns else "N/A",
                            "malicious_events": int((group.get("predicted_class", pd.Series(dtype=str)) == "Malicious").sum()),
                            "suspicious_events": int((group.get("predicted_class", pd.Series(dtype=str)) == "Suspicious").sum()),
                        }
                    )

        correlations.sort(
            key=lambda x: (x["distinct_apt_stages"], x["flagged_event_count"], x["max_indicator_score"]),
            reverse=True,
        )

    # Timeline aggregation if timestamps are available
    timeline: List[Dict[str, Any]] = []
    if "timestamp" in work_df.columns:
        ts = pd.to_datetime(work_df["timestamp"], errors="coerce", utc=True)
        valid_ts = work_df.assign(_ts=ts).dropna(subset=["_ts"])
        if not valid_ts.empty:
            valid_ts = valid_ts.assign(_bucket=valid_ts["_ts"].dt.floor("6h"))
            for bucket, grp in valid_ts.groupby("_bucket"):
                timeline.append(
                    {
                        "time_bucket": bucket.isoformat(),
                        "total_events": int(len(grp)),
                        "flagged_events": int((grp["apt_indicator_count"] >= 1).sum()),
                        "malicious_predicted": int((grp.get("predicted_class", pd.Series(dtype=str)) == "Malicious").sum()),
                        "mean_indicator_score": float(grp["apt_indicator_score"].mean()),
                    }
                )

    return {
        "stage_definitions": APT_STAGES,
        "stage_counts": stage_counts,
        "event_results": event_results,
        "correlated_sequences": correlations[:50],
        "timeline": timeline,
        "entity_column_used": entity_col,
        "attribution_disclaimer": (
            "APT behavioural stage indicators assist defensive triage and offline research. "
            "Observed multi-stage sequences do not provide definitive attribution to any specific APT group."
        ),
    }
