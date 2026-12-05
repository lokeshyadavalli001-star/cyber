"""Dataset management, acquisition references, adapters, and synthetic demo generator.

Supports:
1. DARPA Transparent Computing / OpTC (preferred primary dataset when accessible)
2. LANL Cyber Security Dataset
3. CSE-CIC-IDS2018
4. Generic structured CSV / JSON / JSONL / Parquet cybersecurity logs
5. Clearly labelled Synthetic APT Demonstration Dataset (used only for demonstration)
"""

from __future__ import annotations

import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from .config import (
    CLASS_NAMES,
    DEFAULT_RANDOM_STATE,
    RAW_DATA_DIR,
    SAMPLE_DATA_DIR,
    ensure_directories,
)


@dataclass(frozen=True)
class DatasetInfo:
    """Metadata and acquisition instructions for supported research datasets."""

    key: str
    display_name: str
    preferred_rank: int
    source_url: str
    description: str
    expected_formats: Tuple[str, ...]
    acquisition_instructions: str
    label_mapping_notes: str
    expected_raw_subdir: str


SUPPORTED_DATASETS: Dict[str, DatasetInfo] = {
    "optc": DatasetInfo(
        key="optc",
        display_name="DARPA Transparent Computing / OpTC (Preferred Primary)",
        preferred_rank=1,
        source_url="https://github.com/FiveDirections/OpTC-data",
        description=(
            "DARPA Operationally Transparent Cyber (OpTC) dataset containing host-based "
            "eCAR provenance telemetry (process, file, registry, flow, shell) and red-team "
            "APT evaluation campaigns across enterprise Windows hosts."
        ),
        expected_formats=("csv", "json", "jsonl", "parquet"),
        acquisition_instructions=(
            "1. Request/download OpTC eCAR JSON or CSV extracts from the official FiveDirections "
            "OpTC repository (https://github.com/FiveDirections/OpTC-data) or DARPA TC archives.\n"
            "2. Place extracted files inside `data/raw/optc/` or upload preprocessed CSV/JSONL "
            "event tables via the Threat Detection page."
        ),
        label_mapping_notes=(
            "Benign background activity -> Benign; reconnaissance/discovery/anomalous process "
            "telemetry -> Suspicious; confirmed red-team lateral movement, privilege escalation, "
            "persistence, or exfiltration -> Malicious. Original labels are preserved in `original_label`."
        ),
        expected_raw_subdir="optc",
    ),
    "lanl": DatasetInfo(
        key="lanl",
        display_name="LANL Comprehensive Multi-Source Cyber-Security Events",
        preferred_rank=2,
        source_url="https://csr.lanl.gov/data/cyber1/",
        description=(
            "Los Alamos National Laboratory enterprise authentication, process, DNS, network flow, "
            "and labelled red-team compromise events collected over 58 days."
        ),
        expected_formats=("csv", "json", "jsonl"),
        acquisition_instructions=(
            "1. Download `auth.txt.gz`, `flows.txt.gz`, `proc.txt.gz`, and `redteam.txt.gz` from "
            "https://csr.lanl.gov/data/cyber1/ (or Unified Host & Network Data).\n"
            "2. Join or sample events with redteam annotations into CSV/JSON and place in "
            "`data/raw/lanl/` or upload through the dashboard."
        ),
        label_mapping_notes=(
            "Normal auth/flow records -> Benign; anomalous auth failures or rare host transitions "
            "flagged as investigative -> Suspicious; `redteam` compromise events -> Malicious."
        ),
        expected_raw_subdir="lanl",
    ),
    "cicids2018": DatasetInfo(
        key="cicids2018",
        display_name="CSE-CIC-IDS2018",
        preferred_rank=3,
        source_url="https://www.unb.ca/cic/datasets/ids-2018.html",
        description=(
            "Canadian Institute for Cybersecurity Intrusion Detection dataset featuring CICFlowMeter "
            "network flow statistics across benign traffic, brute-force, infiltration, botnet, and DoS/DDoS."
        ),
        expected_formats=("csv", "parquet"),
        acquisition_instructions=(
            "1. Download CSV traffic files from AWS S3 (`s3://cse-cic-ids2018/`) per instructions at "
            "https://www.unb.ca/cic/datasets/ids-2018.html.\n"
            "2. Place CSV files into `data/raw/cicids2018/` or upload a CSV subset via the dashboard."
        ),
        label_mapping_notes=(
            "`Benign` -> Benign; reconnaissance/brute-force/infiltration probes -> Suspicious "
            "(or Malicious depending on stage); botnet/DoS/SQLi/exploitation -> Malicious. "
            "Original attack names remain in `original_label`."
        ),
        expected_raw_subdir="cicids2018",
    ),
    "synthetic_demo": DatasetInfo(
        key="synthetic_demo",
        display_name="Synthetic APT Demonstration Dataset (Demo Only)",
        preferred_rank=4,
        source_url="local://data/sample/synthetic_apt_demo.csv",
        description=(
            "SYNTHETIC demonstration dataset inspired by OpTC/LANL/CIC schemas for offline testing "
            "when external research datasets are not yet downloaded. Explicitly labelled as synthetic "
            "and never presented as real experimental evidence."
        ),
        expected_formats=("csv", "json"),
        acquisition_instructions=(
            "Automatically generated locally in `data/sample/synthetic_apt_demo.csv` when needed."
        ),
        label_mapping_notes="Generated directly with Benign, Suspicious, and Malicious classes.",
        expected_raw_subdir="",
    ),
}


def check_available_raw_datasets() -> Dict[str, Dict[str, Any]]:
    """Inspect `data/raw/` and `data/sample/` to report which datasets are accessible locally."""
    ensure_directories()
    status: Dict[str, Dict[str, Any]] = {}
    for key, info in SUPPORTED_DATASETS.items():
        if key == "synthetic_demo":
            sample_csv = SAMPLE_DATA_DIR / "synthetic_apt_demo.csv"
            status[key] = {
                "display_name": info.display_name,
                "available": True,
                "is_synthetic": True,
                "files": [str(sample_csv)] if sample_csv.exists() else [],
                "source_url": info.source_url,
                "instructions": info.acquisition_instructions,
            }
            continue

        subdir = RAW_DATA_DIR / info.expected_raw_subdir
        files: List[str] = []
        if subdir.exists():
            for ext in ("*.csv", "*.json", "*.jsonl", "*.parquet"):
                files.extend(str(p) for p in sorted(subdir.glob(ext)))
        status[key] = {
            "display_name": info.display_name,
            "available": len(files) > 0,
            "is_synthetic": False,
            "files": files,
            "source_url": info.source_url,
            "instructions": info.acquisition_instructions,
        }
    return status


def load_structured_file(
    source: Union[str, Path, bytes, BinaryIO],
    filename: Optional[str] = None,
) -> pd.DataFrame:
    """Load CSV, JSON, JSONL, or Parquet into a DataFrame with validation."""
    name = filename or (str(source) if isinstance(source, (str, Path)) else "upload.csv")
    suffix = Path(name).suffix.lower()

    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")
        raw_bytes = path.read_bytes()
    elif isinstance(source, bytes):
        raw_bytes = source
    else:
        raw_bytes = source.read()

    if not raw_bytes:
        raise ValueError(f"Uploaded or selected file '{name}' is empty.")

    try:
        if suffix == ".csv":
            df = pd.read_csv(io.BytesIO(raw_bytes))
        elif suffix in (".json", ".jsonl"):
            text = raw_bytes.decode("utf-8").strip()
            if not text:
                raise ValueError("JSON file is empty.")
            if suffix == ".jsonl" or (not text.startswith("[") and "\n" in text):
                df = pd.read_json(io.StringIO(text), lines=True)
            else:
                parsed = json.loads(text)
                if isinstance(parsed, dict):
                    # Support {"records": [...]} or {"events": [...]} or single dict
                    for candidate_key in ("records", "events", "data", "items"):
                        if candidate_key in parsed and isinstance(parsed[candidate_key], list):
                            parsed = parsed[candidate_key]
                            break
                    else:
                        parsed = [parsed]
                df = pd.json_normalize(parsed)
        elif suffix == ".parquet":
            df = pd.read_parquet(io.BytesIO(raw_bytes))
        else:
            raise ValueError(
                f"Unsupported file format '{suffix}'. Supported formats: .csv, .json, .jsonl, .parquet"
            )
    except Exception as exc:
        if isinstance(exc, ValueError):
            raise
        raise ValueError(f"Failed to parse '{name}' ({suffix}): {exc}") from exc

    if df.empty:
        raise ValueError(f"Dataset '{name}' contains 0 rows.")

    # Clean whitespace in column names
    df.columns = [str(c).strip() for c in df.columns]
    return df


def _map_label_value(raw_val: Any) -> str:
    """Map heterogeneous cybersecurity labels into {Benign, Suspicious, Malicious}."""
    if pd.isna(raw_val):
        return "Suspicious"

    text = str(raw_val).strip().lower()
    if text in {"0", "benign", "normal", "legitimate", "clean", "background", "false"}:
        return "Benign"
    if text in {
        "1",
        "suspicious",
        "anomaly",
        "anomalous",
        "recon",
        "reconnaissance",
        "discovery",
        "infilteration",
        "infiltration",
        "portscan",
        "scan",
        "probe",
        "bruteforce",
        "brute_force",
        "ftp-bruteforce",
        "ssh-bruteforce",
    }:
        return "Suspicious"
    if text in {
        "2",
        "malicious",
        "attack",
        "apt",
        "redteam",
        "compromise",
        "lateral_movement",
        "exfiltration",
        "c2",
        "command_and_control",
        "bot",
        "ddos",
        "dos",
        "ransomware",
        "privilege_escalation",
        "persistence",
        "true",
    }:
        return "Malicious"

    # Substring heuristics for detailed attack labels (e.g. CIC-IDS2018 / OpTC tags)
    if any(k in text for k in ("benign", "normal")):
        return "Benign"
    if any(k in text for k in ("recon", "scan", "probe", "brute", "infilt", "susp")):
        return "Suspicious"
    return "Malicious"


def _find_first_column(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    lower_map = {col.lower(): col for col in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def detect_dataset_type(df: pd.DataFrame, hint: Optional[str] = None) -> str:
    """Infer dataset adapter type from column signatures or explicit hint."""
    if hint and hint.lower() in {"optc", "lanl", "cicids2018", "synthetic_demo", "generic"}:
        return hint.lower()

    cols_lower = {c.lower() for c in df.columns}
    if "is_synthetic" in cols_lower and df["is_synthetic"].astype(str).str.lower().isin(["true", "1"]).any():
        return "synthetic_demo"
    if {"actorid", "objectid", "action"}.issubset(cols_lower) or "ecar" in " ".join(cols_lower):
        return "optc"
    if {"flow duration", "tot fwd pkts", "tot bwd pkts"}.issubset(cols_lower) or {
        "flow_duration",
        "tot_fwd_pkts",
    }.issubset(cols_lower):
        return "cicids2018"
    if {"auth_orientation", "logon_type"}.issubset(cols_lower) or "redteam" in cols_lower:
        return "lanl"
    return "generic"


class BaseDatasetAdapter:
    """Base adapter normalizing external schemas without fabricating unavailable features."""

    adapter_name: str = "generic"

    def adapt(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        out = df.copy()
        label_col = _find_first_column(
            out,
            ["label", "attack_cat", "class", "target", "redteam", "is_malicious", "verdict"],
        )
        has_labels = label_col is not None
        if has_labels and label_col is not None:
            if "original_label" not in out.columns:
                out["original_label"] = out[label_col].astype(str)
            out["label"] = out[label_col].apply(_map_label_value)
            if label_col != "label":
                out = out.drop(columns=[label_col])

        if "dataset_source" not in out.columns:
            out["dataset_source"] = self.adapter_name
        if "is_synthetic" not in out.columns:
            out["is_synthetic"] = False

        meta = {
            "adapter": self.adapter_name,
            "has_labels": has_labels,
            "original_columns": list(df.columns),
            "normalized_columns": list(out.columns),
            "row_count": int(len(out)),
            "is_synthetic": bool(out["is_synthetic"].astype(bool).any()),
        }
        return out, meta


class OpTCAdapter(BaseDatasetAdapter):
    """Adapter for DARPA Transparent Computing / OpTC eCAR-style event tables."""

    adapter_name = "optc"

    def adapt(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        out = df.copy()
        rename_map = {}
        aliases = {
            "actorid": "user_id",
            "hostname": "host_id",
            "host": "host_id",
            "src_ip": "src_ip",
            "properties.src_ip": "src_ip",
            "dest_ip": "dst_ip",
            "properties.dest_ip": "dst_ip",
            "properties.src_port": "src_port",
            "properties.dest_port": "dst_port",
            "dest_port": "dst_port",
            "properties.size": "bytes_sent",
            "properties.protocol": "protocol",
            "action": "optc_action",
            "object": "optc_object",
        }
        lower_cols = {c.lower(): c for c in out.columns}
        for src, dst in aliases.items():
            if src in lower_cols and dst not in out.columns:
                rename_map[lower_cols[src]] = dst
        if rename_map:
            out = out.rename(columns=rename_map)

        out["dataset_source"] = "DARPA_OpTC"
        return super().adapt(out)


class LANLAdapter(BaseDatasetAdapter):
    """Adapter for LANL Cyber Security Dataset tables."""

    adapter_name = "lanl"

    def adapt(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        out = df.copy()
        rename_map = {}
        aliases = {
            "src_computer": "host_id",
            "source_computer": "host_id",
            "src_user": "user_id",
            "source_user": "user_id",
            "duration": "connection_duration_sec",
            "byte_count": "bytes_sent",
            "packet_count": "packet_count",
            "time": "timestamp",
        }
        lower_cols = {c.lower(): c for c in out.columns}
        for src, dst in aliases.items():
            if src in lower_cols and dst not in out.columns:
                rename_map[lower_cols[src]] = dst
        if rename_map:
            out = out.rename(columns=rename_map)

        out["dataset_source"] = "LANL"
        return super().adapt(out)


class CICIDS2018Adapter(BaseDatasetAdapter):
    """Adapter for CSE-CIC-IDS2018 flow feature CSVs."""

    adapter_name = "cicids2018"

    def adapt(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        out = df.copy()
        rename_map = {}
        aliases = {
            "dst port": "dst_port",
            "protocol": "protocol",
            "timestamp": "timestamp",
            "flow duration": "connection_duration_sec",
            "totlen fwd pkts": "bytes_sent",
            "totlen bwd pkts": "bytes_received",
            "tot fwd pkts": "fwd_packet_count",
            "tot bwd pkts": "bwd_packet_count",
            "flow pkts/s": "connection_frequency_per_min",
            "src ip": "src_ip",
            "dst ip": "dst_ip",
        }
        lower_cols = {c.lower(): c for c in out.columns}
        for src, dst in aliases.items():
            if src in lower_cols and dst not in out.columns:
                rename_map[lower_cols[src]] = dst
        if rename_map:
            out = out.rename(columns=rename_map)

        if "fwd_packet_count" in out.columns and "bwd_packet_count" in out.columns and "packet_count" not in out.columns:
            out["packet_count"] = pd.to_numeric(out["fwd_packet_count"], errors="coerce").fillna(0) + pd.to_numeric(
                out["bwd_packet_count"], errors="coerce"
            ).fillna(0)

        # Convert microseconds to seconds only if Flow Duration was in CICIDS2018 format
        if "connection_duration_sec" in out.columns and "flow duration" in lower_cols:
            dur = pd.to_numeric(out["connection_duration_sec"], errors="coerce")
            if dur.median(skipna=True) > 1000:
                out["connection_duration_sec"] = dur / 1_000_000.0

        out["dataset_source"] = "CSE-CIC-IDS2018"
        return super().adapt(out)


ADAPTER_REGISTRY: Dict[str, BaseDatasetAdapter] = {
    "optc": OpTCAdapter(),
    "lanl": LANLAdapter(),
    "cicids2018": CICIDS2018Adapter(),
    "synthetic_demo": BaseDatasetAdapter(),
    "generic": BaseDatasetAdapter(),
}


def adapt_dataset(df: pd.DataFrame, dataset_hint: Optional[str] = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Detect dataset type and run the corresponding preprocessing adapter."""
    dtype = detect_dataset_type(df, hint=dataset_hint)
    adapter = ADAPTER_REGISTRY.get(dtype, ADAPTER_REGISTRY["generic"])
    adapted_df, meta = adapter.adapt(df)
    meta["detected_type"] = dtype
    return adapted_df, meta


def generate_synthetic_apt_dataset(
    n_samples: int = 2400,
    random_state: int = DEFAULT_RANDOM_STATE,
    save_to_sample_dir: bool = False,
) -> pd.DataFrame:
    """Generate a clearly labelled SYNTHETIC APT demonstration dataset.

    Models realistic overlapping Benign, Suspicious, and Malicious host/network
    behaviours across hosts, users, campaigns, and timestamps so group-based and
    time-based leakage prevention work authentically.
    """
    rng = np.random.default_rng(random_state)
    ensure_directories()

    # Realistic class imbalance (~68% Benign, ~18% Suspicious, ~14% Malicious)
    n_benign = int(round(n_samples * 0.68))
    n_suspicious = int(round(n_samples * 0.18))
    n_malicious = n_samples - n_benign - n_suspicious

    base_time = pd.Timestamp("2026-01-10T08:00:00Z")

    def _build_subset(count: int, label: str, campaign_pool: List[str], host_pool: List[str], user_pool: List[str]) -> pd.DataFrame:
        if label == "Benign":
            protocols = rng.choice(["TCP", "UDP", "HTTPS", "DNS"], size=count, p=[0.35, 0.20, 0.35, 0.10])
            dst_ports = rng.choice([443, 80, 53, 8080, 22, 445], size=count, p=[0.45, 0.22, 0.18, 0.08, 0.04, 0.03])
            src_ports = rng.integers(1024, 65000, size=count)
            conn_dur = np.clip(rng.gamma(shape=1.6, scale=8.0, size=count), 0.1, 300.0)
            bytes_sent = np.clip(rng.lognormal(mean=7.2, sigma=1.1, size=count), 64, 150_000)
            bytes_recv = np.clip(rng.lognormal(mean=8.1, sigma=1.2, size=count), 64, 400_000)
            packet_count = np.clip((bytes_sent + bytes_recv) / rng.uniform(220, 750, size=count), 2, 2000).astype(int)
            conn_freq = np.clip(rng.gamma(shape=1.5, scale=2.2, size=count), 0.1, 35.0)
            ext_ip = rng.choice([0, 1], size=count, p=[0.78, 0.22])
            dns_ent = np.clip(rng.normal(2.7, 0.45, size=count), 1.0, 4.4)
            failed_auth = rng.poisson(0.25, size=count)
            unusual_login = rng.choice([0, 1], size=count, p=[0.93, 0.07])
            priv_esc = rng.choice([0, 1], size=count, p=[0.97, 0.03])
            proc_spawn = np.clip(rng.poisson(3.2, size=count), 0, 20)
            parent_child = np.clip(rng.beta(1.5, 8.0, size=count), 0.0, 0.85)
            reg_mod = rng.poisson(0.2, size=count)
            lat_smb = rng.poisson(0.15, size=count)
            file_acc = np.clip(rng.gamma(1.8, 4.0, size=count), 0.0, 60.0)
            hours = rng.choice(np.arange(24), size=count, p=[
                0.01, 0.01, 0.01, 0.01, 0.01, 0.02, 0.04, 0.07,
                0.10, 0.11, 0.11, 0.10, 0.09, 0.09, 0.08, 0.06,
                0.04, 0.02, 0.01, 0.005, 0.002, 0.001, 0.001, 0.001
            ])
            inter_ev = np.clip(rng.exponential(18.0, size=count), 0.5, 300.0)
            burst = np.clip(rng.poisson(2.0, size=count), 1, 15)
            attack_cats = np.array(["Normal"] * count)
            orig_labels = np.array(["BENIGN"] * count)
        elif label == "Suspicious":
            protocols = rng.choice(["TCP", "HTTPS", "SMB", "RDP", "DNS"], size=count, p=[0.30, 0.22, 0.18, 0.15, 0.15])
            dst_ports = rng.choice([22, 445, 3389, 443, 8443, 5985], size=count, p=[0.22, 0.24, 0.18, 0.18, 0.10, 0.08])
            src_ports = rng.integers(1024, 65000, size=count)
            conn_dur = np.clip(rng.gamma(shape=2.2, scale=22.0, size=count), 0.2, 900.0)
            bytes_sent = np.clip(rng.lognormal(mean=8.3, sigma=1.15, size=count), 120, 800_000)
            bytes_recv = np.clip(rng.lognormal(mean=8.0, sigma=1.25, size=count), 100, 700_000)
            packet_count = np.clip((bytes_sent + bytes_recv) / rng.uniform(180, 600, size=count), 3, 4000).astype(int)
            conn_freq = np.clip(rng.gamma(shape=3.0, scale=4.5, size=count), 0.5, 65.0)
            ext_ip = rng.choice([0, 1], size=count, p=[0.48, 0.52])
            dns_ent = np.clip(rng.normal(3.45, 0.5, size=count), 1.5, 4.9)
            failed_auth = rng.poisson(2.9, size=count)
            unusual_login = rng.choice([0, 1], size=count, p=[0.45, 0.55])
            priv_esc = rng.poisson(0.7, size=count)
            proc_spawn = np.clip(rng.poisson(8.5, size=count), 1, 35)
            parent_child = np.clip(rng.beta(3.2, 3.8, size=count), 0.05, 0.96)
            reg_mod = rng.poisson(1.4, size=count)
            lat_smb = rng.poisson(1.8, size=count)
            file_acc = np.clip(rng.gamma(2.5, 8.0, size=count), 1.0, 120.0)
            hours = rng.choice(np.arange(24), size=count)
            inter_ev = np.clip(rng.exponential(8.5, size=count), 0.2, 180.0)
            burst = np.clip(rng.poisson(5.5, size=count), 1, 25)
            attack_cats = rng.choice(["Reconnaissance", "Credential_Access", "Discovery"], size=count, p=[0.4, 0.35, 0.25])
            orig_labels = np.array([f"SUSPICIOUS_{c.upper()}" for c in attack_cats])
        else:  # Malicious
            protocols = rng.choice(["HTTPS", "TCP", "SMB", "RDP", "DNS"], size=count, p=[0.30, 0.25, 0.20, 0.13, 0.12])
            dst_ports = rng.choice([445, 3389, 443, 8443, 4444, 53], size=count, p=[0.24, 0.16, 0.24, 0.15, 0.12, 0.09])
            src_ports = rng.integers(1024, 65000, size=count)
            conn_dur = np.clip(rng.gamma(shape=2.6, scale=48.0, size=count), 0.5, 2400.0)
            bytes_sent = np.clip(rng.lognormal(mean=9.8, sigma=1.35, size=count), 400, 6_000_000)
            bytes_recv = np.clip(rng.lognormal(mean=8.6, sigma=1.2, size=count), 200, 1_500_000)
            packet_count = np.clip((bytes_sent + bytes_recv) / rng.uniform(160, 580, size=count), 5, 18000).astype(int)
            conn_freq = np.clip(rng.gamma(shape=3.6, scale=6.2, size=count), 1.0, 95.0)
            ext_ip = rng.choice([0, 1], size=count, p=[0.28, 0.72])
            dns_ent = np.clip(rng.normal(3.95, 0.45, size=count), 2.0, 5.2)
            failed_auth = rng.poisson(4.6, size=count)
            unusual_login = rng.choice([0, 1], size=count, p=[0.22, 0.78])
            priv_esc = np.clip(rng.poisson(2.4, size=count), 0, 12)
            proc_spawn = np.clip(rng.poisson(14.5, size=count), 2, 55)
            parent_child = np.clip(rng.beta(5.2, 2.1, size=count), 0.15, 0.99)
            reg_mod = rng.poisson(3.2, size=count)
            lat_smb = rng.poisson(3.8, size=count)
            file_acc = np.clip(rng.gamma(3.4, 14.0, size=count), 2.0, 260.0)
            hours = rng.choice(np.arange(24), size=count, p=[
                0.08, 0.09, 0.09, 0.08, 0.07, 0.05, 0.03, 0.02,
                0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02,
                0.02, 0.03, 0.04, 0.04, 0.05, 0.05, 0.05, 0.05
            ])
            inter_ev = np.clip(rng.exponential(4.2, size=count), 0.1, 90.0)
            burst = np.clip(rng.poisson(9.0, size=count), 2, 40)
            attack_cats = rng.choice(
                ["Lateral_Movement", "Privilege_Escalation", "Persistence", "Command_and_Control", "Data_Exfiltration"],
                size=count,
                p=[0.24, 0.20, 0.18, 0.22, 0.16],
            )
            orig_labels = np.array([f"APT_{c.upper()}" for c in attack_cats])

        hosts = rng.choice(host_pool, size=count)
        users = rng.choice(user_pool, size=count)
        campaigns = rng.choice(campaign_pool, size=count)
        minute_offsets = rng.integers(0, 60 * 24 * 14, size=count)
        timestamps = [
            (base_time + pd.Timedelta(minutes=int(m))).isoformat() for m in minute_offsets
        ]

        src_ips = [f"10.12.{int(rng.integers(1, 8))}.{int(rng.integers(10, 240))}" for _ in range(count)]
        dst_ips = [
            f"198.51.100.{int(rng.integers(2, 250))}" if e == 1 else f"10.12.{int(rng.integers(1, 8))}.{int(rng.integers(10, 240))}"
            for e in ext_ip
        ]

        return pd.DataFrame(
            {
                "timestamp": timestamps,
                "host_id": hosts,
                "user_id": users,
                "src_ip": src_ips,
                "dst_ip": dst_ips,
                "campaign_id": campaigns,
                "protocol": protocols,
                "src_port": src_ports,
                "dst_port": dst_ports,
                "connection_duration_sec": np.round(conn_dur, 3),
                "bytes_sent": np.round(bytes_sent, 1),
                "bytes_received": np.round(bytes_recv, 1),
                "packet_count": packet_count,
                "connection_frequency_per_min": np.round(conn_freq, 3),
                "external_ip_flag": ext_ip,
                "dns_query_entropy": np.round(dns_ent, 3),
                "failed_auth_count": failed_auth,
                "unusual_login_hour_flag": unusual_login,
                "privilege_escalation_attempts": priv_esc,
                "process_spawn_count": proc_spawn,
                "parent_child_anomaly_score": np.round(parent_child, 4),
                "registry_or_service_mod_count": reg_mod,
                "lateral_smb_rdp_count": lat_smb,
                "file_access_frequency": np.round(file_acc, 2),
                "hour_of_day": hours,
                "inter_event_interval_sec": np.round(inter_ev, 3),
                "session_event_burst": burst,
                "attack_category": attack_cats,
                "original_label": orig_labels,
                "label": label,
                "dataset_source": "SYNTHETIC_DEMO",
                "is_synthetic": True,
            }
        )

    # Disjoint host/campaign pools help simulate realistic group splits while allowing some shared hosts
    benign_df = _build_subset(
        n_benign,
        "Benign",
        campaign_pool=[f"CAMP-BENIGN-{i:02d}" for i in range(1, 16)],
        host_pool=[f"WS-{i:03d}" for i in range(1, 45)],
        user_pool=[f"user_{i:03d}" for i in range(1, 40)],
    )
    susp_df = _build_subset(
        n_suspicious,
        "Suspicious",
        campaign_pool=[f"CAMP-SUSP-{i:02d}" for i in range(1, 10)],
        host_pool=[f"WS-{i:03d}" for i in range(25, 55)],
        user_pool=[f"user_{i:03d}" for i in range(25, 50)],
    )
    mal_df = _build_subset(
        n_malicious,
        "Malicious",
        campaign_pool=[f"CAMP-APT-{i:02d}" for i in range(1, 9)],
        host_pool=[f"WS-{i:03d}" for i in range(40, 62)],
        user_pool=[f"user_{i:03d}" for i in range(38, 56)],
    )

    full_df = pd.concat([benign_df, susp_df, mal_df], ignore_index=True)
    full_df = full_df.sort_values("timestamp").reset_index(drop=True)
    full_df.insert(0, "event_id", [f"EVT-{i+1:06d}" for i in range(len(full_df))])

    # Add realistic telemetry noise and guaranteed per-class borderline overlap (~2.5% Benign, ~4.5% Suspicious/Malicious)
    for col in (
        "bytes_sent",
        "bytes_received",
        "connection_duration_sec",
        "connection_frequency_per_min",
        "dns_query_entropy",
        "file_access_frequency",
        "inter_event_interval_sec",
    ):
        jitter = rng.normal(1.0, 0.12, size=len(full_df))
        full_df[col] = np.clip(full_df[col].values * jitter, 0.01, None)

    for cls_name, frac in (("Benign", 0.025), ("Suspicious", 0.045), ("Malicious", 0.045)):
        cls_indices = np.where(full_df["label"].values == cls_name)[0]
        n_flip = max(1, int(round(frac * len(cls_indices))))
        chosen = rng.choice(cls_indices, size=min(n_flip, len(cls_indices)), replace=False)
        for idx in chosen:
            if cls_name == "Benign":
                full_df.at[idx, "label"] = "Suspicious"
            elif cls_name == "Suspicious":
                full_df.at[idx, "label"] = str(rng.choice(["Benign", "Malicious"]))
            else:
                full_df.at[idx, "label"] = "Suspicious"

    # Inject small realistic missingness (~1.5% on a few numeric columns) & a couple duplicates to test cleaning
    for col in ("dns_query_entropy", "connection_duration_sec", "inter_event_interval_sec"):
        mask = rng.random(len(full_df)) < 0.015
        full_df.loc[mask, col] = np.nan

    if save_to_sample_dir:
        csv_path = SAMPLE_DATA_DIR / "synthetic_apt_demo.csv"
        json_path = SAMPLE_DATA_DIR / "synthetic_apt_demo.json"
        full_df.to_csv(csv_path, index=False)
        full_df.head(250).to_json(json_path, orient="records", indent=2)

    return full_df


def load_or_create_demo_dataset() -> pd.DataFrame:
    """Load the synthetic demo dataset from `data/sample/`, creating it if absent."""
    ensure_directories()
    csv_path = SAMPLE_DATA_DIR / "synthetic_apt_demo.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        if "is_synthetic" not in df.columns:
            df["is_synthetic"] = True
        return df
    return generate_synthetic_apt_dataset(save_to_sample_dir=True)
