"""Unit and integration tests for datasets, preprocessing, RF training, SHAP, APT analysis, and risk scoring."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.apt_analysis import analyze_apt_behaviours
from src.config import RandomForestConfig
from src.datasets import adapt_dataset, generate_synthetic_apt_dataset, load_structured_file
from src.feature_engineering import engineer_features
from src.predict import ThreatDetectionPipeline
from src.preprocessing import CybersecurityPreprocessor, PreprocessingConfig
from src.reporting import generate_csv_report, generate_pdf_report
from src.risk_scoring import RiskScoringEngine
from src.train import train_pipeline


def test_feature_engineering_does_not_fabricate_missing_columns() -> None:
    df = pd.DataFrame({"failed_auth_count": [0, 3], "dst_port": [443, 445], "label": ["Benign", "Malicious"]})
    enriched, engineered = engineer_features(df)
    assert "is_privileged_port" in engineered
    assert "bytes_ratio" not in engineered
    assert "auth_failure_rate" not in engineered
    assert "bytes_sent" not in enriched.columns


def test_dataset_adapters_and_structured_loaders(tmp_path: Path) -> None:
    # CIC-IDS2018 style CSV
    cic_df = pd.DataFrame(
        {
            "Dst Port": [443, 22],
            "Protocol": [6, 6],
            "Flow Duration": [500000, 1200000],
            "Tot Fwd Pkts": [10, 45],
            "Tot Bwd Pkts": [12, 5],
            "TotLen Fwd Pkts": [1200, 5400],
            "TotLen Bwd Pkts": [3600, 400],
            "Label": ["Benign", "SSH-Bruteforce"],
        }
    )
    csv_path = tmp_path / "cic_sample.csv"
    cic_df.to_csv(csv_path, index=False)
    loaded = load_structured_file(csv_path)
    adapted, meta = adapt_dataset(loaded)
    assert meta["detected_type"] == "cicids2018"
    assert list(adapted["label"]) == ["Benign", "Suspicious"]
    assert list(adapted["original_label"]) == ["Benign", "SSH-Bruteforce"]
    assert "packet_count" in adapted.columns

    # JSONL loader + OpTC adapter
    jsonl_path = tmp_path / "optc_sample.jsonl"
    records = [
        {"actorID": "u1", "objectID": "o1", "action": "CREATE", "hostname": "H1", "dest_port": 445, "label": "APT_LATERAL"},
        {"actorID": "u2", "objectID": "o2", "action": "READ", "hostname": "H2", "dest_port": 443, "label": "BENIGN"},
    ]
    jsonl_path.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
    optc_loaded = load_structured_file(jsonl_path)
    optc_adapted, optc_meta = adapt_dataset(optc_loaded)
    assert optc_meta["detected_type"] == "optc"
    assert set(optc_adapted["label"]) == {"Malicious", "Benign"}

    with pytest.raises(ValueError):
        load_structured_file(b"x", filename="bad.xlsx")


def test_preprocessing_leakage_prevention_and_feature_ordering() -> None:
    df = generate_synthetic_apt_dataset(n_samples=360, random_state=7)
    # Inject duplicate row to verify deduplication
    df_dup = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    cleaned, clean_stats = CybersecurityPreprocessor.clean_dataframe(df_dup, drop_duplicates=True)
    assert clean_stats["duplicates_removed"] == 1

    prep = CybersecurityPreprocessor(PreprocessingConfig(split_strategy="group", group_column="campaign_id", use_smote=True))
    train_df, test_df, split_rep = prep.split_data(cleaned, target_col="label")
    assert split_rep["group_overlap_count"] == 0
    assert split_rep["leakage_verified"] is True

    prep.fit(train_df, target_col="label")
    X_train = prep.transform_dataframe(train_df)
    # Transform test with shuffled column order to verify consistent output ordering
    shuffled_test = test_df[list(reversed(test_df.columns))]
    X_test = prep.transform_dataframe(shuffled_test)
    assert list(X_train.columns) == list(X_test.columns) == prep.selected_feature_names_
    assert "host_id" not in X_train.columns
    assert "campaign_id" not in X_train.columns


def test_training_prediction_shap_apt_risk_and_reports(tmp_path: Path) -> None:
    df = generate_synthetic_apt_dataset(n_samples=450, random_state=11)
    train_res = train_pipeline(
        df=df,
        dataset_name="Unit Test Synthetic Dataset",
        dataset_hint="synthetic_demo",
        rf_config=RandomForestConfig(n_estimators=40, max_depth=10, random_state=11),
        prep_config=PreprocessingConfig(random_state=11),
        run_cv=True,
        run_ablation=True,
        save_artifacts=False,
    )
    meta = train_res["metadata"]
    assert meta["is_synthetic"] is True
    assert 0.0 <= meta["evaluation_metrics"]["accuracy"] < 1.0
    assert len(meta["all_models_evaluation"]) >= 20
    for m in meta["all_models_evaluation"]:
        assert m["accuracy"] < 1.0
        assert m["precision_macro"] < 1.0
        assert m["recall_macro"] < 1.0
        assert m["f1_macro"] < 1.0
    assert len(meta["global_shap_rankings"]) == len(meta["selected_features"])
    assert len(meta["ablation_results"]) >= 2
    assert meta["cross_validation"]["performed"] is True

    pipeline = ThreatDetectionPipeline(
        model=train_res["model"],
        preprocessor=train_res["preprocessor"],
        metadata=meta,
    )
    batch_df = df.tail(30).reset_index(drop=True)
    batch_out = pipeline.predict_batch(batch_df, dataset_hint="synthetic_demo", compute_shap=True)
    assert batch_out["summary"]["total_events"] == 30
    first_pred = batch_out["predictions"][0]
    assert first_pred["predicted_class"] in {"Benign", "Suspicious", "Malicious"}
    assert 0.0 <= first_pred["risk_score"] <= 100.0
    assert first_pred["severity_level"] in {"Low", "Medium", "High"}
    assert len(first_pred["top_contributing_features"]) > 0
    assert "statistical" in first_pred["human_readable_explanation"].lower()

    # Local SHAP single row explanation + plot generation
    local_exp = pipeline.explain_single_row(batch_df.iloc[[0]])
    assert "waterfall_b64" in local_exp["plots"]
    assert "force_b64" in local_exp["plots"]

    # Risk scoring boundaries
    engine = RiskScoringEngine()
    low = engine.score_event({"Benign": 0.95, "Suspicious": 0.04, "Malicious": 0.01}, 0.05, 0.0, 0.1)
    high = engine.score_event({"Benign": 0.02, "Suspicious": 0.10, "Malicious": 0.88}, 0.92, 0.85, 0.8)
    assert low["severity_level"] == "Low"
    assert high["severity_level"] == "High"

    # APT correlation
    apt_res = analyze_apt_behaviours(batch_df, predictions=[p["predicted_class"] for p in batch_out["predictions"]])
    assert "stage_counts" in apt_res

    # CSV and PDF report generation
    csv_bytes = generate_csv_report(batch_out["predictions"], output_path=tmp_path / "rep.csv")
    pdf_bytes = generate_pdf_report(batch_out["summary"], batch_out["predictions"], meta, output_path=tmp_path / "rep.pdf")
    assert b"event_id,timestamp" in csv_bytes
    assert pdf_bytes.startswith(b"%PDF")
