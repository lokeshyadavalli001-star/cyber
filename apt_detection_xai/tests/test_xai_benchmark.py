"""Tests for the 24-model (ML+DL) XAI-IDS benchmark, SHAP+LIME consistency, and API."""

from __future__ import annotations

from fastapi.testclient import TestClient

from backend import api as api_module
from src.benchmark_datasets import BENCHMARK_ATTACK_SPECS, generate_synthetic_attack_dataset, preprocess_benchmark_dataframe
from src.model_zoo import MODEL_SPECS, build_model
from src.xai_benchmark import explain_model_instance_live, run_attack_benchmark


def test_all_24_models_instantiate_and_fit() -> None:
    assert len(MODEL_SPECS) >= 20
    df = generate_synthetic_attack_dataset("pfcp_session_deletion", n_samples=200, save_to_sample=False)
    X, y, meta = preprocess_benchmark_dataframe(df, "pfcp_session_deletion")
    assert meta["is_synthetic"] is True
    assert X.shape[1] == 9

    for spec in MODEL_SPECS:
        model, m_meta = build_model(spec.key, random_state=42, fast_dl_epochs=3)
        model.fit(X.values[:140], y.values[:140])
        preds = model.predict(X.values[140:])
        probs = model.predict_proba(X.values[140:])
        assert len(preds) == len(X) - 140
        assert probs.shape == (len(X) - 140, 2)


def test_benchmark_runner_and_local_shap_lime() -> None:
    # Run benchmark on subset of ML + DL models to keep unit test fast while testing full pipeline
    sample_models = ["xgboost", "random_forest", "linear_svm", "mlp", "dnn", "cnn_1d", "tabnet_attn"]
    res = run_attack_benchmark(
        attack_key="portmap",
        model_keys=sample_models,
        feature_subsets=["All Features", "Top 10", "Top 5"],
        lime_num_samples=100,
        fast_dl_epochs=4,
        save_cache=False,
    )
    assert res["is_synthetic"] is True
    assert len(res["top_features_table"]) == 30
    assert len(res["global_beeswarm_b64"]) > 100
    assert len(res["model_results"]) == len(sample_models) * 3
    for row in res["model_results"]:
        assert row["accuracy"] < 100.0
        assert row["precision"] < 100.0
        assert row["recall"] < 100.0
        assert row["f1_score"] < 100.0
    assert len(res["local_xai_comparisons"]) == len(sample_models)
    assert len(res["ablation_results"]) == 12

    live = explain_model_instance_live(
        attack_key="syn_flood",
        model_key="random_forest",
        feature_subset_label="Top 10",
        lime_num_samples=150,
    )
    assert 0.0 <= live["consistency"]["kappa"] <= 1.0
    assert len(live["shap_plot_b64"]) > 100
    assert len(live["lime_plot_b64"]) > 100


def test_benchmark_api_endpoints() -> None:
    client = TestClient(api_module.app)
    r_cat = client.get("/benchmark/catalog")
    assert r_cat.status_code == 200
    body = r_cat.json()
    assert len(body["attacks"]) == len(BENCHMARK_ATTACK_SPECS) == 6
    assert len(body["models"]) >= 20

    r_run = client.post(
        "/benchmark/run",
        json={"attack_key": "pfcp_session_establishment", "model_keys": ["xgboost", "random_forest", "dnn"], "lime_num_samples": 100},
    )
    assert r_run.status_code == 200
    assert len(r_run.json()["model_results"]) == 3

    r_exp = client.post(
        "/benchmark/explain_local",
        json={"attack_key": "portmap", "model_key": "xgboost", "feature_subset_label": "Top 10", "lime_num_samples": 150},
    )
    assert r_exp.status_code == 200
    assert "consistency" in r_exp.json()
