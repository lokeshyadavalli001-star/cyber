"""FastAPI REST API for Explainable AI APT Detection."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, Query, Response, UploadFile

from src.config import (
    DEFAULT_METADATA_PATH,
    DEFAULT_PREPROCESSING_PATH,
    DEFAULT_RF_MODEL_PATH,
    RandomForestConfig,
    ensure_directories,
)
from src.datasets import (
    SUPPORTED_DATASETS,
    check_available_raw_datasets,
    generate_synthetic_apt_dataset,
    load_or_create_demo_dataset,
    load_structured_file,
)
from src.predict import ThreatDetectionPipeline
from src.preprocessing import PreprocessingConfig
from src.reporting import generate_csv_report, generate_pdf_report
from src.train import train_pipeline

from src.benchmark_datasets import BENCHMARK_ATTACK_SPECS, check_benchmark_raw_files
from src.model_zoo import MODEL_SPECS
from src.xai_benchmark import (
    explain_model_instance_live,
    load_cached_benchmark,
    run_attack_benchmark,
)

from .database import DatabaseManager
from .schemas import (
    BenchmarkExplainRequest,
    BenchmarkRunRequest,
    DemoDetectRequest,
    HealthResponse,
    LocalExplainRequest,
    TrainRequest,
)

ensure_directories()

app = FastAPI(
    title="Explainable AI for APT Detection API",
    description=(
        "Research REST API combining Random Forest threat classification, "
        "SHAP TreeExplainer attribution, APT behavioural sequence correlation, "
        "and SQLite experiment/detection history."
    ),
    version="1.0.0",
)

db = DatabaseManager()


def _get_pipeline() -> ThreatDetectionPipeline:
    try:
        return ThreatDetectionPipeline.load_default()
    except FileNotFoundError:
        # Train default baseline automatically on synthetic demonstration dataset if uninitialized
        train_result = train_pipeline(run_cv=True, run_ablation=True, save_artifacts=True)
        db.record_experiment(train_result["metadata"])
        return ThreatDetectionPipeline.load_default()


@app.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    model_exists = DEFAULT_RF_MODEL_PATH.exists() and DEFAULT_PREPROCESSING_PATH.exists()
    feat_count = 0
    if DEFAULT_METADATA_PATH.exists():
        meta = json.loads(DEFAULT_METADATA_PATH.read_text(encoding="utf-8"))
        feat_count = len(meta.get("selected_features", []))
    return HealthResponse(
        status="ok",
        model_loaded=model_exists,
        database_path=str(db.db_path),
        selected_features_count=feat_count,
    )


@app.get("/datasets/status")
def datasets_status() -> Dict[str, Any]:
    raw_status = check_available_raw_datasets()
    preferred = "optc" if raw_status.get("optc", {}).get("available") else "synthetic_demo"
    return {
        "preferred_dataset": preferred,
        "datasets": raw_status,
        "dataset_notes": {k: v.label_mapping_notes for k, v in SUPPORTED_DATASETS.items()},
    }


@app.get("/model/status")
def model_status() -> Dict[str, Any]:
    if not DEFAULT_METADATA_PATH.exists():
        _get_pipeline()
    metadata = json.loads(DEFAULT_METADATA_PATH.read_text(encoding="utf-8"))
    return metadata


@app.post("/train")
def train_model(req: TrainRequest) -> Dict[str, Any]:
    raw_status = check_available_raw_datasets()
    if req.dataset_choice == "synthetic_demo":
        if req.regenerate_synthetic:
            df = generate_synthetic_apt_dataset(
                n_samples=req.n_samples,
                random_state=req.random_state,
                save_to_sample_dir=True,
            )
        else:
            df = load_or_create_demo_dataset()
        dataset_name = "Synthetic APT Demonstration Dataset"
        hint = "synthetic_demo"
    elif req.dataset_choice in raw_status and raw_status[req.dataset_choice]["available"]:
        first_file = raw_status[req.dataset_choice]["files"][0]
        df = load_structured_file(first_file)
        dataset_name = raw_status[req.dataset_choice]["display_name"]
        hint = req.dataset_choice
    else:
        raise HTTPException(
            status_code=400,
            detail=f"Dataset '{req.dataset_choice}' is not locally available in data/raw/. Upload a dataset or select synthetic_demo.",
        )

    rf_cfg = RandomForestConfig(
        n_estimators=req.n_estimators,
        max_depth=req.max_depth,
        min_samples_split=req.min_samples_split,
        min_samples_leaf=req.min_samples_leaf,
        class_weight=req.class_weight,
        random_state=req.random_state,
    )
    prep_cfg = PreprocessingConfig(
        split_strategy=req.split_strategy,
        use_smote=req.use_smote,
        scale_numeric=req.scale_numeric,
        random_state=req.random_state,
    )
    res = train_pipeline(
        df=df,
        dataset_name=dataset_name,
        dataset_hint=hint,
        rf_config=rf_cfg,
        prep_config=prep_cfg,
        run_cv=req.run_cv,
        run_ablation=req.run_ablation,
        train_all_models=req.train_all_models,
        save_artifacts=True,
    )
    exp_id = db.record_experiment(res["metadata"])
    db.record_dataset(
        name=dataset_name,
        adapter_type=res["metadata"]["adapter_metadata"].get("detected_type", "generic"),
        row_count=len(df),
        feature_count=len(res["metadata"]["selected_features"]),
        is_synthetic=res["metadata"]["is_synthetic"],
    )
    return {
        "experiment_id": exp_id,
        "metadata": res["metadata"],
    }


@app.post("/train/upload")
async def train_uploaded_dataset(
    file: UploadFile = File(...),
    dataset_hint: Optional[str] = Form(default=None),
    n_estimators: int = Form(default=200),
    max_depth: Optional[int] = Form(default=16),
    split_strategy: str = Form(default="auto"),
    use_smote: bool = Form(default=True),
) -> Dict[str, Any]:
    raw_bytes = await file.read()
    try:
        df = load_structured_file(raw_bytes, filename=file.filename)
        rf_cfg = RandomForestConfig(n_estimators=n_estimators, max_depth=max_depth)
        prep_cfg = PreprocessingConfig(split_strategy=split_strategy, use_smote=use_smote)
        res = train_pipeline(
            df=df,
            dataset_name=file.filename or "Uploaded Training Dataset",
            dataset_hint=dataset_hint,
            rf_config=rf_cfg,
            prep_config=prep_cfg,
            run_cv=True,
            run_ablation=True,
            save_artifacts=True,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    exp_id = db.record_experiment(res["metadata"])
    return {"experiment_id": exp_id, "metadata": res["metadata"]}


@app.post("/detect/demo")
def detect_demo(req: DemoDetectRequest) -> Dict[str, Any]:
    pipeline = _get_pipeline()
    df = load_or_create_demo_dataset().tail(req.max_rows).reset_index(drop=True)
    output = pipeline.predict_batch(df, dataset_hint="synthetic_demo", compute_shap=True)
    session_id = db.save_detection_session(
        dataset_name=req.dataset_name,
        summary=output["summary"],
        predictions=output["predictions"],
    )
    return {
        "session_id": session_id,
        "summary": output["summary"],
        "predictions": output["predictions"],
        "apt_analysis": {
            "stage_definitions": output["apt_analysis"]["stage_definitions"],
            "stage_counts": output["apt_analysis"]["stage_counts"],
            "correlated_sequences": output["apt_analysis"]["correlated_sequences"],
            "timeline": output["apt_analysis"]["timeline"],
            "attribution_disclaimer": output["apt_analysis"]["attribution_disclaimer"],
        },
    }


@app.post("/detect/upload")
async def detect_upload(
    file: UploadFile = File(...),
    dataset_hint: Optional[str] = Form(default=None),
) -> Dict[str, Any]:
    pipeline = _get_pipeline()
    raw_bytes = await file.read()
    try:
        df = load_structured_file(raw_bytes, filename=file.filename)
        output = pipeline.predict_batch(df, dataset_hint=dataset_hint, compute_shap=True)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    session_id = db.save_detection_session(
        dataset_name=file.filename or "Uploaded Dataset",
        summary=output["summary"],
        predictions=output["predictions"],
    )
    return {
        "session_id": session_id,
        "summary": output["summary"],
        "predictions": output["predictions"],
        "apt_analysis": {
            "stage_definitions": output["apt_analysis"]["stage_definitions"],
            "stage_counts": output["apt_analysis"]["stage_counts"],
            "correlated_sequences": output["apt_analysis"]["correlated_sequences"],
            "timeline": output["apt_analysis"]["timeline"],
            "attribution_disclaimer": output["apt_analysis"]["attribution_disclaimer"],
        },
    }


@app.post("/explain/local")
def explain_local_event(req: LocalExplainRequest) -> Dict[str, Any]:
    pipeline = _get_pipeline()
    row_df = pd.DataFrame([req.event_record])
    try:
        return pipeline.explain_single_row(row_df, target_class_name=req.target_class)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to explain event: {exc}") from exc


@app.get("/history/sessions")
def history_sessions(limit: int = Query(default=50, ge=1, le=200)) -> Dict[str, Any]:
    return {"sessions": db.list_sessions(limit=limit)}


@app.get("/history/events")
def history_events(
    session_id: Optional[str] = Query(default=None),
    predicted_class: Optional[str] = Query(default=None),
    severity_level: Optional[str] = Query(default=None),
    search_text: Optional[str] = Query(default=None),
    limit: int = Query(default=500, ge=1, le=2000),
) -> Dict[str, Any]:
    events = db.query_events(
        session_id=session_id,
        predicted_class=predicted_class,
        severity_level=severity_level,
        search_text=search_text,
        limit=limit,
    )
    return {"events": events}


@app.get("/history/experiments")
def history_experiments(limit: int = Query(default=25, ge=1, le=100)) -> Dict[str, Any]:
    return {"experiments": db.list_experiments(limit=limit)}


@app.get("/reports/{session_id}/csv")
def download_session_csv(session_id: str) -> Response:
    session = db.get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
    events = db.query_events(session_id=session_id, limit=5000)
    csv_bytes = generate_csv_report(events)
    return Response(
        content=csv_bytes,
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="apt_detection_{session_id}.csv"'},
    )


@app.get("/reports/{session_id}/pdf")
def download_session_pdf(session_id: str) -> Response:
    session = db.get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
    events = db.query_events(session_id=session_id, limit=5000)
    metadata = (
        json.loads(DEFAULT_METADATA_PATH.read_text(encoding="utf-8"))
        if DEFAULT_METADATA_PATH.exists()
        else {}
    )
    pdf_bytes = generate_pdf_report(
        session_summary=session.get("summary", session),
        predictions=events,
        model_metadata=metadata,
    )
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="apt_research_report_{session_id}.pdf"'},
    )


@app.get("/benchmark/catalog")
def benchmark_catalog() -> Dict[str, Any]:
    attacks = []
    for key, spec in BENCHMARK_ATTACK_SPECS.items():
        cached = load_cached_benchmark(key)
        raw_path = check_benchmark_raw_files(key)
        attacks.append(
            {
                "key": spec.key,
                "attack_name": spec.attack_name,
                "dataset_family": spec.dataset_family,
                "category": spec.category,
                "feature_count": spec.feature_count_after_prep,
                "supports_feature_reduction": spec.supports_feature_reduction,
                "description": spec.description,
                "source_url": spec.source_url,
                "raw_available": raw_path is not None,
                "cached_available": cached is not None,
            }
        )
    models = [
        {
            "key": m.key,
            "display_name": m.display_name,
            "family": m.family,
            "category": m.category,
            "supports_treeshap": m.supports_treeshap,
            "description": m.description,
        }
        for m in MODEL_SPECS
    ]
    return {"attacks": attacks, "models": models}


@app.get("/benchmark/{attack_key}")
def get_benchmark_results(attack_key: str) -> Dict[str, Any]:
    if attack_key not in BENCHMARK_ATTACK_SPECS:
        raise HTTPException(status_code=404, detail=f"Unknown attack key: {attack_key}")
    cached = load_cached_benchmark(attack_key)
    if cached is not None:
        return cached
    return run_attack_benchmark(attack_key=attack_key, save_cache=True)


@app.post("/benchmark/run")
def post_run_benchmark(req: BenchmarkRunRequest) -> Dict[str, Any]:
    if req.attack_key not in BENCHMARK_ATTACK_SPECS:
        raise HTTPException(status_code=400, detail=f"Unknown attack key: {req.attack_key}")
    return run_attack_benchmark(
        attack_key=req.attack_key,
        model_keys=req.model_keys,
        lime_num_samples=req.lime_num_samples,
        save_cache=(req.model_keys is None),
    )


@app.post("/benchmark/upload")
async def post_upload_benchmark(
    attack_key: str = Form(default="portmap"),
    file: UploadFile = File(...),
    lime_num_samples: int = Form(default=300),
) -> Dict[str, Any]:
    if attack_key not in BENCHMARK_ATTACK_SPECS:
        raise HTTPException(status_code=400, detail=f"Unknown attack key: {attack_key}")
    raw_bytes = await file.read()
    try:
        return run_attack_benchmark(
            attack_key=attack_key,
            lime_num_samples=lime_num_samples,
            uploaded_bytes=raw_bytes,
            uploaded_filename=file.filename,
            save_cache=False,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/benchmark/explain_local")
def post_benchmark_explain_local(req: BenchmarkExplainRequest) -> Dict[str, Any]:
    if req.attack_key not in BENCHMARK_ATTACK_SPECS:
        raise HTTPException(status_code=400, detail=f"Unknown attack key: {req.attack_key}")
    try:
        return explain_model_instance_live(
            attack_key=req.attack_key,
            model_key=req.model_key,
            feature_subset_label=req.feature_subset_label,
            sample_offset=req.sample_offset,
            lime_num_samples=req.lime_num_samples,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Local explanation failed: {exc}") from exc
