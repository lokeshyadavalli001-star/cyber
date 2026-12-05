"""Page 7: Research Background, Architecture, Methodology, Limitations & References."""

from __future__ import annotations

import streamlit as st

from app.components.service_client import BackendClient
from app.components.styling import render_page_header


def render(client: BackendClient) -> None:
    render_page_header(
        "Research Methodology & Documentation",
        "Explainable Artificial Intelligence for Advanced Persistent Threat Detection Using Random Forest and SHAP",
    )

    st.markdown(
        """
        ### 1. Research Problem
        Advanced Persistent Threats (APTs) are stealthy, multi-stage cyber intrusions that blend into legitimate enterprise
        network and endpoint activity across prolonged timeframes. While ensemble machine learning models such as Random Forest
        achieve strong predictive discrimination on tabular security telemetry, security operations analysts require transparent,
        auditable explanations of **why** an event was flagged—moving beyond opaque black-box alerts.

        ### 2. Project Objectives
        - Detect suspicious and malicious host/network activity using a reproducible **Random Forest** classifier.
        - Prevent temporal and entity/campaign **data leakage** via group-aware and chronological train/test partitioning.
        - Integrate **SHAP (`TreeExplainer`)** for exact global and local feature attribution on multiclass predictions.
        - Map dataset-supported indicators to APT behavioural stages and correlate multi-event entity sequences.
        - Quantify security performance using **Recall**, **False Positive Rate (FPR)**, **Macro F1**, **ROC-AUC**, **PR-AUC**, cross-validation, and feature-group **ablation studies**.
        - Persist audit trails in **SQLite** and export reproducible **CSV / PDF** research reports.

        ### 3. System Architecture
        1. **Ingestion & Schema Adapters (`src/datasets.py`)**: Supports DARPA Transparent Computing / OpTC (preferred primary),
           LANL Cyber Security Dataset, CSE-CIC-IDS2018, generic CSV/JSON/JSONL/Parquet uploads, and a clearly labelled synthetic demonstration generator.
        2. **Preprocessing & Feature Engineering (`src/feature_engineering.py`, `src/preprocessing.py`)**:
           Computes domain ratios solely from observed columns, imputes missing values, encodes categoricals, prunes collinear/zero-variance features, applies leakage-safe group/time splitting, and applies SMOTE strictly to training folds.
        3. **ML & Evaluation (`src/train.py`, `src/evaluation.py`)**: Trains `RandomForestClassifier` with configurable hyperparameters, evaluates per-class metrics, ROC/PR curves, StratifiedGroupKFold CV, and feature-group ablations.
        4. **Explainable AI (`src/explainability.py`)**: Normalizes multiclass `shap.TreeExplainer` outputs to generate global beeswarm/importance plots, local waterfall/force plots, and grounded textual explanations.
        5. **APT Behaviour & Risk Prioritization (`src/apt_analysis.py`, `src/risk_scoring.py`)**: Evaluates 7 APT behavioural stages and computes a transparent `0-100` heuristic risk score (`Low`, `Medium`, `High`).
        6. **Backend & Dashboard (`backend/`, `app/`)**: FastAPI REST API + SQLite database + Streamlit multi-page research UI.

        ### 4. Supported Research Datasets
        - **DARPA Transparent Computing / OpTC** *(Preferred Primary)*: Host eCAR provenance and red-team APT campaigns (`https://github.com/FiveDirections/OpTC-data`).
        - **LANL Cyber Security Dataset**: Enterprise authentication, flow, DNS, and red-team events (`https://csr.lanl.gov/data/cyber1/`).
        - **CSE-CIC-IDS2018**: Network flow intrusion detection dataset (`https://www.unb.ca/cic/datasets/ids-2018.html`).
        - **Synthetic APT Demonstration Dataset**: Offline demo dataset explicitly tagged `is_synthetic=True` and never conflated with real benchmark results.

        ### 5. Limitations & Scientific Safeguards
        - **Uncalibrated Probabilities**: Random Forest `predict_proba` outputs represent tree-vote proportions rather than calibrated posterior probabilities unless post-hoc calibration (e.g., isotonic/Platt scaling) is applied.
        - **Correlation vs. Causation**: SHAP values explain how observed features contributed to the model's mathematical output; they do not independently prove causal attacker intent.
        - **No Threat-Actor Attribution**: APT stage indicators highlight defensive anomalies for analyst triage and cannot attribute activity to specific threat groups.
        - **Heuristic Risk Score**: The `0-100` risk score combines model outputs, SHAP magnitudes, behavioural indicators, and event frequency for triage ordering, not statistical probability estimation.

        ### 6. Future Enhancements
        - Post-hoc probability calibration (Platt scaling / Isotonic regression) with reliability diagrams and Brier score evaluation.
        - Provenance graph embedding (GNN / temporal graph features) for full DARPA OpTC process-tree lineage analysis.
        - Concept drift monitoring and active analyst feedback loops.

        ### 7. References
        1. Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5–32.
        2. Lundberg, S. M., & Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. *Advances in Neural Information Processing Systems (NeurIPS)*, 30.
        3. Lundberg, S. M., Erion, G., Chen, H., DeGrave, A., Prutkin, J. M., Nair, B., et al. (2020). From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence*, 2(1), 56–67.
        4. Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). SMOTE: Synthetic Minority Over-sampling Technique. *Journal of Artificial Intelligence Research*, 16, 321–357.
        5. DARPA Transparent Computing / Operationally Transparent Cyber (OpTC) Dataset. FiveDirections / DARPA. `https://github.com/FiveDirections/OpTC-data`
        6. Kent, A. D. (2015). Comprehensive, Multi-Source Cyber-Security Events. Los Alamos National Laboratory. `https://csr.lanl.gov/data/cyber1/`
        7. Sharafaldin, I., Lashkari, A. H., & Ghorbani, A. A. (2018). Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization (CSE-CIC-IDS2018). *ICISSP*. `https://www.unb.ca/cic/datasets/ids-2018.html`
        """
    )
