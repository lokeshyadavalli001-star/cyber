# Explainable Artificial Intelligence for Advanced Persistent Threat Detection Using Random Forest and SHAP

> **Postgraduate Cybersecurity & Machine Learning Research Workbench**
>
> A modular, end-to-end research implementation combining leakage-safe cybersecurity telemetry preprocessing, **Random Forest** multiclass threat classification, **SHAP (`TreeExplainer`)** global/local explainability, **APT behavioural stage correlation**, **SQLite** audit persistence, a **FastAPI** REST backend, and an academic **Streamlit + Plotly** dashboard.

---

## Abstract

Advanced Persistent Threats (APTs) consist of multi-stage, low-and-slow adversarial campaigns spanning reconnaissance, credential abuse, privilege escalation, lateral movement, persistence, command-and-control (C2), and exfiltration. Although tree-ensemble classifiers such as Random Forest deliver competitive detection performance on heterogeneous host and network telemetry, black-box predictions hinder analyst trust, triage prioritization, and auditability. This project implements a complete Explainable AI (XAI) detection pipeline pairing **Random Forest** classification with **SHAP (`TreeExplainer`)** game-theoretic feature attributions, explicit leakage-prevention splitting (group- and time-aware), class-imbalance handling via **SMOTE**, dataset-grounded APT behavioural correlation, and downloadable CSV/PDF research reports.

---

## 1. Introduction & Problem Statement

Modern Security Operations Centers (SOCs) face two compounding challenges when defending against APT activity:
1. **Alert Opacity:** Traditional ML intrusion detectors emit a class label or anomaly score without explaining which network or endpoint behaviours drove the decision.
2. **Evaluation Pitfalls in Security ML:** Random row-level train/test splits leak host, user, session, or campaign context across folds, inflating apparent accuracy, while severe class imbalance obscures poor minority-class recall and high false-positive rates (FPR).

This system addresses both challenges by enforcing leakage-safe experimental evaluation alongside transparent, feature-grounded SHAP explanations and analyst-oriented risk prioritization.

---

## 2. Research Objectives

- Detect **Benign**, **Suspicious**, and **Malicious** host/network events using a reproducible **Random Forest** classifier.
- Support heterogeneous research schemas (**DARPA Transparent Computing / OpTC** as preferred primary, **LANL Cyber Security Dataset**, **CSE-CIC-IDS2018**, and generic CSV/JSON/JSONL/Parquet uploads) plus a clearly labelled **Synthetic APT Demonstration Dataset**.
- Prevent temporal and entity/campaign data leakage during splitting and feature selection.
- Integrate **SHAP `TreeExplainer`** for global feature rankings, beeswarm plots, local waterfall/force plots, and human-readable textual narratives strictly grounded in observed model attributions.
- Analyze dataset-supported **APT behavioural indicators** and correlate multi-event entity sequences without making unsupported threat-actor attribution claims.
- Evaluate security performance rigorously via **Recall**, **False Positive Rate (FPR)**, **Macro/Weighted F1**, **ROC-AUC**, **PR-AUC**, cross-validation, and feature-group **ablation experiments**.
- Persist detection sessions, events, and experiment configurations in **SQLite** and export **CSV** and **PDF** research reports.

---

## 3. Literature Review Outline

1. **Machine Learning for Intrusion & APT Detection:** Ensemble tree methods (Breiman, 2001) remain strong baselines for structured host/network tabular telemetry due to robustness to mixed feature scales, nonlinear interactions, and lower inference latency compared to deep sequence models.
2. **Class Imbalance & Leakage in Cyber Datasets:** Severe benign-to-attack skew necessitates minority oversampling such as SMOTE (Chawla et al., 2002) applied strictly within training folds, coupled with host/campaign/time-grouped validation to avoid optimistic leakage.
3. **Explainable AI with SHAP:** Shapley Additive exPlanations (Lundberg & Lee, 2017) and polynomial-time exact `TreeExplainer` (Lundberg et al., 2020) provide locally accurate, consistent feature attributions suitable for SOC alert triage and model auditing.
4. **Provenance & Multi-Source Benchmarks:** DARPA Transparent Computing / OpTC, LANL Enterprise Multi-Source Events (Kent, 2015), and CSE-CIC-IDS2018 (Sharafaldin et al., 2018) form standard empirical foundations for host, authentication, and flow-based threat research.

---

## 4. System Architecture & Workflows

### 4.1 System Architecture Diagram

```mermaid
flowchart TB
    User["Cybersecurity Researcher / Analyst"] --> UI["Streamlit Research Dashboard (7 Pages)"]
    UI -->|REST / In-Process| API["FastAPI Backend (backend/api.py)"]
    API --> DB["SQLite Audit DB (apt_detection.db)"]
    API --> Prep["Adapters & Preprocessing (src/datasets.py, src/preprocessing.py)"]
    Prep --> FE["Feature Engineering (src/feature_engineering.py)"]
    FE --> RF["Random Forest Classifier (src/train.py, src/predict.py)"]
    RF --> SHAP["SHAP TreeExplainer (src/explainability.py)"]
    RF --> Eval["Evaluation & Ablation (src/evaluation.py)"]
    FE --> APT["APT Behavioural Analysis (src/apt_analysis.py)"]
    RF --> Risk["Risk Scoring Engine (src/risk_scoring.py)"]
    SHAP --> Risk
    APT --> Risk
    Risk --> Rep["CSV & PDF Reports (src/reporting.py)"]
```

### 4.2 End-to-End Application Workflow

```mermaid
flowchart LR
    A["Load OpTC / LANL / CIC-IDS2018 / Upload / Demo"] --> B["Schema Adapter & Label Mapping"]
    B --> C["Leakage-Safe Split (Group / Time)"]
    C --> D["Impute, Encode, Prune & Train-Only SMOTE"]
    D --> E["Train Random Forest"]
    E --> F["Evaluate Metrics, CV & Ablation"]
    E --> G["Batch Inference + SHAP TreeExplainer"]
    G --> H["APT Stage Correlation + Risk Scoring"]
    H --> I["SQLite Persistence + Dashboard + CSV/PDF Export"]
```

### 4.3 Data Preprocessing Pipeline

```mermaid
flowchart LR
    R["Raw CSV / JSON / JSONL / Parquet"] --> C1["Clean Inf / Empty / Duplicates"]
    C1 --> C2["Derive Ratios from Existing Columns Only"]
    C2 --> C3["Group/Time Split (0 Entity Overlap)"]
    C3 --> C4["Median/Mode Imputation + OHE/Ordinal Encoding"]
    C4 --> C5["Variance & Collinearity Pruning (Fit on Train)"]
    C5 --> C6["Train-Only SMOTE Resampling"]
```

### 4.4 Explainability (SHAP) Workflow

```mermaid
flowchart LR
    M["Trained RandomForestClassifier"] --> TE["shap.TreeExplainer"]
    X["Ordered Preprocessed Features"] --> TE
    TE --> N["Normalize Multiclass 3D Array (N, F, C)"]
    N --> G["Global Mean |SHAP| Rankings & Beeswarm"]
    N --> L["Local Waterfall & Force Plots"]
    N --> T["Grounded Narrative (Values + SHAP + Disclaimer)"]
```

---

## 5. Supported Datasets & Acquisition

External datasets are **not** bundled automatically and must be acquired from their official repositories:

1. **DARPA Transparent Computing / OpTC *(Preferred Primary)***
   - Reference: `https://github.com/FiveDirections/OpTC-data`
   - Place extracted CSV/JSON/JSONL/Parquet telemetry in `data/raw/optc/` or upload via the dashboard.
2. **LANL Comprehensive Multi-Source Cyber-Security Events**
   - Reference: `https://csr.lanl.gov/data/cyber1/`
   - Place prepared CSV/JSON files in `data/raw/lanl/`.
3. **CSE-CIC-IDS2018**
   - Reference: `https://www.unb.ca/cic/datasets/ids-2018.html`
   - Place flow CSV files in `data/raw/cicids2018/`.
4. **Synthetic APT Demonstration Dataset *(Offline Fallback)***
   - Stored in `data/sample/synthetic_apt_demo.csv` with `is_synthetic=True`.
   - Used strictly to demonstrate and test the end-to-end pipeline when external datasets are not downloaded. Synthetic metrics are always visibly flagged and never presented as real benchmark findings.

---

## 6. Machine Learning, SHAP & Risk Methodology

- **Classification Schema:** `Benign`, `Suspicious`, `Malicious` (while retaining `original_label` and `attack_category` when available).
- **Random Forest Configuration:** Configurable `n_estimators` (default 200), `max_depth` (default 16), `min_samples_split` (5), `min_samples_leaf` (2), `class_weight="balanced_subsample"`, and fixed `random_state=42`.
- **Uncalibrated Probability Safeguard:** Random Forest `predict_proba` outputs represent tree-vote proportions and are explicitly labelled as uncalibrated unless post-hoc calibration is added.
- **Risk Scoring (0–100 Heuristic):**
  $$\text{Risk} = 100 \times \frac{0.45 \cdot M + 0.25 \cdot S + 0.20 \cdot A + 0.10 \cdot F}{1.0}$$
  where $M = \min(1, P(\text{Malicious}) + 0.55 \cdot P(\text{Suspicious}))$, $S$ is normalized positive threat SHAP magnitude, $A$ is the APT behavioural indicator score, and $F$ is normalized event frequency. Severity thresholds: **Low** ($<35$), **Medium** ($35\text{--}69.99$), **High** ($\ge 70$).

---

## 7. Project Structure

```text
apt_detection_xai/
├── app/
│   ├── main.py                  # Initialization & baseline training helper
│   ├── dashboard.py             # Streamlit multi-page entrypoint
│   ├── views/                   # 7 academic dashboard pages
│   └── components/              # Dark academic CSS & FastAPI/in-process client
├── backend/
│   ├── api.py                   # FastAPI REST endpoints
│   ├── database.py              # SQLite schema & queries
│   └── schemas.py               # Pydantic request/response models
├── data/
│   ├── raw/                     # User-placed OpTC / LANL / CIC-IDS2018 files
│   ├── processed/
│   └── sample/                  # Clearly labelled synthetic demonstration data
├── models/                      # Persisted random_forest.pkl, preprocessing.pkl, metadata
├── src/
│   ├── config.py                # Centralized paths, classes, RF & risk configs
│   ├── datasets.py              # Dataset registry, adapters, synthetic demo generator
│   ├── feature_engineering.py   # Observed-column derived features
│   ├── preprocessing.py         # Cleaning, leakage-safe split, encoding, SMOTE
│   ├── train.py                 # End-to-end training, CV & ablation runner
│   ├── predict.py               # Explainable batch & single-event inference
│   ├── explainability.py        # SHAP TreeExplainer global/local & narratives
│   ├── apt_analysis.py          # 7-stage APT indicators & entity sequence correlation
│   ├── risk_scoring.py          # Transparent 0-100 risk prioritization engine
│   ├── evaluation.py            # Per-class metrics, FPR, ROC/PR, CV, ablation
│   └── reporting.py             # CSV & PDF research report generators
├── reports/
├── tests/                       # Pytest unit & FastAPI integration tests
├── requirements.txt
├── README.md
└── run.py                       # Unified FastAPI + Streamlit launcher
```

---

## 8. Installation & Execution Guide

### Prerequisites
- Python 3.10+ (tested on Python 3.10.11)

### Installation
```bash
cd apt_detection_xai
python -m pip install -r requirements.txt
```

### Running the Full Application (FastAPI + Streamlit)
```bash
cd apt_detection_xai
python run.py
```
- FastAPI REST API & Swagger Docs: `http://127.0.0.1:8000/docs`
- Streamlit Research Dashboard: `http://localhost:8501`

### Running Tests
```bash
cd apt_detection_xai
python -m pytest -v
```

### Training Explicitly from CLI
```bash
cd apt_detection_xai
python -m src.train
```

---

## 9. Experimental Evaluation & Limitations

All reported metrics, confusion matrices, ROC/PR curves, cross-validation scores, and feature-group ablation tables are computed dynamically from actual model execution on the active dataset and saved in `models/model_metadata.json` and SQLite (`experiments` table).

**Key Limitations:**
1. Without downloading external OpTC, LANL, or CSE-CIC-IDS2018 files into `data/raw/`, the system runs on the clearly labelled synthetic demonstration dataset.
2. Tabular event-level classification does not model full multi-hop provenance graphs; entity sequence correlation provides heuristic timeline grouping only.
3. Random Forest probabilities are uncalibrated vote proportions, and SHAP attributions indicate statistical model association rather than causal proof.
4. No threat-actor group attribution is performed or claimed.

---

## 10. References

1. Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5–32.
2. Lundberg, S. M., & Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. *Advances in Neural Information Processing Systems (NeurIPS)*, 30.
3. Lundberg, S. M., et al. (2020). From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence*, 2(1), 56–67.
4. Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). SMOTE: Synthetic Minority Over-sampling Technique. *Journal of Artificial Intelligence Research*, 16, 321–357.
5. FiveDirections / DARPA. Operationally Transparent Cyber (OpTC) Dataset. `https://github.com/FiveDirections/OpTC-data`
6. Kent, A. D. (2015). Comprehensive, Multi-Source Cyber-Security Events. Los Alamos National Laboratory. `https://csr.lanl.gov/data/cyber1/`
7. Sharafaldin, I., Lashkari, A. H., & Ghorbani, A. A. (2018). Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization (CSE-CIC-IDS2018). *ICISSP*. `https://www.unb.ca/cic/datasets/ids-2018.html`

---

## Collaborators
* **Vidushi Tiwari** (@Minion727)
