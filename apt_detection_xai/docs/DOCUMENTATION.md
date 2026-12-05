# Technical & Research Documentation

**Project Title:** *Explainable Artificial Intelligence for Advanced Persistent Threat Detection Using Random Forest and SHAP*

---

## 1. Executive Summary & Research Scope

This document provides complete architectural, algorithmic, operational, and experimental documentation for the **Explainable AI (XAI) for APT Detection** research system. The platform integrates:

- **Leakage-safe cybersecurity data ingestion & preprocessing** (`src/datasets.py`, `src/feature_engineering.py`, `src/preprocessing.py`)
- **Multiclass Random Forest threat classification** (`src/train.py`, `src/predict.py`)
- **Exact game-theoretic SHAP (`TreeExplainer`) global and local explanations** (`src/explainability.py`)
- **7-stage APT behavioural indicator analysis & entity sequence correlation** (`src/apt_analysis.py`)
- **Configurable operational risk scoring** (`src/risk_scoring.py`)
- **Security-centric evaluation, cross-validation, and feature-group ablation** (`src/evaluation.py`)
- **SQLite audit persistence & FastAPI REST API** (`backend/database.py`, `backend/api.py`, `backend/schemas.py`)
- **CSV / PDF research report generation** (`src/reporting.py`)
- **7-page academic Streamlit + Plotly dashboard** (`app/dashboard.py`, `app/pages/*`)

> **Scientific Integrity Policy:** External benchmark datasets (DARPA OpTC, LANL, CSE-CIC-IDS2018) are not bundled automatically. When external files are absent in `data/raw/`, the system runs on a clearly labelled **Synthetic APT Demonstration Dataset** (`is_synthetic=True`), and all UI views, JSON metadata, and PDF reports explicitly distinguish demonstration results from real experimental benchmarks.

---

## 2. System Architecture & Data Flow

```mermaid
flowchart TB
    subgraph ClientLayer["Frontend & Reporting Layer"]
        UI["Streamlit Dashboard (app/dashboard.py, 7 Pages)"]
        Rep["CSV & PDF Generators (src/reporting.py)"]
    end

    subgraph APILayer["Service & Persistence Layer"]
        API["FastAPI REST Server (backend/api.py)"]
        Client["BackendClient (HTTP + In-Process Fallback)"]
        DB["SQLite Audit DB (backend/apt_detection.db)"]
    end

    subgraph MLLayer["Core ML, XAI & Security Analytics (src/)"]
        DS["Dataset Loaders & Adapters (datasets.py)"]
        FE["Feature Engineering (feature_engineering.py)"]
        PP["CybersecurityPreprocessor (preprocessing.py)"]
        RF["RandomForestClassifier (train.py / predict.py)"]
        SHAP["SHAP TreeExplainer (explainability.py)"]
        APT["APT Stage Correlation (apt_analysis.py)"]
        RISK["RiskScoringEngine (risk_scoring.py)"]
        EVAL["Evaluation, CV & Ablation (evaluation.py)"]
    end

    UI --> Client
    Client -->|HTTP REST or In-Process| API
    API --> DB
    API --> DS --> FE --> PP --> RF
    RF --> SHAP
    RF --> EVAL
    FE --> APT
    RF --> RISK
    SHAP --> RISK
    APT --> RISK
    API --> Rep
```

---

## 3. Dataset Management & Schema Adapters (`src/datasets.py`)

### 3.1 Supported Datasets

| Key | Dataset | Preferred Role | Raw Placement | Official Source |
| :--- | :--- | :--- | :--- | :--- |
| `optc` | DARPA Transparent Computing / OpTC | Primary Preferred | `data/raw/optc/` | `https://github.com/FiveDirections/OpTC-data` |
| `lanl` | LANL Multi-Source Cyber-Security Events | Secondary | `data/raw/lanl/` | `https://csr.lanl.gov/data/cyber1/` |
| `cicids2018` | CSE-CIC-IDS2018 | Network Flow Benchmark | `data/raw/cicids2018/` | `https://www.unb.ca/cic/datasets/ids-2018.html` |
| `synthetic_demo` | Synthetic APT Demonstration Dataset | Offline Demo Fallback | `data/sample/synthetic_apt_demo.csv` | Local generator (`generate_synthetic_apt_dataset`) |

### 3.2 Supported File Formats
`load_structured_file` supports `.csv`, `.json` (list of records, wrapped `{"records"|"events"|"data"|"items": [...]}` or single object), `.jsonl` (newline-delimited JSON), and `.parquet`.

### 3.3 Schema Normalization & Label Mapping
`detect_dataset_type` inspects column signatures (e.g., `actorID`/`objectID`/`action` for OpTC; `Flow Duration`/`Tot Fwd Pkts` for CIC-IDS2018; `auth_orientation`/`logon_type`/`redteam` for LANL) and routes the table to:
- `OpTCAdapter`
- `LANLAdapter`
- `CICIDS2018Adapter`
- `BaseDatasetAdapter` (generic structured logs & synthetic demo)

Original raw labels are preserved in `original_label`, while normalized targets map into:
- `Benign` (`0`, `benign`, `normal`, `clean`, `background`, `false`)
- `Suspicious` (`1`, `suspicious`, `anomaly`, `recon`, `discovery`, `infilteration`, `portscan`, `bruteforce`, etc.)
- `Malicious` (`2`, `malicious`, `apt`, `redteam`, `lateral_movement`, `exfiltration`, `c2`, `bot`, `ddos`, `persistence`, etc.)

---

## 4. Feature Engineering & Leakage-Safe Preprocessing

### 4.1 Feature Engineering (`src/feature_engineering.py`)
`engineer_features(df)` strictly derives features **only** when their source columns exist in the dataset (never inventing unavailable telemetry):

| Engineered Feature | Required Source Columns | Formula / Logic |
| :--- | :--- | :--- |
| `bytes_ratio` | `bytes_sent`, `bytes_received` | `bytes_sent / (max(bytes_received, 0) + 1.0)` |
| `bytes_per_packet` | `bytes_sent`, `bytes_received`, `packet_count` | `(bytes_sent + bytes_received) / max(packet_count, 1.0)` |
| `auth_failure_rate` | `failed_auth_count`, `session_event_burst` | `failed_auth_count / max(session_event_burst, 1.0)` |
| `is_privileged_port` | `dst_port` | `1.0` if `dst_port <= 1024` else `0.0` |
| `hour_of_day` | `timestamp` (if `hour_of_day` absent) | UTC hour `[0..23]` |
| `is_off_hours` | `hour_of_day` | `1.0` if `hour_of_day < 6` or `hour_of_day >= 20` else `0.0` |

### 4.2 Identifier & Leakage Exclusion (`NON_FEATURE_COLUMNS`)
To prevent the classifier from memorizing hostnames, IPs, or campaign IDs, the following columns are excluded from model training features:
`event_id`, `timestamp`, `host_id`, `user_id`, `src_ip`, `dst_ip`, `campaign_id`, `label`, `original_label`, `attack_category`, `dataset_source`, `is_synthetic`.

### 4.3 Preprocessing Pipeline (`CybersecurityPreprocessor` in `src/preprocessing.py`)
1. **Cleaning (`clean_dataframe`)**: Replaces `±inf` and whitespace-only strings with `NaN`; removes duplicate rows (ignoring `event_id`).
2. **Leakage-Safe Splitting (`split_data`)**:
   - `group` (default `auto` when `campaign_id`, `host_id`, `user_id`, or `src_ip` has $\ge 4$ unique values): Uses `StratifiedGroupKFold` (or `GroupShuffleSplit` fallback) and verifies `group_overlap_count == 0`.
   - `time`: Chronological split ordered by `timestamp` when group columns are unavailable.
   - `stratified`: `StratifiedShuffleSplit` fallback.
3. **Imputation, Encoding & Feature Selection (fitted strictly on `train_df`)**:
   - Numeric columns: `SimpleImputer(strategy="median")` + optional `StandardScaler` (`scale_numeric=False` by default so SHAP retains interpretable raw units).
   - Low-cardinality categoricals ($\le 15$ unique): `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore")`.
   - High-cardinality categoricals ($> 15$ unique): `SimpleImputer(strategy="most_frequent")` + `OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)`.
   - Zero-variance pruning (`VarianceThreshold(0.0)`) and collinearity pruning (`|r| > 0.98`).
4. **Class Imbalance Handling (`apply_resampling`)**: Applies `SMOTE` (or `RandomOverSampler` fallback for ultra-small classes) **strictly to the training split** (`X_train_raw`, `y_train_raw`), never to `X_test`.

---

## 5. Machine Learning Model & Evaluation (`src/train.py`, `src/evaluation.py`)

### 5.1 Random Forest Configuration (`RandomForestConfig`)
Default hyperparameters in `src/config.py`:
- `n_estimators = 200`
- `max_depth = 16`
- `min_samples_split = 5`
- `min_samples_leaf = 2`
- `class_weight = "balanced_subsample"`
- `random_state = 42`

> **Probability Calibration Note:** `predict_proba()` outputs from `RandomForestClassifier` represent uncalibrated tree-vote proportions, not calibrated posterior probabilities.

### 5.2 Observed Baseline Evaluation (Synthetic Demonstration Dataset)
Executed on `data/sample/synthetic_apt_demo.csv` (`2,400` rows, `is_synthetic=True`, group split on `campaign_id` with `0` overlap: `1,786` train / `614` test, `SMOTE(k_neighbors=5)` balancing train classes from `{Benign: 1192, Suspicious: 379, Malicious: 215}` to `1,192` per class, `31` selected features):

- **Aggregate Test Metrics:**
  - Accuracy: `0.9886`
  - Macro Precision: `0.9648` | Macro Recall: `0.9772` | Macro F1: `0.9701`
  - Macro OvR ROC-AUC: `0.9990` | Macro PR-AUC: `0.9897`
  - Overall Alert False Positive Rate (Benign flagged non-Benign): `0.0000`
- **Per-Class Test Metrics:**
  - `Benign` (`n=440`): Precision `0.9977`, Recall `1.0000`, F1 `0.9989`, FPR `0.0057`, ROC-AUC `1.0000`
  - `Suspicious` (`n=53`): Precision `0.8966`, Recall `0.9811`, F1 `0.9369`, FPR `0.0107`, ROC-AUC `0.9976`
  - `Malicious` (`n=121`): Precision `1.0000`, Recall `0.9504`, F1 `0.9746`, FPR `0.0000`, ROC-AUC `0.9995`
- **Cross-Validation (`StratifiedGroupKFold(k=5)` on train fold):**
  - Accuracy: `0.9735 ± 0.0230` | Macro F1: `0.7786 ± 0.1596` | Macro Recall: `0.7760 ± 0.1663` (reflecting stricter campaign-held-out variance across minority groups).
- **Feature-Group Ablation Highlights (Macro F1 on Test Split):**
  - `All Features (Baseline)` (31 features): `0.9701`
  - `Without endpoint_privilege_persistence` (26 features): `0.9248` (`Only`: `0.9379`)
  - `Without network` (14 features): `0.9586` (`Only`: `0.8707`)
  - `Without temporal_behavioural` (27 features): `0.9567` (`Only`: `0.7433`)
  - `Without lateral_movement` (29 features): `0.9629` (`Only`: `0.7282`)
  - `Without authentication` (28 features): `0.9737` (`Only`: `0.7821`)

---

## 6. Explainable AI Using SHAP (`src/explainability.py`)

`SHAPExplainerService` wraps `shap.TreeExplainer(model)` and normalizes multiclass outputs across SHAP versions into a unified tensor of shape `(n_samples, n_features, n_classes)` alongside per-class `base_values`:

1. **Global Explanations (`explain_global`)**:
   - Ranks features by overall $\text{mean}(|\text{SHAP}|)$ across classes and per-class $\text{mean}(|\text{SHAP}|)$.
   - Top 5 features in the baseline synthetic model: `failed_auth_count` (`0.0666`), `process_spawn_count` (`0.0651`), `lateral_smb_rdp_count` (`0.0428`), `connection_frequency_per_min` (`0.0402`), `privilege_escalation_attempts` (`0.0389`).
   - Generates global SHAP bar chart and beeswarm summary plot (`Malicious` class).
2. **Local Explanations (`explain_local`)**:
   - Extracts signed SHAP vector $\phi_i^{(c)}$ for target class $c$ such that $f_c(x_i) = \phi_{0}^{(c)} + \sum_j \phi_{i,j}^{(c)}$.
   - Separates positive contributors (increasing class vote proportion) from negative contributors (decreasing class vote proportion).
   - Generates `shap.plots.waterfall` and `shap.plots.force` visualizations.
3. **Human-Readable Explanation (`build_human_readable_explanation`)**:
   - Synthesizes analyst prose strictly from the top observed feature values and signed SHAP values, explicitly stating that SHAP attributions reflect statistical model association rather than causal proof.

---

## 7. APT Behavioural Analysis & Risk Scoring

### 7.1 APT Behavioural Indicators (`src/apt_analysis.py`)
Evaluates 7 defensive behavioural stages strictly when corresponding columns exist:
1. **Initial Access Indicators**: External IP + off-hours login or exposed remote service ports (`22, 3389, 5985, 8443, 4444`).
2. **Suspicious Authentication Behaviour**: `failed_auth_count >= 2`, `auth_failure_rate >= 0.45`, or off-hours failures.
3. **Privilege-Related Anomalies**: `privilege_escalation_attempts >= 1` or `parent_child_anomaly_score >= 0.55`.
4. **Lateral Movement Indicators**: `lateral_smb_rdp_count >= 2` or lateral admin ports (`445, 3389, 5985, 5986`).
5. **Persistence-Related Anomalies**: `registry_or_service_mod_count >= 2` or registry/service edits paired with `process_spawn_count >= 8`.
6. **Command-and-Control (C2) Indicators**: `dns_query_entropy >= 3.55` or high external connection frequency/duration.
7. **Unusual Data Transfer Patterns**: High `bytes_sent` ($\ge 85\text{th}$ percentile baseline) or outbound-to-inbound ratio $\ge 3.0$.

`analyze_apt_behaviours` also correlates flagged events by `host_id` / `user_id` / `src_ip` sorted chronologically to surface multi-stage event progressions while explicitly disclaiming APT group attribution.

### 7.2 Risk Scoring (`RiskScoringEngine` in `src/risk_scoring.py`)
Computes an operational `0–100` prioritization score (explicitly documented as a heuristic, not a calibrated probability):

$$\text{RiskScore} = 100 \times \frac{0.45 \cdot M + 0.25 \cdot S + 0.20 \cdot A + 0.10 \cdot F}{1.0}$$

- $M = \min(1, P(\text{Malicious}) + 0.55 \cdot P(\text{Suspicious}))$
- $S =$ normalized positive threat-class SHAP sum
- $A =$ APT behavioural stage indicator score $[0, 1]$
- $F =$ normalized event frequency/burst factor $[0, 1]$
- **Severity Tiers:** `Low` ($< 35$), `Medium` ($35 \le \text{score} < 70$), `High` ($\ge 70$).

---

## 8. FastAPI REST API & SQLite Database (`backend/`)

### 8.1 REST Endpoints (`backend/api.py`)
| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Service health, model availability, DB path, feature count |
| `GET` | `/datasets/status` | Availability of OpTC, LANL, CIC-IDS2018, and Synthetic Demo |
| `GET` | `/model/status` | Active model metadata, metrics, CV, ablation, global SHAP |
| `POST` | `/train` | Train RF on `synthetic_demo` or available local `data/raw/` dataset |
| `POST` | `/train/upload` | Upload labelled CSV/JSON/JSONL/Parquet and train RF |
| `POST` | `/detect/demo` | Run detection + SHAP + APT analysis on demo batch; log to SQLite |
| `POST` | `/detect/upload` | Upload telemetry file, run detection, log session to SQLite |
| `POST` | `/explain/local` | Compute local SHAP breakdown + waterfall/force PNGs for 1 event |
| `GET` | `/history/sessions` | List historical detection sessions |
| `GET` | `/history/events` | Filter events by `session_id`, `predicted_class`, `severity_level`, `search_text` |
| `GET` | `/history/experiments` | List saved training/evaluation experiments |
| `GET` | `/reports/{session_id}/csv` | Download session detection report as CSV |
| `GET` | `/reports/{session_id}/pdf` | Download academic evaluation & detection report as PDF |

### 8.2 SQLite Schema (`backend/database.py`)
Tables in `backend/apt_detection.db`:
- `datasets`: dataset metadata, adapter type, row/feature counts, `is_synthetic` flag.
- `experiments`: `rf_config_json`, `prep_config_json`, `metrics_json`, `cv_json`, `ablation_json`.
- `detection_sessions`: per-run totals and severity counts.
- `detection_events`: foreign-keyed to `detection_sessions` (`ON DELETE CASCADE`), storing event IDs, timestamps, entity metadata, predictions, probabilities, risk scores, APT stages, top SHAP features, and explanations without storing raw packet payloads.

---

## 9. Dashboard Pages (`app/pages/`)

1. **Overview Dashboard (`overview.py`)**: KPI cards, classification/severity charts, active model status, recent suspicious/malicious activity table.
2. **Threat Detection (`detection.py`)**: Dataset status & acquisition guide, file upload / demo selector, RF hyperparameter training tab, prediction filtering/search, CSV & PDF report downloads.
3. **Explainable AI (`explainability.py`)**: Global Mean |SHAP| charts, beeswarm summary plot, local event selector, human-readable explanation, Plotly + Matplotlib waterfall & force plots, positive/negative attribution tables.
4. **APT Behaviour Analysis (`apt_analysis.py`)**: 7-stage indicator counts, auth vs. connection frequency and lateral vs. outbound byte scatter plots, 6-hour timeline, correlated entity sequence table.
5. **Model Performance (`performance.py`)**: Accuracy, Macro F1, Recall, ROC-AUC, PR-AUC, Alert FPR, confusion matrix, per-class metrics, OvR ROC & PR curves, CV summary, feature-group ablation charts, saved experiment table.
6. **Detection History (`history.py`)**: SQLite session browser, multi-filter event search, filtered CSV and session CSV/PDF exports.
7. **Research & About (`research.py`)**: Research objectives, methodology, dataset descriptions, limitations, future work, and references.

---

## 10. Operations, Testing & Environment Notes

### Running the Application
```powershell
cd apt_detection_xai
python run.py
```
- Dashboard: `http://localhost:8501`
- API Swagger Docs: `http://127.0.0.1:8000/docs`

### Running Tests
```powershell
cd apt_detection_xai
python -m pytest -v
```
Verified tests (`6 passed`):
- `tests/test_pipeline_and_xai.py`: feature engineering non-fabrication, dataset adapters & structured loaders, leakage-safe splitting & column ordering, end-to-end training/prediction/SHAP/APT/risk/CSV/PDF reports.
- `tests/test_backend_and_api.py`: SQLite CRUD & filtering, FastAPI endpoints end-to-end.

### Windows Application Control Compatibility
In environments where Windows Application Control blocks `pip.exe` and `numba._dispatcher`:
- Use `python -m pip` for package installation.
- `NUMBA_DISABLE_JIT=1` is set automatically by `src/explainability.py`, `run.py`, `app/dashboard.py`, and `app/main.py`, allowing `shap.TreeExplainer` (`shap._cext`) to execute cleanly without JIT compilation.
