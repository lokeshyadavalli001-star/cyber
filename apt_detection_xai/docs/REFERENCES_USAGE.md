# Reference Usage & Mapping Guide

**Project:** Explainable Artificial Intelligence for Advanced Persistent Threat (APT) Detection Using Random Forest, Ensemble ML/DL, and SHAP  
**Repository:** `https://github.com/lokeshyadavalli001-star/cyber`

This shareable reference guide explains how each cited academic paper and cybersecurity dataset reference is directly implemented across the codebase, evaluation pipeline, and interactive dashboard.

---

## Summary Table

| # | Reference | Core Contribution | Primary Implementation Files |
| :--- | :--- | :--- | :--- |
| 1 | Breiman (2001) | Random Forest bagging ensemble | `src/config.py`, `src/train.py`, `src/model_zoo.py`, `src/predict.py` |
| 2 | Lundberg & Lee (2017) | Unified Shapley additive attributions (SHAP) | `src/explainability.py`, `src/xai_benchmark.py`, `src/risk_scoring.py` |
| 3 | Lundberg et al. (2020) | Exact `TreeExplainer` & global tree aggregation | `src/explainability.py`, `src/train.py`, `src/xai_benchmark.py` |
| 4 | Chawla et al. (2002) | SMOTE minority oversampling (train-fold only) | `src/preprocessing.py` |
| 5 | DARPA OpTC (FiveDirections) | Primary host eCAR APT provenance schema & adapter | `src/datasets.py` (`OpTCAdapter`), `src/apt_analysis.py` |
| 6 | Kent (2015) — LANL | Multi-source enterprise auth/flow schema & adapter | `src/datasets.py` (`LANLAdapter`) |
| 7 | Sharafaldin et al. (2018) — CSE-CIC-IDS2018 | CICFlowMeter network flow adapter & ratios | `src/datasets.py` (`CICIDS2018Adapter`), `src/feature_engineering.py` |

---

## Detailed Reference Breakdown

### 1. Random Forests — Breiman, L. (2001)
> **Citation:** Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5–32.

- **Algorithmic Role:** Serves as the primary bagging decision-tree ensemble (`sklearn.ensemble.RandomForestClassifier`) for 3-class threat classification (`Benign`, `Suspicious`, `Malicious`) configured via `RandomForestConfig` (`n_estimators`, `max_depth`, `min_samples_split`, `min_samples_leaf`, `class_weight`, `random_state`).
- **Code Integration:**
  - Configured in `apt_detection_xai/src/config.py` and trained in `apt_detection_xai/src/train.py`.
  - Benchmarked on identical leakage-safe splits alongside 25 other ML & DL classifiers (`evaluate_all_models_on_split` in `src/train.py` and `MODEL_SPECS` in `src/model_zoo.py`).
  - Inference runs in `ThreatDetectionPipeline` (`src/predict.py`).
- **Scientific Safeguard:** Tree-vote class proportions from `predict_proba` are explicitly documented as **uncalibrated probabilities** in the UI (`app/views/overview.py`) and PDF reports (`src/reporting.py`) unless post-hoc calibration is explicitly applied.

---

### 2. SHAP Unified Framework — Lundberg, S. M., & Lee, S.-I. (2017)
> **Citation:** Lundberg, S. M., & Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. *Advances in Neural Information Processing Systems (NeurIPS)*, 30.

- **Algorithmic Role:** Provides the game-theoretic Shapley additive feature attribution framework (`expected_value` baseline + per-feature signed contributions `phi_i`) explaining why any individual network/endpoint event moved toward or away from a threat class.
- **Code Integration:**
  - `SHAPExplainerService` (`src/explainability.py`) normalizes multiclass SHAP outputs into `(n_samples, n_features, n_classes)` tensors (`compute_shap_3d`).
  - Generates local **waterfall** and **force** visualizations, top positive/negative feature driver tables, and strictly feature-grounded natural-language narratives (`_build_human_explanation`).
  - Mean `|SHAP|` contribution magnitudes feed into the configurable 0–100 `RiskScoringEngine` (`src/risk_scoring.py`) and are cross-checked against `LimeTabularExplainer` (`kappa` consistency) in `src/xai_benchmark.py`.
- **Scientific Safeguard:** Dashboard banners and reports explicitly note that SHAP values quantify **statistical model association**, not causal proof of attacker intent.

---

### 3. Exact Tree SHAP — Lundberg, S. M., et al. (2020)
> **Citation:** Lundberg, S. M., Erion, G., Chen, H., DeGrave, A., Prutkin, J. M., Nair, B., et al. (2020). From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence*, 2(1), 56–67.

- **Algorithmic Role:** Enables exact polynomial-time SHAP computation (`shap.TreeExplainer`) for tree-based ensembles instead of slow model-agnostic sampling, and aggregates local attributions into global feature understanding.
- **Code Integration:**
  - `SHAPExplainerService.explain_global` (`src/explainability.py`) aggregates local tree SHAP values into global mean `|SHAP|` rankings, per-class importance breakdowns, and global **beeswarm summary plots** (`app/views/explainability.py`).
  - Used inside `compute_feature_rankings_and_selectors` (`src/xai_benchmark.py`) for the **40% ANOVA + 60% Global SHAP** hybrid feature selection benchmark stage, and inside `evaluate_all_models_on_split` (`src/train.py`) for fast tree-model local explanations (`supports_treeshap=True`).

---

### 4. SMOTE Class-Imbalance Handling — Chawla, N. V., et al. (2002)
> **Citation:** Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). SMOTE: Synthetic Minority Over-sampling Technique. *Journal of Artificial Intelligence Research*, 16, 321–357.

- **Algorithmic Role:** Mitigates severe class imbalance common in cybersecurity intrusion and APT datasets where malicious events are far rarer than benign baseline telemetry.
- **Code Integration:**
  - Implemented via `imblearn.over_sampling.SMOTE` in `CybersecurityPreprocessor.apply_resampling` (`src/preprocessing.py`), automatically adapting `k_neighbors = min(5, min_count - 1)` when minority class counts are small.
- **Leakage Prevention Rule:** Data is partitioned **first** via group-aware (`campaign_id`, `host_id`, `user_id`, `src_ip`) or chronological (`timestamp`) splitting (`split_data`), and `SMOTE` is applied **strictly to the training fold** so synthetic minority rows never contaminate validation or test metrics.

---

### 5. DARPA Transparent Computing / OpTC Dataset (Preferred Primary)
> **Citation:** DARPA Transparent Computing / Operationally Transparent Cyber (OpTC) Dataset. FiveDirections / DARPA. `https://github.com/FiveDirections/OpTC-data`

- **Dataset Role:** Configured as the **preferred primary dataset** (`preferred_rank=1`) when enterprise host provenance telemetry is available in `data/raw/optc/` or uploaded by the researcher.
- **Code Integration:**
  - Registered in `SUPPORTED_DATASETS["optc"]` (`src/datasets.py`) with official FiveDirections/DARPA acquisition instructions.
  - `OpTCAdapter` (`src/datasets.py`) normalizes eCAR fields (`actorID` -> `user_id`, `hostname` -> `host_id`, `properties.src_ip` -> `src_ip`, `properties.dest_ip` -> `dst_ip`, `properties.dest_port` -> `dst_port`, `properties.size` -> `bytes_sent`, `action` -> `optc_action`, `object` -> `optc_object`) into the 3-class target schema (`Benign`, `Suspicious`, `Malicious`) while retaining `original_label`.
  - Host process/privilege/registry concepts also inform the 7 defensive indicator stages in `src/apt_analysis.py`.

---

### 6. LANL Cyber Security Dataset — Kent, A. D. (2015)
> **Citation:** Kent, A. D. (2015). Comprehensive, Multi-Source Cyber-Security Events. Los Alamos National Laboratory. `https://csr.lanl.gov/data/cyber1/`

- **Dataset Role:** Configured as the secondary enterprise authentication/flow dataset (`preferred_rank=2`) for evaluating logon anomalies, red-team compromises, and lateral host transitions.
- **Code Integration:**
  - Registered in `SUPPORTED_DATASETS["lanl"]` (`src/datasets.py`) referencing `auth.txt.gz`, `flows.txt.gz`, `proc.txt.gz`, and `redteam.txt.gz`.
  - `LANLAdapter` (`src/datasets.py`) maps LANL columns (`src_computer`/`source_computer` -> `host_id`, `src_user`/`source_user` -> `user_id`, `duration` -> `connection_duration_sec`, `byte_count` -> `bytes_sent`, `time` -> `timestamp`) into the unified feature pipeline.

---

### 7. CSE-CIC-IDS2018 Dataset — Sharafaldin, I., et al. (2018)
> **Citation:** Sharafaldin, I., Lashkari, A. H., & Ghorbani, A. A. (2018). Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization (CSE-CIC-IDS2018). *ICISSP*. `https://www.unb.ca/cic/datasets/ids-2018.html`

- **Dataset Role:** Configured as the network-flow intrusion benchmark (`preferred_rank=3`) for CICFlowMeter traffic CSV/Parquet files covering benign flows, brute-force, infiltration, botnet, and DoS/DDoS traffic.
- **Code Integration:**
  - Registered in `SUPPORTED_DATASETS["cicids2018"]` (`src/datasets.py`) with AWS S3 / UNB CIC acquisition guidance.
  - `CICIDS2018Adapter` (`src/datasets.py`) maps CICFlowMeter columns (`Flow Duration` converted from microseconds to seconds -> `connection_duration_sec`, `TotLen Fwd/Bwd Pkts` -> `bytes_sent`/`bytes_received`, `Tot Fwd/Bwd Pkts` summed into `packet_count`, `Flow Pkts/s` -> `connection_frequency_per_min`, `Dst Port` -> `dst_port`), while `src/feature_engineering.py` computes derived flow ratios (`bytes_ratio`, `bytes_per_packet`) strictly when underlying columns are observed.

---

## Scientific Integrity & Synthetic Fallback Notice
- **No Bundled External Datasets:** External datasets (OpTC, LANL, CSE-CIC-IDS2018) are never silently downloaded or fabricated as real data.
- **Explicit Synthetic Flagging:** When `data/raw/` does not contain external files, the application runs on a clearly labelled **Synthetic APT Demonstration Dataset** (`is_synthetic=True`, `data/sample/synthetic_apt_demo.csv`) and marks every dashboard banner, SQLite record, and exported PDF/CSV report accordingly.
- **Defensive Scope:** The system supports offline defensive cybersecurity research and analyst triage; it does not claim threat-actor group attribution.
