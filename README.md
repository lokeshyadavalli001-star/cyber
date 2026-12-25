# Cyber — Explainable AI for Advanced Persistent Threat (APT) Detection

This repository hosts [`apt_detection_xai/`](apt_detection_xai/), a modular postgraduate cybersecurity and machine learning research workbench for **Advanced Persistent Threat (APT) detection using Random Forest and SHAP (`TreeExplainer`)**.

## Repository Structure:

```text
cyber/
├── .gitignore
├── README.md
└── apt_detection_xai/
    ├── README.md                    # Full academic overview, methodology & setup
    ├── requirements.txt             # Pinned minimum dependency versions
    ├── run.py                       # Unified FastAPI + Streamlit launcher
    ├── .streamlit/config.toml       # Dark academic Streamlit theme & headless config
    ├── app/                         # Streamlit + Plotly multi-page research dashboard (7 pages)
    │   ├── main.py                  # Workspace, DB & baseline model initializer
    │   ├── dashboard.py             # Navigation shell & backend health sidebar
    │   ├── components/              # Custom CSS styling & FastAPI/in-process client
    │   └── views/                   # Overview, Detection, SHAP, APT Analysis, Performance, History, Research
    ├── backend/                     # FastAPI REST API, Pydantic schemas & SQLite audit DB
    │   ├── api.py                   # REST endpoints (/health, /train, /detect/*, /explain/local, /history/*, /reports/*)
    │   ├── database.py              # SQLite persistence for datasets, sessions, events & experiments
    │   ├── schemas.py               # Request/response validation models
    │   └── apt_detection.db         # Pre-initialized SQLite database
    ├── src/                         # Core ML, XAI, APT correlation, evaluation & reporting modules
    │   ├── config.py                # Paths, class labels, feature groups, RF & risk-scoring configs
    │   ├── datasets.py              # OpTC / LANL / CIC-IDS2018 / generic adapters & synthetic demo generator
    │   ├── feature_engineering.py   # Observed-column derived ratios & temporal indicators
    │   ├── preprocessing.py         # Cleaning, leakage-safe group/time splitting, encoding, pruning & SMOTE
    │   ├── train.py                 # End-to-end training, cross-validation & feature-group ablation
    │   ├── predict.py               # Batch & single-event explainable threat inference
    │   ├── explainability.py        # SHAP TreeExplainer global/local plots & grounded narratives
    │   ├── apt_analysis.py          # 7-stage APT behavioural indicators & entity sequence correlation
    │   ├── risk_scoring.py          # Transparent 0–100 heuristic threat prioritization engine
    │   ├── evaluation.py            # Per-class metrics, FPR, ROC/PR curves, CV & ablation evaluation
    │   └── reporting.py             # CSV & PDF research report generators
    ├── data/sample/                 # Clearly labelled Synthetic APT Demonstration Dataset (CSV & JSON)
    ├── models/                      # Pre-trained baseline Random Forest, preprocessor & metadata JSON
    ├── docs/                        # Technical documentation (Markdown, PDF & generator script)
    └── tests/                       # Pytest unit and FastAPI end-to-end integration tests
```

## Quick Start:


```bash
cd apt_detection_xai
python -m pip install -r requirements.txt
python run.py
```

- **Streamlit Research Dashboard:** `http://localhost:8501`
- **FastAPI REST API & Swagger Docs:** `http://127.0.0.1:8000/docs`
- **Run Test Suite:** `python -m pytest -v` (all 6 unit/integration tests verified passing)

See [apt_detection_xai/README.md](apt_detection_xai/README.md) and [apt_detection_xai/docs/DOCUMENTATION.md](apt_detection_xai/docs/DOCUMENTATION.md) for detailed architecture, mathematical methodology, dataset acquisition instructions, and experimental limitations.

## Collaborators
* **Yadavalli Lokesh** ([@lokeshyadavalli001-star](https://github.com))
* **Vidushi Tiwari** ([@Minion727](https://github.com))
