# CreditGuard AI

An end-to-end credit card default prediction and risk analytics platform built with Python, scikit-learn, XGBoost, and Streamlit. It covers deterministic synthetic data generation, quality validation, stratified splitting, cross-validated model training, explainability/fairness auditing, batch CLI scoring, aggregate monitoring, and an interactive four-page web dashboard.

> [!NOTE]
> **Synthetic Data Disclosure:** This project is trained and evaluated entirely on **LLM-pipeline-generated synthetic financial customer data** (100,000 simulated borrower profiles; no real-world credit bureau dataset was used). Metrics and subgroup audits demonstrate pipeline engineering and modeling methodology and do **not** establish real-world credit-risk performance or regulatory fairness.

## Live Demo

- **Streamlit Community Cloud:** [https://creditguard-ai-45.streamlit.app/](https://creditguard-ai-45.streamlit.app/) (entrypoint: `app/app.py` on `main`).

---

## Table of Contents

- [Problem Statement & Objectives](#problem-statement--objectives)
- [Implemented Features](#implemented-features)
- [Technology Stack](#technology-stack)
- [System Architecture](#system-architecture)
- [Machine Learning Workflow](#machine-learning-workflow)
- [Model Performance](#model-performance)
- [Installation & Usage (Windows)](#installation--usage-windows)
- [Running Tests](#running-tests)
- [Repository Structure](#repository-structure)
- [Limitations & Responsible Use](#limitations--responsible-use)
- [Future Improvements](#future-improvements)

---

## Problem Statement & Objectives

Credit card issuers need reliable, auditable risk-scoring workflows to flag accounts at elevated risk of missing their next monthly payment (`default_next_month`).

**Project objectives:**
1. Enforce strict schema validation and leak-free feature engineering inside a single serializable `scikit-learn` `Pipeline`.
2. Benchmark multiple algorithm families and feature sets using reproducible training-only cross-validation and validation-only model, calibration, and threshold selection.
3. Deliver both an interactive analyst dashboard (individual and batch scoring) and a scriptable batch CLI with input/output safety guards.
4. Maintain automated unit, UI, and data-pipeline tests alongside versioned run metadata, a transparent model card, and explainability/fairness audits.

---

## Implemented Features

- **Individual Customer Risk Assessment (`app/app.py`):** Four one-click applicant presets (`Custom`, `Prime`, `Near-Prime`, `Subprime`), six core financial/delinquency inputs with auto-computed credit utilization, an optional expandable 6-month history editor, presentation-only risk tier badges alongside the binary cutoff flag, and CSV export.
- **Portfolio Batch Scoring (`app/app.py` & `src/predict.py`):** Upload UTF-8 CSVs (up to 10 MB / 10,000 rows in the UI, or unlimited via CLI), customize the probability cutoff, inspect per-row missingness and out-of-training-range indicators, and download scored results.
- **Model Evidence Dashboard (`app/app.py`):** Visualizes holdout test KPIs, top permutation-importance drivers, confusion matrix, 10-bin calibration curve, and validation threshold trade-offs.
- **Reproducible Training & Tuning (`src/train.py`):** Compares 10 baseline pipelines (5 algorithms × 2 feature sets), tunes the top 3 candidates via 3-fold `StratifiedKFold` `GridSearchCV`, evaluates sigmoid calibration, selects the threshold on validation data, and evaluates once on the holdout test split.
- **Synthetic Data, Validation & Audit Pipeline (`src/data_gen.py`, `src/data_validate.py`, `src/split_data.py`, `src/audit.py`):** Deterministic seeded data generation, schema/consistency/dominance validation, stratified 70/15/15 splitting with SHA-256 manifests, SHAP/permutation explainability, and subgroup fairness auditing with 95% Wilson confidence intervals.
- **Safety & Privacy Controls (`src/preprocessing.py`, `src/predict.py`):** Rejects malformed/negative/fractional-count inputs, recomputes derived ratios server-side, escapes CSV formula-injection prefixes (`safe_csv`), and logs only aggregate operational metrics (no PII or individual scores) to SQLite alongside Population Stability Index (PSI) checks for batches ≥ 100 rows.
- **Automated Test Suite (`tests/`):** 50 tests covering feature engineering, input validation, leak-free inference, serialization consistency, CSV escaping, aggregate logging, Streamlit UI flows, and the synthetic data/audit pipeline.

---

## Technology Stack

| Layer | Libraries & Tools |
|---|---|
| **Language & Runtime** | Python 3.11 |
| **ML & Preprocessing** | `scikit-learn==1.9.1`, `xgboost==3.2.0`, `lightgbm==4.7.0`, `joblib==1.6.0` |
| **Data & Numerics** | `pandas==3.1.1`, `numpy==2.4.6`, `scipy==1.17.1` |
| **Dashboard & Charts** | `streamlit==1.67.0`, `plotly==7.1.0` |
| **Testing** | `pytest==9.2.0` (`streamlit.testing.v1.AppTest`) |
| **Local Event Store** | Python `sqlite3` (aggregate-only operational metrics) |

Full pinned runtime dependencies are in [requirements-runtime.txt](requirements-runtime.txt) (referenced by [requirements.txt](requirements.txt) for cloud deployment), test dependencies in [requirements-dev.txt](requirements-dev.txt), and exploratory notebook dependencies in [requirements-notebooks.txt](requirements-notebooks.txt).

---

## System Architecture

```mermaid
flowchart LR
    INPUT["Raw Customer Input\n(31 Features via UI or CSV)"] --> VAL["validate_inputs()\nSchema & Range Checks"]
    VAL --> FE["FeatureEngineer\n11 Derived Ratios & Delay Stats"]
    FE --> CT["ColumnTransformer\nImputer + Scaler + OneHotEncoder"]
    CT --> CLF["Calibrated LogisticRegression\n(Feature Set A, T = 0.3185)"]
    CLF --> OUT["PD Score, Review Flag &\nsafe_csv() Export"]
    CLF --> MON["Aggregate SQLite Log &\nPSI Drift Check (>=100 rows)"]
```

For the full system architecture diagram and end-to-end synthetic data/audit workflow, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/DATA_AND_AUDIT_PIPELINE.md](docs/DATA_AND_AUDIT_PIPELINE.md).

---

## Machine Learning Workflow

1. **Synthetic Dataset & Partitions (`src/data_gen.py`, `src/split_data.py`):**
   - 100,000 synthetic borrower profiles (`42` raw columns, multi-factor logistic target model).
   - Stratified 70 / 15 / 15 splits: **70,000** train / **15,000** validation / **15,000** test (`20.19%` default prevalence) with verified zero `customer_id` overlap.
2. **Preprocessing & Feature Engineering (`src/preprocessing.py`):**
   - Stateless `FeatureEngineer` recomputes 11 domain features from the 31 `RAW_FEATURES`.
   - Numeric branch applies `SimpleImputer(strategy="median", add_indicator=True)` (plus `StandardScaler` for Logistic Regression); categorical branch applies `SimpleImputer(strategy="most_frequent")` and `OneHotEncoder(handle_unknown="ignore")`.
3. **Feature Selection & Model Comparison (`src/train.py`):**
   - Evaluates 5 model families (`Logistic regression`, `Decision tree`, `Random forest`, `XGBoost`, `LightGBM`) across **Feature Set A** (15 features) and **Feature Set B** (25 features).
   - Tunes the **top 3** baseline candidates by validation Average Precision (AP) using 3-fold `StratifiedKFold` `GridSearchCV` strictly inside the training split.
4. **Calibration & Threshold Selection (`src/train.py`, `src/evaluation.py`):**
   - Compares 3-fold training-fold sigmoid calibration (`CalibratedClassifierCV`) against raw probabilities using **validation Brier score** (`0.130339` sigmoid vs `0.130343` raw → sigmoid-calibrated model selected).
   - Selects the operating threshold on **validation data** (`T = 0.3185` via `max_recall_at_prec_50`, updated from initial F1 cutoff `0.2626`; `--threshold-strategy accuracy` is also supported).
5. **Final Test Evaluation & Auditing (`src/train.py`, `src/audit.py`):**
   - Evaluates once on the 15,000-row holdout test partition after all model, calibration, and threshold decisions are locked.
   - Audits global permutation importance, end-to-end SHAP explanations, and subgroup fairness metrics on validation data (`reports/audit/`).

---

## Model Performance

All metrics below are taken directly from [models/model_metadata.json](models/model_metadata.json) and [reports/MODEL_CARD.md](reports/MODEL_CARD.md) (run `20261209T083303875620Z`).

### Canonical Model: Validation vs. Holdout Test (`Logistic regression`, Feature Set A, `CalibratedClassifierCV`, `T = 0.3185`)

| Metric | Validation (`n = 15,000`) | Holdout Test (`n = 15,000`) |
|---|---|---|
| **Accuracy** | 79.81% | **80.11%** |
| **Precision** | 50.02% | **50.72%** |
| **Recall** | 50.12% | **52.56%** |
| **F1 Score** | 0.5007 | **0.5162** |
| **MCC** | 0.3742 | **0.3912** |
| **ROC-AUC** | 0.7805 | **0.7892** |
| **Average Precision (AP)** | 0.5099 | **0.5254** |
| **Brier Score** | 0.1303 | **0.1278** |
| **Log Loss** | 0.4148 | **0.4083** |

- **Best CV Parameters:** `C = 1.0` (3-fold training CV AP: `0.5151`).
- **Holdout Test Confusion Matrix (`[[TN, FP], [FN, TP]]`):** `[[10424, 1547], [1437, 1592]]`.

---

## Installation & Usage (Windows)

### Option 1: One-Command Launcher (Recommended)

From the repository root, run:

```powershell
powershell -ExecutionPolicy Bypass -File .\run.ps1
```

`run.ps1` creates `.venv` with Python 3.11 if missing, verifies the pinned runtime dependencies in [requirements-runtime.txt](requirements-runtime.txt), and launches Streamlit at `http://localhost:8501`. Because [models/creditguard_model.joblib](models/creditguard_model.joblib) is committed to Git, a fresh clone starts immediately without retraining.

### Option 2: Manual Setup

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-runtime.txt
.\.venv\Scripts\python.exe -m streamlit run app/app.py
```

### Option 3: Deploy on Streamlit Community Cloud

1. Connect the GitHub repository (`prathamesh9164/CreditGuard-AI`) in [Streamlit Community Cloud](https://share.streamlit.io/).
2. Set **Branch** to `main` and **Main file path** to `app/app.py`.
3. Streamlit Community Cloud reads `.python-version` (`3.11`), `.streamlit/config.toml`, and `requirements.txt` (`-r requirements-runtime.txt`) automatically, loading the tracked `models/creditguard_model.joblib` on startup.

### Batch CLI Scoring

```powershell
.\.venv\Scripts\python.exe -m src.predict examples/sample_customers.csv --output reports/sample_predictions.csv
```

Optional flags: `--threshold 0.35` and `--model path/to/creditguard_model.joblib`.

### Input Contract Notes

- Expects 31 raw features (`src/preprocessing.py` and `examples/sample_customers.csv`).
- Ratios use decimals (`0.45` = 45%). In batch CSV scoring, `credit_utilization` above 100% is permitted (training range `0.01`–`1.25`; out-of-range inputs are counted in `outside_training_range`). In the individual assessment UI, auto-calculated utilization is capped at a `200%` (`2.0`) guardrail.
- `delay_m1`..`delay_m6` must be non-negative whole numbers (`0` = no delay).
- Supported `employment_type` values: `Salaried`, `Self-employed`, `Contract`, `Business owner`, `Unemployed`.

### Retraining (Requires Local Dataset Splits)

If `data/generated/creditguard_v2/splits/{train,validation,test}_raw.csv` are present locally:

```powershell
.\.venv\Scripts\python.exe -m src.train
```

---

## Running Tests

Install the test dependencies and run `pytest`:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -v
```

`pytest.ini` configures `testpaths = tests`, running all **50** tests across [tests/test_pipeline.py](tests/test_pipeline.py), [tests/test_app.py](tests/test_app.py), and [tests/test_data_pipeline.py](tests/test_data_pipeline.py).

---

## Repository Structure

```text
CreditGuard-AI/
├── app/
│   └── app.py                      # 4-page Streamlit risk analytics dashboard
├── configs/
│   └── synthetic_scenarios.json    # Synthetic borrower profiles, risk weights & noise config
├── src/
│   ├── preprocessing.py            # Input validation, FeatureEngineer, sklearn Pipeline
│   ├── train.py                    # 10-model benchmark, top-3 CV tuning, calibration, evaluation
│   ├── evaluation.py               # Metrics (incl. MCC, log_loss), threshold selection, PSI
│   ├── predict.py                  # Artifact loading, single/batch scoring, safe_csv, SQLite log
│   ├── data_gen.py                 # Deterministic synthetic dataset generator
│   ├── data_validate.py            # Synthetic data quality & split integrity validator
│   ├── split_data.py               # Reproducible stratified 70/15/15 splitter
│   └── audit.py                    # Explainability (SHAP/permutation) & subgroup fairness audit
├── tests/
│   ├── test_pipeline.py            # 17 unit tests (features, validation, leakage, CSV, logging)
│   ├── test_app.py                 # 6 Streamlit UI tests (pages, all 4 presets, batch flow)
│   └── test_data_pipeline.py       # 27 tests (validator, generator, splitter, training & audit)
├── models/
│   ├── creditguard_model.joblib    # Serialized canonical calibrated LogisticRegression pipeline
│   └── model_metadata.json         # Canonical metrics, thresholds, feature importance, versions
├── reports/
│   ├── MODEL_CARD.md               # Model card and policy guidance
│   ├── audit/                      # Explainability & fairness reports + plots
│   ├── data_quality_report.md      # Data-quality audit report
│   ├── latest_run.json             # Latest training run identifier
│   ├── model_reports/              # Exploratory notebook summary CSVs
│   └── runs/<run_id>/              # Versioned CV results, model comparison, and metrics JSON
├── notebooks/                      # 01–05 exploratory data & modeling notebooks
├── docs/
│   ├── ARCHITECTURE.md             # System architecture & Mermaid diagram
│   ├── DATA_AND_AUDIT_PIPELINE.md  # 8-stage synthetic data, training & audit guide
│   └── *.pdf                       # Project reference documents
├── examples/
│   └── sample_customers.csv        # 10-row sample CSV template for batch scoring
├── .python-version                 # Pinned Python 3.11 for cloud builders
├── .streamlit/config.toml          # Streamlit theme & upload limits
├── requirements.txt                # Cloud entrypoint (-r requirements-runtime.txt)
├── requirements-runtime.txt        # Pinned runtime & training dependencies
├── requirements-dev.txt            # Runtime + pytest
├── requirements-notebooks.txt      # Exploratory notebook dependencies
├── pytest.ini                      # Pytest configuration
└── run.ps1                         # Windows setup & launch script
```

### Tracked vs. Ignored Files

- **Committed to Git:** Source code (`src/`, `app/`, `tests/`), `configs/synthetic_scenarios.json`, notebooks, docs (`docs/ARCHITECTURE.md`, `docs/DATA_AND_AUDIT_PIPELINE.md`), sample CSV, dependency files, `models/creditguard_model.joblib`, `models/model_metadata.json`, lightweight dataset/split manifests, and `reports/` summaries/audits.
- **Intentionally Gitignored (`.gitignore`):** Large raw/processed/generated datasets (`data/raw/*.csv`, `data/processed/**`, `data/generated/**/*.csv`), old/experimental `.joblib` checkpoints (`models/*.joblib` except `creditguard_model.joblib`, `reports/runs/**/*.joblib`, `experiments/**/*.joblib`), virtual environments (`.venv/`), caches (`__pycache__/`, `.pytest_cache/`), temporary test outputs (`reports/tmp_test/`), and local runtime logs (`reports/prediction_events.sqlite3*`, `reports/sample_predictions.csv`).

---

## Limitations & Responsible Use

- **LLM-Generated Synthetic Data:** All training, validation, and test records are synthetic. Performance on this dataset does **not** establish accuracy, calibration, or generalizability on real borrowers.
- **No Fairness, Temporal, or Cost Validation:** Disparate impact on real populations, out-of-time drift, and asymmetric financial loss matrices have not been evaluated.
- **Non-Causal Explanations:** Permutation importance and SHAP values measure statistical model dependence on synthetic data, not causal effects.
- **Academic Demonstration Only:** Dashboard outputs are risk-scoring estimates and review flags, **not** automated credit approval or rejection decisions.

---

## Future Improvements

- Validate on real-world, temporally split credit-bureau data with an untouched out-of-time holdout.
- Replace F1-based cutoff selection with cost-sensitive threshold optimization tied to expected default loss vs. review cost.
- Conduct formal fairness and bias audits on real applicant populations before any production use.
- Expose a REST inference service if integrating with external banking systems.
