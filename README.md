# CreditGuard AI

An end-to-end credit card default prediction and risk analytics platform built with Python, scikit-learn, XGBoost, and Streamlit. It covers reproducible training, cross-validated hyperparameter tuning, threshold optimization, batch CLI scoring, aggregate monitoring, and an interactive four-page web dashboard.

> [!NOTE]
> **Synthetic Data Disclosure:** This project is trained and evaluated entirely on **LLM-generated synthetic financial customer data** (100,000 simulated borrower profiles; no real-world credit bureau dataset was used). Metrics reported here demonstrate pipeline engineering and modeling methodology and do **not** establish real-world credit-risk performance.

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
2. Benchmark multiple algorithm families and feature sets using reproducible training-only cross-validation and validation-only model/threshold selection.
3. Deliver both an interactive analyst dashboard (individual and batch scoring) and a scriptable batch CLI with input/output safety guards.
4. Maintain automated unit and UI tests alongside versioned run metadata and a transparent model card.

---

## Implemented Features

- **Individual Customer Risk Assessment (`app/app.py`):** Four one-click applicant presets (`Custom`, `Prime`, `Near-Prime`, `Subprime`), six core financial/delinquency inputs with auto-computed credit utilization, an optional expandable 6-month history editor, risk tier badges (`Low`, `Moderate`, `High`), and CSV export.
- **Portfolio Batch Scoring (`app/app.py` & `src/predict.py`):** Upload UTF-8 CSVs (up to 10 MB / 10,000 rows in the UI, or unlimited via CLI), customize the probability cutoff, inspect per-row missingness and out-of-training-range indicators, and download scored results.
- **Model Evidence Dashboard (`app/app.py`):** Visualizes holdout test KPIs, top permutation-importance drivers, confusion matrix, 10-bin calibration curve, and validation threshold trade-offs.
- **Reproducible Training & Tuning (`src/train.py`):** Compares 10 baseline pipelines (5 algorithms × 2 feature sets), tunes the top 3 candidates via 3-fold `StratifiedKFold` `GridSearchCV`, evaluates sigmoid calibration, selects the threshold on validation data, and saves versioned run artifacts.
- **Safety & Privacy Controls (`src/preprocessing.py`, `src/predict.py`):** Rejects malformed/negative/fractional-count inputs, recomputes derived ratios server-side so callers cannot spoof engineered features, escapes CSV formula-injection prefixes (`safe_csv`), and logs only aggregate operational metrics (no PII or individual scores) to SQLite alongside Population Stability Index (PSI) checks for batches ≥ 100 rows.
- **Automated Test Suite (`tests/`):** 50 tests covering feature engineering, input validation, leak-free inference, serialization consistency, CSV escaping, aggregate logging, Streamlit UI flows, and the V2 synthetic data/audit pipeline.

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

Full pinned runtime dependencies are in [requirements-runtime.txt](requirements-runtime.txt), test dependencies in [requirements-dev.txt](requirements-dev.txt), and exploratory notebook dependencies in [requirements.txt](requirements.txt).

---

## System Architecture

```mermaid
flowchart LR
    INPUT["Raw Customer Input\n(31 Features via UI or CSV)"] --> VAL["validate_inputs()\nSchema & Range Checks"]
    VAL --> FE["FeatureEngineer\n11 Derived Ratios & Delay Stats"]
    FE --> CT["ColumnTransformer\nMedian/Mode Imputer + OneHotEncoder"]
    CT --> CLF["XGBClassifier\n(Feature Set B, T = 0.59)"]
    CLF --> OUT["PD Score, Review Flag &\nsafe_csv() Export"]
    CLF --> MON["Aggregate SQLite Log &\nPSI Drift Check (>=100 rows)"]
```

For the full training + inference architecture diagram and module-by-module design, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). For the isolated **CreditGuard V2** experimental synthetic data, training, explainability, and fairness audit pipeline, see [docs/V2_PIPELINE.md](docs/V2_PIPELINE.md).

---

## Machine Learning Workflow

1. **Synthetic Dataset & Partitions:**
   - Raw dataset: 100,000 synthetic borrower profiles → **99,750** after removing 250 exact duplicates.
   - Stratified 70 / 15 / 15 splits: **69,825** train / **14,962** validation / **14,963** test (`~19.60%` default rate across all splits).
   - `read_splits()` enforces unique `customer_id`s and verifies zero ID overlap across partitions.
2. **Preprocessing & Feature Engineering (`src/preprocessing.py`):**
   - Stateless `FeatureEngineer` recomputes 11 domain features from the 31 raw inputs (repayment delay counts/mean/max/std, `payment_coverage_ratio`, `payment_to_income_ratio`, `payment_coefficient_variation`, `outstanding_to_income_ratio`, `credit_inquiry_intensity`, `bill_std`, `payment_std`).
   - Numeric branch applies `SimpleImputer(strategy="median", add_indicator=True)` (plus `StandardScaler` for Logistic Regression); categorical branch applies `SimpleImputer(strategy="most_frequent")` and `OneHotEncoder(handle_unknown="ignore")`.
3. **Feature Selection & Model Comparison (`src/train.py`):**
   - Evaluates 5 model families (`Logistic regression`, `Decision tree`, `Random forest`, `XGBoost`, `LightGBM`) across **Feature Set A** (15 features) and **Feature Set B** (25 features).
   - Tunes the **top 3** baseline candidates by validation Average Precision (AP) using 3-fold `StratifiedKFold` `GridSearchCV` strictly inside the training split.
4. **Calibration & Threshold Selection (`src/train.py`, `src/evaluation.py`):**
   - Compares 3-fold training-fold sigmoid calibration (`CalibratedClassifierCV`) against raw probabilities using **validation Brier score** (`0.1205` raw vs `0.1219` sigmoid → uncalibrated model retained).
   - Selects the default operating threshold on **validation data** maximizing overall accuracy (`T = 0.59`, beating the `80.40%` majority-class baseline; `--threshold-strategy f1` is also supported).
5. **Final Test Evaluation & Interpretability:**
   - Evaluates once on the 14,963-row holdout test partition after all model, calibration, and threshold decisions are locked.
   - Computes global raw-feature permutation importance on validation data (`n_repeats=5`).

---

## Model Performance

All metrics below are taken directly from [models/model_metadata.json](models/model_metadata.json), [reports/MODEL_CARD.md](reports/MODEL_CARD.md), and [reports/runs/20261208T085147514985Z/model_comparison.csv](reports/runs/20261208T085147514985Z/model_comparison.csv) (run `20261208T085147514985Z`).

### Champion Model: Validation vs. Holdout Test (`XGBoost`, Feature Set B, `T = 0.59`)

| Metric | Validation (`n = 14,962`) | Holdout Test (`n = 14,963`) |
|---|---|---|
| **Accuracy** | 83.80% | **84.05%** (`84.29%` at `T = 0.50`) |
| **Precision** | 70.96% | **74.20%** |
| **Recall** | 29.33% | **28.55%** |
| **F1 Score** | 0.4151 | **0.4123** |
| **ROC-AUC** | 0.8033 | **0.7943** |
| **Average Precision (AP)** | 0.5558 | **0.5670** |
| **Brier Score** | 0.1205 | **0.1198** |

- **Best CV Parameters:** `max_depth=3`, `reg_lambda=5.0` (3-fold training CV AP: `0.5541`).
- **Alternative Threshold Policy (Validation-Derived):** At the F1-optimal cutoff (`T = 0.2414`), test recall increases to **60.37%** (`F1 = 0.5305`).

### Baseline Model Comparison (Validation Set at `T = 0.50`, Before Tuning)

| Model | Feature Set | Val AP | Val ROC-AUC | Val Accuracy | Train–Val AP Gap |
|---|---|---|---|---|---|
| Logistic regression | A | 0.5547 | 0.8040 | 83.67% | 0.0017 |
| **XGBoost** | **B** | **0.5546** | **0.8026** | **83.79%** | **0.0345** |
| Logistic regression | B | 0.5543 | 0.8035 | 83.66% | 0.0022 |
| XGBoost | A | 0.5536 | 0.8025 | 83.76% | 0.0305 |
| LightGBM | B | 0.5534 | 0.8020 | 83.74% | 0.0466 |
| LightGBM | A | 0.5530 | 0.8021 | 83.78% | 0.0420 |
| Random forest | A | 0.5382 | 0.8000 | 78.83% | 0.0854 |
| Random forest | B | 0.5358 | 0.7994 | 78.87% | 0.0976 |
| Decision tree | B | 0.5155 | 0.7974 | 78.44% | 0.0133 |
| Decision tree | A | 0.5145 | 0.7939 | 78.42% | 0.0154 |

After tuning the top 3 baseline candidates (`Logistic regression / A`, `XGBoost / B`, `Logistic regression / B`), tuned **XGBoost / B** achieved the highest validation AP (`0.5558` vs. `0.5547` for tuned `Logistic regression / A`).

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

### Batch CLI Scoring

```powershell
.\.venv\Scripts\python.exe -m src.predict examples/sample_customers.csv --output reports/sample_predictions.csv
```

Optional flags: `--threshold 0.24` and `--model path/to/creditguard_model.joblib`.

### Input Contract Notes

- Expects 31 raw features (`src/preprocessing.py` and `examples/sample_customers.csv`).
- Ratios use decimals (`0.45` = 45%). In batch CSV scoring, `credit_utilization` above 100% is permitted (training range `0.01`–`3.96`; out-of-range inputs are counted in `outside_training_range`). In the individual assessment UI, auto-calculated utilization is capped at a `200%` (`2.0`) guardrail.
- `delay_m1`..`delay_m6` must be non-negative whole numbers (`0` = no delay).
- Supported `employment_type` values: `Salaried`, `Self-employed`, `Contract`, `Business owner`, `Unemployed`.

### Retraining (Requires Local Dataset Splits)

If `data/processed/splits/{train,validation,test}_raw.csv` are present locally:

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
│   └── app.py                      # 4-page Streamlit risk analytics dashboard (V1 production model)
├── configs/
│   └── synthetic_scenarios.json    # V2 borrower profiles, risk weights & noise config
├── src/
│   ├── preprocessing.py            # Input validation, FeatureEngineer, sklearn Pipeline
│   ├── train.py                    # V1 10-model benchmark, top-3 CV tuning, calibration, evaluation
│   ├── evaluation.py               # Metrics, threshold selection, PSI distribution shift
│   ├── predict.py                  # Artifact loading, single/batch scoring, safe_csv, SQLite log
│   ├── data_gen.py                 # V2 deterministic synthetic dataset generator
│   ├── data_validate.py            # Synthetic data quality & split integrity validator
│   ├── split_data.py               # V2 reproducible stratified 70/15/15 splitter
│   ├── experiment_v2.py            # V2 isolated experimental training & holdout evaluation
│   └── audit_v2.py                 # V2 explainability (SHAP/permutation) & subgroup fairness audit
├── tests/
│   ├── test_pipeline.py            # 17 unit tests (features, validation, leakage, CSV, logging)
│   ├── test_app.py                 # 6 Streamlit UI tests (pages, all 4 presets, batch flow)
│   └── test_data_pipeline.py       # 27 tests (validator, generator, splitter, V2 experiment & audit)
├── models/
│   ├── creditguard_model.joblib    # Serialized V1 production XGBoost pipeline + metadata
│   └── model_metadata.json         # V1 production metrics, thresholds, feature importance, versions
├── experiments/
│   └── creditguard_v2/             # Isolated V2 experimental runs & fairness/SHAP audit reports
├── reports/
│   ├── MODEL_CARD.md               # V1 production model card and policy guidance
│   ├── data_quality_report.md      # Baseline V1 synthetic dataset quality audit
│   ├── latest_run.json             # Latest V1 training run identifier
│   ├── model_reports/              # Notebook EDA and experiment summary CSVs
│   └── runs/<run_id>/              # Versioned V1 CV results, model comparison, and metrics JSON
├── notebooks/                      # 01–05 data cleaning, EDA, feature & model notebooks
├── docs/
│   ├── ARCHITECTURE.md             # Detailed Mermaid architecture & component guide
│   ├── V2_PIPELINE.md              # 8-stage experimental V2 synthetic data & audit workflow
│   └── *.pdf                       # Project reference documents
├── examples/
│   └── sample_customers.csv        # 10-row sample CSV template for batch scoring
├── .streamlit/config.toml          # Streamlit theme & upload limits
├── requirements-runtime.txt        # Pinned runtime & training dependencies
├── requirements-dev.txt            # Runtime + pytest
├── requirements.txt                # Full notebook dependencies
├── pytest.ini                      # Pytest configuration
└── run.ps1                         # Windows setup & launch script
```

### Tracked vs. Ignored Files

- **Committed to Git:** Source code (`src/`, `app/`, `tests/`), `configs/synthetic_scenarios.json`, notebooks, docs (`docs/ARCHITECTURE.md`, `docs/V2_PIPELINE.md`), sample CSV, dependency files, V1 production `models/creditguard_model.joblib` + `models/model_metadata.json`, lightweight `data/generated/creditguard_v2` manifests, `reports/` summaries, and V2 experimental reports/plots under `experiments/creditguard_v2/` (V2 remains experimental and is not deployed).
- **Intentionally Gitignored (`.gitignore`):** Large raw/processed/generated datasets (`data/raw/*.csv`, `data/processed/**`, `data/generated/**/*.csv`, `data/generated/creditguard_v2_sample_1k/`, `data/generated/creditguard_v2_noisy/`), old/experimental `.joblib` checkpoints (`models/*.joblib` except `creditguard_model.joblib`, `reports/runs/**/*.joblib`, `experiments/**/*.joblib`), virtual environments (`.venv/`), caches (`__pycache__/`, `.pytest_cache/`), temporary test outputs (`reports/tmp_test/`), and local runtime logs (`reports/prediction_events.sqlite3*`, `reports/sample_predictions.csv`).
- **Intentionally Gitignored (`.gitignore`):** Large raw/processed datasets (`data/**/*.csv`, `data/**/*.npz`), old/large notebook experiment checkpoints (`models/*.joblib` except `creditguard_model.joblib`), virtual environments (`.venv/`), caches (`__pycache__/`, `.pytest_cache/`), temporary test outputs (`reports/tmp_test/`), and local runtime logs (`reports/prediction_events.sqlite3*`, `reports/sample_predictions.csv`).

---

## Limitations & Responsible Use

- **LLM-Generated Synthetic Data:** All training, validation, and test records are synthetic. Performance on this dataset does **not** establish accuracy, calibration, or generalizability on real borrowers.
- **Single-Feature Dominance:** In this synthetic dataset, `missed_payment_count_12m` alone accounts for most of the predictive signal (~0.784 single-feature ROC-AUC vs. ~0.794 for the full model).
- **No Pristine External Holdout:** Earlier notebooks performed whole-dataset EDA prior to feature set design, so the test split is not an untouched external holdout.
- **No Fairness, Temporal, or Cost Validation:** Disparate impact across protected groups, out-of-time drift, and asymmetric financial loss matrices have not been evaluated.
- **Academic Demonstration Only:** Dashboard outputs are risk-scoring estimates and review flags, **not** automated credit approval or rejection decisions.

---

## Future Improvements

- Validate on real-world, temporally split credit-bureau data with an untouched out-of-time holdout.
- Replace accuracy-based cutoff selection with cost-sensitive threshold optimization tied to expected default loss vs. review cost.
- Conduct formal fairness and bias audits across demographic attributes before any production use.
- Add per-customer local explainability (e.g., SHAP) and a REST inference service if integrating with external banking systems.
