# CreditGuard AI — System Architecture

This document describes the implemented architecture of CreditGuard AI across training, serialization, inference, and the Streamlit dashboard.

## End-to-End Architecture Diagram

```mermaid
flowchart TD
    subgraph Offline["Offline Training & Evaluation (Local Splits Required)"]
        SPLITS["data/processed/splits/\ntrain_raw.csv | validation_raw.csv | test_raw.csv"]
        READ["src/train.py :: read_splits()\nCheck labels, unique customer_id, no split overlap"]
        CAND["10 Candidate Pipelines\n5 Families x Feature Sets A (15) & B (25)"]
        TUNE["Top-3 StratifiedKFold GridSearchCV\n(3-fold, training data only, scoring=AP)"]
        CAL["Validation Selection\nSigmoid Calibration Check (Brier) & Threshold Cutoff"]
        EVAL["Holdout Test Evaluation &\nValidation Permutation Importance (n_repeats=5)"]
        ARTIFACT["models/creditguard_model.joblib\n(Pipeline + Metadata)"]
        REPORTS["models/model_metadata.json\nreports/MODEL_CARD.md\nreports/runs/<run_id>/"]

        SPLITS --> READ --> CAND --> TUNE --> CAL --> EVAL
        EVAL --> ARTIFACT
        EVAL --> REPORTS
    end

    subgraph Pipeline["Serialized sklearn Pipeline"]
        VAL["src/preprocessing.py :: validate_inputs()\n31 raw features, types, counts, non-negative check"]
        FE["FeatureEngineer (Stateless)\nRecomputes 11 derived ratios & delay stats"]
        CT["ColumnTransformer\nNumeric: Median Imputer + Missing Indicator (+Scaler for LR)\nCategory: Mode Imputer + OneHotEncoder"]
        CLF["Champion Classifier\nXGBClassifier (Feature Set B, T=0.59)"]

        VAL --> FE --> CT --> CLF
    end

    subgraph Runtime["Runtime Scoring & Dashboard"]
        UI["app/app.py (Streamlit Dashboard)\nOverview | Assess customer | Batch scoring | Model evidence"]
        CLI["src/predict.py CLI\nBatch CSV scoring"]
        SCORE["src/predict.py :: score()\nload_artifact(), predict_proba(), range checks"]
        EXPORT["safe_csv() Export\nSpreadsheet formula-injection escaping"]
        LOG["Aggregate-Only Monitoring\nreports/prediction_events.sqlite3 & PSI (batches >= 100)"]

        ARTIFACT --> SCORE
        UI --> SCORE
        CLI --> SCORE
        SCORE --> Pipeline
        SCORE --> EXPORT
        SCORE --> LOG
    end
```

---

## Component Breakdown

### 1. Data & Notebooks (`notebooks/01`–`05`)
- **Input:** `data/raw/creditguard_synthetic_credit_risk_100k.csv` (100,000 synthetic LLM-generated borrower records; gitignored due to size).
- **Cleaning & Splits:** Duplicate removal (250 rows removed → 99,750 records), exploratory analysis, feature engineering, and 70/15/15 splitting into `train_raw.csv` (69,825), `validation_raw.csv` (14,962), and `test_raw.csv` (14,963).

### 2. Preprocessing & Feature Contract (`src/preprocessing.py`)
- **`validate_inputs()`:** Enforces the 31-feature raw input schema (`RAW_FEATURES`), rejects duplicate headers, infinity, negative values, fractional counts (`COUNT_FEATURES`), and unknown `employment_type` values, while allowing explicit blank cells for training-fitted imputation.
- **`FeatureEngineer`:** Stateless scikit-learn transformer that recomputes 11 derived features (`delayed_months`, `average_repayment_delay`, `maximum_repayment_delay`, `repayment_delay_std`, `payment_coverage_ratio`, `payment_to_income_ratio`, `payment_std`, `bill_std`, `payment_coefficient_variation`, `outstanding_to_income_ratio`, `credit_inquiry_intensity`) directly from raw inputs, preventing callers from injecting pre-computed ratios.
- **`build_pipeline()`:** Combines `FeatureEngineer`, `ColumnTransformer` (median imputation with missingness indicators, `StandardScaler` for Logistic Regression, mode imputation + `OneHotEncoder(handle_unknown="ignore")` for `employment_type`), and the classifier.

### 3. Training, Tuning & Evaluation (`src/train.py`, `src/evaluation.py`)
- **Model Comparison:** Trains 10 pipelines across 5 algorithm families (`Logistic regression`, `Decision tree`, `Random forest`, `XGBoost`, `LightGBM`) and 2 feature subsets (`A`: 15 features, `B`: 25 features).
- **Cross-Validation:** Tunes the top 3 baseline candidates using 3-fold `StratifiedKFold` `GridSearchCV` (`scoring="average_precision"`) strictly on the training split.
- **Calibration & Thresholding:** Evaluates sigmoid calibration (`CalibratedClassifierCV`) against the uncalibrated model using validation Brier score, then selects the operating probability threshold on validation data (`accuracy` strategy by default; `f1` optional).
- **Evaluation & Packaging:** Evaluates once on the test split, computes validation permutation importance (`n_repeats=5`), and atomically writes `models/creditguard_model.joblib`, `models/model_metadata.json`, `reports/MODEL_CARD.md`, `reports/latest_run.json`, and a timestamped folder under `reports/runs/<run_id>/`.

### 4. Scoring, CLI & Aggregate Monitoring (`src/predict.py`)
- **`load_artifact()` / `score()`:** Loads the serialized pipeline and metadata, validates incoming records, runs `predict_proba`, counts missing values and out-of-training-range features, and applies the threshold flag.
- **`safe_csv()`:** Escapes leading spreadsheet formula characters (`=`, `+`, `-`, `@`, `\t`, `\r`) on string columns before CSV export.
- **`log_summary()` / `probability_shift()`:** Writes aggregate-only operational summaries (row counts, mean probability, flagged counts, latency, and Population Stability Index for batches of 100+ rows) to `reports/prediction_events.sqlite3` without storing customer IDs, raw inputs, or individual scores.

### 5. Interactive Dashboard (`app/app.py`)
- **Overview:** Displays test-set KPIs, top permutation-importance drivers, and portfolio baseline stats.
- **Assess customer:** Provides 4 quick-load presets, 6 core inputs with auto-computed credit utilization (including a 200% UI guardrail cap), an expandable 6-month override table, and CSV export.
- **Batch scoring:** Supports UTF-8 CSV uploads up to 10 MB / 10,000 rows, adjustable decision threshold, and downloadable scored results.
- **Model evidence:** Displays the holdout test confusion matrix, quantile calibration curve, validation threshold trade-off curves, and model specifications.
