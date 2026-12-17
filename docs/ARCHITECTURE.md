# CreditGuard AI — System Architecture

This document describes the unified architecture of CreditGuard AI across synthetic data generation, validation, training, serialization, auditing, and the Streamlit dashboard.

## End-to-End Architecture Diagram

```mermaid
flowchart TD
    subgraph Data["Synthetic Data & Validation Pipeline"]
        CFG["configs/synthetic_scenarios.json\n4 Profiles & Multi-Factor Risk Weights"]
        GEN["src/data_gen.py\nDeterministic Generator (seed=42, 100K rows)"]
        VALD["src/data_validate.py\nSchema, Consistency & Dominance Validator"]
        SPLIT["src/split_data.py\nStratified 70/15/15 Splits + Manifest"]
        CFG --> GEN --> VALD --> SPLIT
    end

    subgraph Training["Canonical Training & Auditing"]
        TR["src/train.py\n10 Candidates, Top-3 Stratified CV, Sigmoid Calibration,\nValidation Threshold (T=0.3185), One-Time Test Eval"]
        AUD["src/audit.py\nPermutation Importance, SHAP & Subgroup Fairness (95% Wilson CIs)"]
        ARTIFACT["models/creditguard_model.joblib\n(CalibratedClassifierCV + LogisticRegression Set A)"]
        META["models/model_metadata.json\nreports/MODEL_CARD.md\nreports/audit/"]
        SPLIT --> TR
        TR --> ARTIFACT
        TR --> META
        ARTIFACT --> AUD --> META
    end

    subgraph Pipeline["Serialized sklearn Pipeline"]
        VAL["src/preprocessing.py :: validate_inputs()\n31 raw features, types, counts, non-negative check"]
        FE["FeatureEngineer (Stateless)\nRecomputes 11 derived ratios & delay stats"]
        CT["ColumnTransformer\nNumeric: Median Imputer + Indicator + StandardScaler\nCategory: Mode Imputer + OneHotEncoder"]
        CLF["Calibrated LogisticRegression\n(Feature Set A, T=0.3185)"]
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

1. **Data Generation, Validation & Splitting (`src/data_gen.py`, `src/data_validate.py`, `src/split_data.py`):** Generates 100,000 reproducible 42-column synthetic borrower records, validates schema/consistency/dominance, and produces stratified `70,000 / 15,000 / 15,000` splits with SHA-256 manifests.
2. **Preprocessing & Feature Contract (`src/preprocessing.py`):** Enforces the 31-feature raw input schema (`RAW_FEATURES`), recomputes 11 derived features inside stateless `FeatureEngineer`, and applies `ColumnTransformer` preprocessing inside the serialized `Pipeline`.
3. **Training & Evaluation (`src/train.py`, `src/evaluation.py`):** Compares 10 baseline pipelines, tunes the top 3 via 3-fold `StratifiedKFold` `GridSearchCV`, compares sigmoid calibration on validation Brier score, locks the operating threshold on validation (`T = 0.3185` via `max_recall_at_prec_50`, updated from initial F1 `0.2626`), and evaluates once on the holdout test split (`Accuracy`, `Precision`, `Recall`, `F1`, `MCC`, `ROC-AUC`, `AP`, `Brier`, `Log Loss`).
4. **Explainability & Fairness Audit (`src/audit.py`):** Computes validation permutation importance, end-to-end `shap.PermutationExplainer` values, and subgroup fairness metrics with 95% Wilson confidence intervals (`reports/audit/`).
5. **Scoring, CLI & Dashboard (`src/predict.py`, `app/app.py`):** Serves single-customer and batch CSV scoring with `safe_csv()` formula escaping and aggregate-only SQLite/PSI logging.
