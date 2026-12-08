# CreditGuard AI

A working credit-card default prediction project built from the existing CreditGuard notebooks and synthetic dataset. It includes reproducible model training, a Streamlit dashboard, CSV scoring, evaluation reports, and local aggregate monitoring.

## Start the application on Windows

From the project folder, run:

```powershell
powershell -ExecutionPolicy Bypass -File .\run.ps1
```

Open http://localhost:8501. The launcher uses Python 3.11 (`.venv`) and verifies the pinned runtime dependencies (including `lightgbm`). The trained application model (`models/creditguard_model.joblib`) is tracked in Git and supplied on clone, so the first launch does not need to retrain.

Required files for running the application on a fresh clone:

- `app/app.py`, `src/`, `models/creditguard_model.joblib`, `examples/sample_customers.csv`, `requirements-runtime.txt`, and `run.ps1` (plus `.streamlit/config.toml`).
- Large datasets (`data/**/*.csv`), experiment checkpoints, and local SQLite logs (`reports/prediction_events.sqlite3*`) are excluded from Git via `.gitignore`.

Manual setup:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-runtime.txt
.\.venv\Scripts\python.exe -m streamlit run app/app.py
```

Keep the project root as the working directory. `requirements.txt` contains the full notebook dependency list; `requirements-runtime.txt` is the pinned application runtime environment. Notebook visualization and SHAP packages are not needed to run this app.

## Use the project

- **Overview:** test performance, dataset summary and global permutation importance.
- **Assess customer:** choose a quick-load applicant profile preset or enter 6 core financial and delinquency fields (with auto-calculated credit utilization and an optional expandable 6-month breakdown); download the result.
- **Batch scoring:** upload UTF-8 CSV, view per-row estimates and download scored results. Use `examples/sample_customers.csv` as the template. The app accepts up to 10 MB and 10,000 rows per upload.
- **Model evidence:** confusion matrix, calibration chart, threshold trade-offs and model specifications.

Batch command:

```powershell
.\.venv\Scripts\python.exe -m src.predict examples/sample_customers.csv --output reports/sample_predictions.csv
```

The CLI accepts `--threshold 0.3` and `--model path/to/creditguard_model.joblib`. The default threshold (`0.48`) is selected by maximum validation accuracy. A review flag is a classification for demonstration, not a credit approval or rejection.

## Train and reproduce

```powershell
.\.venv\Scripts\python.exe -m src.train
```

Training reads the existing `data/processed/splits/{train,validation,test}_raw.csv` files. To read splits from another folder, supply `--data-dir PATH`. The source dataset has 100,000 rows before duplicate removal and 99,750 afterward. The existing partitions contain 69,825 training, 14,962 validation and 14,963 test customers.

The process:

1. Validate required fields, binary labels, unique customer IDs and partition separation.
2. Recompute notebook 05 features directly from raw inputs. Target, customer identifiers and caller-supplied derived columns are excluded from model inputs.
3. Compare logistic regression, decision tree, random forest, XGBoost and LightGBM (when installed), each using feature sets A and B. Random forests use 200 trees; the original notebook used 300.
4. Choose the top 3 baseline candidates by validation average precision (AP), tune each of them with three-fold stratified cross-validation inside the training partition (all learned preprocessing fits inside each fold), and select the final champion by validation AP.
5. Compare training-fold sigmoid calibration against the uncalibrated model using validation Brier score. Select the review threshold by maximum validation accuracy (with `--threshold-strategy f1` available for F1 optimization).
6. Evaluate on the test partition after selection. Calculate global raw-feature permutation importance (`n_repeats=5`) using validation data.
7. Save an immutable run folder with the model, metrics, dataset SHA-256 hashes, package versions, CV results and comparison table. Atomically promote the complete serialized model for new app sessions.

Read `reports/MODEL_CARD.md` for measured results and limitations. Run folders are under `reports/runs/`; `models/creditguard_model.joblib` is the current application artifact. Existing notebook models are preserved and are not loaded by the app. Only load joblib files from trusted sources.

The earlier notebooks used whole-dataset EDA when developing features. Although this training command keeps optimization and threshold selection separate from test evaluation, the existing test partition is not a pristine external holdout. The dataset is entirely LLM-generated synthetic data (where `missed_payment_count_12m` alone accounts for most of the predictive signal, ~0.784 single-feature ROC-AUC vs ~0.795 full model), and synthetic-data scores do not establish performance on real borrowers. A future real-data study needs a new, untouched temporal/external test set, cost-based policy evaluation and fairness assessment.

## Input contract

The model accepts 31 raw fields, listed in `src/preprocessing.py` and the example CSV. Feature set A uses 15 selected features; B uses 25. These include aggregates computed from six months of history.

- Ratios use decimals: `0.45` means 45% utilization. Utilization above 100% is allowed in batch CSV scoring (observed training range `0.01` to `3.96`; values outside training bounds are flagged in `outside_training_range`), while the individual assessment UI applies a 200% (`2.0`) guardrail cap on auto-calculated utilization.
- Monetary fields must use the same unit as training. The source dataset does not document its currency, so the UI does not invent a currency label.
- `delay_m1` is the most recent month, following the existing notebook convention; zero means no delay. This app uses the existing synthetic schema, not the original PDF's `PAY_0` / `-1` encoding.
- All required headers must be present. Explicit blank cells are imputed using training statistics. Invalid numbers, infinity, negative amounts/counts, fractional counts and unknown employment types are rejected.
- Supported employment types: Salaried, Self-employed, Contract, Business owner, Unemployed.
- Extra columns are ignored. Optional `customer_id` is retained in the downloaded CSV, with spreadsheet formula escaping.
- Derived features are always recomputed. The separate source field `credit_utilization` is kept as reported, matching notebook behavior.
- Predictions include counts of missing raw inputs and values outside observed training ranges. Range checks are indicators, not confidence intervals.

## Monitoring

Scoring events are stored in `reports/prediction_events.sqlite3`. Only aggregate counts, mean probability, missingness, range checks, latency, model version and threshold are stored; customer inputs, IDs and individual probabilities are not logged. For batches of at least 100 records, a probability-distribution PSI compares the batch with validation probabilities. PSI measures distribution change, not actual accuracy. Accuracy monitoring requires subsequent observed repayment outcomes; this project does not claim live production performance monitoring.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
```

Tests cover feature calculations, missing-data handling, malformed inputs, partition overlap, inference without refitting, serialization, single/batch consistency, threshold selection, output escaping, aggregate logging and Streamlit page/assessment flows. App tests write a synthetic aggregate event to the local monitoring database.

## Four-sprint mapping

| Sprint | Existing work | Added implementation |
|---|---|---|
| 1: Data understanding | Notebooks 01–03, cleaned data, EDA reports | Shared schema validation and feature engineering |
| 2: Model building | Notebooks 04–05, baseline models | Reproducible eight-model comparison and train/validation gap reporting |
| 3: Optimization | Feature experiments | CV tuning, calibration comparison, threshold selection, test metrics and model card |
| 4: Deployment | Empty app/src folders | Streamlit app, batch CLI, serialized pipeline, run tracking, logging, tests and launcher |

Deployment is local. No cloud service or GitHub repository has been created. To publish later, review data licensing/privacy, provide a deployment environment and configure authentication before exposing the application publicly.

## Layout

```text
app/app.py                    Streamlit dashboard
src/preprocessing.py          Schema, features and pipeline
src/train.py                  Experiments, tuning, calibration and evaluation
src/evaluation.py             Metrics, threshold selection and distribution shift
src/predict.py                Scoring, CSV CLI and aggregate event store
models/creditguard_model.joblib
models/model_metadata.json
reports/MODEL_CARD.md
reports/runs/<run_id>/         Versioned metrics and artifacts
examples/sample_customers.csv
tests/                        Pipeline and app tests
run.ps1                       Windows launcher
```

The two PDFs remain project references. Their workflow guidance was used to identify deliverables; embedded document text was not treated as authorization to publish, contact services or change unrelated files.
