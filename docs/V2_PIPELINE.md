# CreditGuard V2 — Experimental Synthetic Data & Audit Pipeline

> [!NOTE]
> **Experimental & Synthetic Disclosure:** The V2 pipeline is an **isolated experimental workflow** built on 100% LLM-pipeline-generated synthetic data (`creditguard_v2`). It does **not** replace the production model (`models/creditguard_model.joblib`) and does **not** establish real-world credit-risk validity or regulatory fairness.

---

## 8-Stage Reproducible Workflow

### 1. Deterministic Synthetic Generation (`src/data_gen.py`)
- Uses `numpy.random.default_rng(seed)` and [configs/synthetic_scenarios.json](../configs/synthetic_scenarios.json) (4 borrower profiles: `prime`, `near_prime`, `subprime`, `stressed_revolver`).
- Target `default_next_month` is sampled from a multi-factor logistic risk model (~20% prevalence), preventing single-feature dominance.
- `gender`, `education`, `marital_status`, and `region` are sampled independently of risk profiles (verified via chi-squared tests, `p > 0.22`). `age` and `employment_type` are intentionally profile-coupled.

```powershell
.\.venv\Scripts\python.exe -m src.data_gen --rows 100000 --seed 42 --output-dir data/generated/creditguard_v2
```

### 2. Data Quality Validation (`src/data_validate.py`)
- Verifies 42-column schema, target validity, duplicates, numeric bounds, logical consistency, and single-feature ROC-AUC (`< 0.75`).

```powershell
.\.venv\Scripts\python.exe -m src.data_validate --input data/generated/creditguard_v2/creditguard_v2.csv --splits-dir data/generated/creditguard_v2/splits --output-dir data/generated/creditguard_v2/reports
```

### 3. Versioned Stratified Splitting (`src/split_data.py`)
- Performs a reproducible two-stage stratified 70 / 15 / 15 split (`70,000` train / `15,000` validation / `15,000` test), verifies zero `customer_id` overlap, and writes `split_manifest.json` with partition SHA-256 hashes.

```powershell
.\.venv\Scripts\python.exe -m src.split_data --input data/generated/creditguard_v2/creditguard_v2.csv --output-dir data/generated/creditguard_v2/splits --seed 42
```

### 4–6. Isolated Training, CV Selection & One-Time Test Evaluation (`src/experiment_v2.py`)
- Trains 10 candidate pipelines (5 families × Feature Sets `A` and `B`) on `train_raw.csv`, tunes the top 3 via 3-fold `StratifiedKFold` `GridSearchCV` (`scoring="average_precision"`), checks 3-fold sigmoid calibration on `validation_raw.csv` Brier score, selects the F1-optimal threshold on validation (`T = 0.2626`), and evaluates **once** on `test_raw.csv`.
- Saves all artifacts under `experiments/creditguard_v2/<run_id>/`.

```powershell
.\.venv\Scripts\python.exe -m src.experiment_v2
```

### 7–8. Explainability & Subgroup Fairness Audit (`src/audit_v2.py`)
- Computes validation permutation importance (`n_repeats=5`), end-to-end `shap.PermutationExplainer` values, and subgroup fairness metrics with **95% Wilson score confidence intervals** (`MIN_GROUP_SIZE = 100`, fixed `T = 0.2626`) across `age_band`, `gender`, `employment_type`, `education`, `marital_status`, and `region`.
- Saves reports and plots under `experiments/creditguard_v2/audit/`.

```powershell
.\.venv\Scripts\python.exe -m src.audit_v2
```
