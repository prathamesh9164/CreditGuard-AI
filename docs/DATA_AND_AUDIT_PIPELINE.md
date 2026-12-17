# CreditGuard AI — Synthetic Data, Training, and Audit Pipeline

> [!NOTE]
> **Synthetic Data Disclosure:** CreditGuard AI is trained and audited on 100% LLM-pipeline-generated synthetic borrower data (`data/generated/creditguard_v2/`). Reported metrics and subgroup audits do **not** establish real-world credit-risk validity or regulatory fairness.

---

## End-to-End Reproducible Workflow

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
.\.venv\Scripts\python.exe -m src.data_validate --input data/generated/creditguard_v2/creditguard_v2.csv --splits-dir data/generated/creditguard_v2/splits --output-dir reports
```

### 3. Stratified Splitting (`src/split_data.py`)
- Performs a reproducible two-stage stratified 70 / 15 / 15 split (`70,000` train / `15,000` validation / `15,000` test), verifies zero `customer_id` overlap, and writes `split_manifest.json` with partition SHA-256 hashes.

```powershell
.\.venv\Scripts\python.exe -m src.split_data --input data/generated/creditguard_v2/creditguard_v2.csv --output-dir data/generated/creditguard_v2/splits --seed 42
```

### 4–6. Training, CV Selection & Holdout Test Evaluation (`src/train.py`)
- Trains 10 candidate pipelines (5 families × Feature Sets `A` and `B`) on `train_raw.csv`, tunes the top 3 via 3-fold `StratifiedKFold` `GridSearchCV` (`scoring="average_precision"`), checks 3-fold sigmoid calibration on `validation_raw.csv` Brier score, locks the validation operating threshold (`T = 0.3185` via `max_recall_at_prec_50`, updated from initial F1 `0.2626`), and loads/evaluates `test_raw.csv` **once** after all selections are locked.

```powershell
.\.venv\Scripts\python.exe -m src.train
```

### 7–8. Explainability & Subgroup Fairness Audit (`src/audit.py`)
- Computes validation permutation importance (`n_repeats=5`), end-to-end `shap.PermutationExplainer` values, and subgroup fairness metrics with **95% Wilson score confidence intervals** (`MIN_GROUP_SIZE = 100`, fixed `T = 0.2626`) across `age_band`, `gender`, `employment_type`, `education`, `marital_status`, and `region`.
- Saves reports and plots under `reports/audit/`.

```powershell
.\.venv\Scripts\python.exe -m src.audit
```
