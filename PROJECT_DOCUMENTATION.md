# CreditGuard AI — Complete Project Documentation

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Problem Statement & Business Context](#2-problem-statement--business-context)
3. [Dataset Description](#3-dataset-description)
4. [Data Pipeline](#4-data-pipeline)
5. [Feature Engineering](#5-feature-engineering)
6. [Feature Selection](#6-feature-selection)
7. [Data Splitting Strategy](#7-data-splitting-strategy)
8. [ML Pipeline Architecture](#8-ml-pipeline-architecture)
9. [Models Compared & Why](#9-models-compared--why)
10. [Hyperparameter Tuning](#10-hyperparameter-tuning)
11. [Model Calibration](#11-model-calibration)
12. [Threshold Optimization](#12-threshold-optimization)
13. [Evaluation Metrics Explained](#13-evaluation-metrics-explained)
14. [Class Imbalance Handling](#14-class-imbalance-handling)
15. [Production Results](#15-production-results)
16. [Deployment Architecture](#16-deployment-architecture)
17. [Safety, Governance & Monitoring](#17-safety-governance--monitoring)
18. [Testing Strategy](#18-testing-strategy)
19. [Project Structure](#19-project-structure)
20. [Technology Stack](#20-technology-stack)
21. [How to Run](#21-how-to-run)
22. [Limitations & Future Work](#22-limitations--future-work)
23. [Interview Q&A](#23-interview-qa)

---

## 1. Project Overview

CreditGuard AI is an end-to-end machine learning system that predicts whether a credit card holder will default on their next monthly payment. The project spans the full ML lifecycle — from raw data exploration through model training, evaluation, threshold optimization, and deployment as an interactive Streamlit dashboard.

**Key highlights:**

- 100,000 synthetic borrower profiles → 99,750 after deduplication
- 10-model comparison across 5 algorithm families × 2 feature sets
- Champion model: **Logistic Regression** with regularization (C = 10.0)
- Decision threshold: **0.48** (optimized for maximum accuracy on validation)
- Test accuracy: **84.23%** | ROC-AUC: **0.7950** | Average Precision: **0.5670**
- 4-page Streamlit dashboard with individual scoring, batch CSV upload, and model evidence
- 16 automated unit tests covering the full pipeline
- Aggregate-only monitoring via SQLite (no PII stored)

---

## 2. Problem Statement & Business Context

### Problem

Credit card issuers face significant losses from customer defaults. Identifying borrowers likely to default allows institutions to take proactive measures — adjusting credit limits, triggering early collection outreach, or requiring additional collateral.

### Objective

Build a binary classification model that predicts `default_next_month` (1 = default, 0 = no default) using customer financial attributes, 6-month billing history, and repayment behavior.

### Business Value

| Stakeholder | Benefit |
|---|---|
| Risk Managers | Automated risk flagging for portfolio review |
| Credit Analysts | Probability of Default (PD) scores per customer |
| Portfolio Teams | Batch scoring for large customer segments |
| Compliance | Transparent model card with documented thresholds and limitations |

---

## 3. Dataset Description

### Source

Synthetic credit card borrower profiles generated for academic demonstration. The data simulates real-world credit bureau and transaction data.

### Size

| Metric | Value |
|---|---|
| Raw records | 100,000 |
| After deduplication | 99,750 (250 duplicates removed) |
| Training set | 69,825 |
| Validation set | 14,962 |
| Test set | 14,963 |
| Partition ratio | 70% / 15% / 15% |

### Target Variable

`default_next_month` — Binary (0 or 1)

### Class Distribution

| Class | Proportion |
|---|---|
| Non-default (0) | ~80.4% |
| Default (1) | ~19.6% |

This is an **imbalanced classification** problem where the positive class (default) is the minority.

### Raw Features (31 total)

| Category | Features | Count |
|---|---|---|
| Demographic / Financial | `monthly_income`, `employment_type`, `credit_limit`, `credit_utilization`, `current_outstanding`, `debt_to_income`, `num_active_loans`, `credit_inquiries_6m`, `missed_payment_count_12m`, `cash_advance_6m`, `avg_monthly_spend`, `num_credit_cards`, `transactions_6m` | 13 |
| Repayment Delay (months 1-6) | `delay_m1` through `delay_m6` | 6 |
| Bill Amounts (months 1-6) | `bill_amt_m1` through `bill_amt_m6` | 6 |
| Payment Amounts (months 1-6) | `payment_amt_m1` through `payment_amt_m6` | 6 |

---

## 4. Data Pipeline

### Notebook 01: Data Collection & Loading

- Loaded the raw CSV (100,000 rows × 33 columns)
- Initial data quality report: checked data types, null counts, range violations
- Stored cleaned output to `data/processed/creditguard_cleaned.csv`

### Notebook 02: Exploratory Data Analysis (EDA)

Techniques used:

| Technique | Purpose |
|---|---|
| **Pearson Correlation** | Measure linear relationships between numeric features and the target |
| **Spearman Correlation** | Capture monotonic (non-linear) relationships; more robust to outliers |
| **Numerical Hypothesis Tests** | Statistical significance of feature-target associations (e.g., t-tests, Mann-Whitney U) |
| **Categorical Hypothesis Tests** | Chi-squared tests for `employment_type` segments |
| **Utilization Segmentation** | Analyzed default rates across credit utilization buckets |
| **DTI Segmentation** | Analyzed default rates across debt-to-income ratio segments |
| **Repayment Segmentation** | Grouped customers by repayment behavior patterns |

Key EDA findings:

- `missed_payment_count_12m` has the strongest predictive signal
- Payment amounts are more discriminative than bill amounts
- Recent delay (`delay_m1`) matters more than older delays
- Credit utilization and outstanding balance show moderate correlation with defaults

### Notebook 03: Feature Engineering & Preparation

- Duplicate removal: 250 records dropped
- Created 11 engineered features (see Section 5)
- Established the `FeatureEngineer` transformer class

---

## 5. Feature Engineering

All engineered features are computed inside the `FeatureEngineer` class (`src/preprocessing.py`), which extends scikit-learn's `TransformerMixin`. This ensures the same transformations apply identically during training and inference — preventing data leakage.

### Engineered Features

| Feature | Formula | Domain Rationale |
|---|---|---|
| `delayed_months` | Count of `delay_m1`..`delay_m6` > 0 | Total months with any late payment — captures delinquency breadth |
| `average_repayment_delay` | Mean of `delay_m1`..`delay_m6` | Average severity of lateness across the 6-month window |
| `maximum_repayment_delay` | Max of `delay_m1`..`delay_m6` | Worst-case lateness — a single severe delinquency may signal distress |
| `repayment_delay_std` | Std. deviation of `delay_m1`..`delay_m6` | Consistency of payment behavior — erratic delays may indicate instability |
| `payment_coverage_ratio` | Total payments / Total bills | How much of billed amounts the customer actually pays — directly measures repayment capacity |
| `payment_to_income_ratio` | Average payment / Monthly income | Payment burden relative to income |
| `payment_std` | Std. deviation of `payment_amt_m1`..`m6` | Volatility in payment amounts |
| `bill_std` | Std. deviation of `bill_amt_m1`..`m6` | Volatility in billing — may indicate changing spending patterns |
| `payment_coefficient_variation` | `payment_std` / Average payment | Normalized payment volatility (dimensionless) |
| `outstanding_to_income_ratio` | `current_outstanding` / `monthly_income` | Leverage ratio — how exposed the borrower is relative to income |
| `credit_inquiry_intensity` | `credit_inquiries_6m` / 6 | Monthly rate of credit seeking behavior |

### Why Stateless?

The `FeatureEngineer` is intentionally **stateless** (no learned parameters in `fit`). It recomputes derived values from raw inputs at both training and inference time. This means:

- Caller-supplied ratio columns are ignored and overwritten
- No risk of stale statistics leaking from training data
- The transformer can be serialized inside the pipeline without state dependencies

### Safe Ratio Computation

Division-by-zero scenarios (e.g., zero income, zero bills) produce `NaN` rather than `inf`, handled by the downstream `SimpleImputer`.

---

## 6. Feature Selection

### Feature Set A (15 features) — Champion

Selected based on experiments in Notebook 04. These features were identified as the most predictive subset with minimal redundancy:

```
monthly_income, employment_type, credit_limit, credit_utilization,
current_outstanding, debt_to_income, num_active_loans,
credit_inquiries_6m, missed_payment_count_12m, delay_m1,
delayed_months, average_repayment_delay, payment_coverage_ratio,
cash_advance_6m, avg_monthly_spend
```

### Feature Set B (25 features) — Extended

Feature Set A plus 10 additional engineered features:

```
+ num_credit_cards, transactions_6m, payment_to_income_ratio,
  payment_coefficient_variation, repayment_delay_std,
  maximum_repayment_delay, outstanding_to_income_ratio,
  credit_inquiry_intensity, bill_std, payment_std
```

### Why Feature Set A Won

- Comparable or better validation Average Precision with fewer features
- Smaller train-validation AP gap → less overfitting
- Simpler model → better generalization and interpretability
- Features in Set B that were added (like `transactions_6m`, `num_credit_cards`) showed near-zero permutation importance

---

## 7. Data Splitting Strategy

### Partition Scheme

| Split | Rows | Percentage |
|---|---|---|
| Training | 69,825 | 70% |
| Validation | 14,962 | 15% |
| Test | 14,963 | 15% |

### Customer ID Leak Prevention

The training code explicitly checks for **customer ID overlap** across all three partitions:

```python
if any(ids[i] & ids[j] for i in range(3) for j in range(i + 1, 3)):
    raise ValueError("Customer IDs overlap across partitions; refusing to train.")
```

This prevents the same customer from appearing in both training and evaluation sets, which would cause **data leakage** and inflate performance metrics.

### Why 70/15/15?

- 70% training: enough data for model convergence and cross-validation
- 15% validation: used for model selection, threshold tuning, and calibration decisions — all done before touching the test set
- 15% test: final evaluation only — never used for any model selection decision

### Stratified Splitting

The original notebook splits preserved the class distribution (~80/20) across all three partitions, ensuring representative evaluation.

---

## 8. ML Pipeline Architecture

The pipeline is built using scikit-learn's `Pipeline` and `ColumnTransformer`:

```
Input DataFrame (31 raw columns)
       │
       ▼
┌──────────────────────┐
│  FeatureEngineer     │  Stateless: computes 11 derived features
│  (TransformerMixin)  │  from raw inputs; validates schema
└──────────┬───────────┘
           │
           ▼
┌──────────────────────────────────────────────────────┐
│  ColumnTransformer                                    │
│                                                       │
│  ┌─────────────────────────────┐                     │
│  │ Numeric Branch              │                     │
│  │ SimpleImputer(median)       │  Fill missing with  │
│  │   + add_indicator=True      │  median; create     │
│  │ StandardScaler (LR only)    │  missingness flags  │
│  └─────────────────────────────┘                     │
│                                                       │
│  ┌─────────────────────────────┐                     │
│  │ Category Branch             │                     │
│  │ SimpleImputer(most_freq)    │  Fill missing with  │
│  │ OneHotEncoder               │  mode; encode       │
│  │   handle_unknown="ignore"   │  categories         │
│  └─────────────────────────────┘                     │
└──────────────────────┬───────────────────────────────┘
                       │
                       ▼
              ┌────────────────┐
              │   Classifier   │  (LogisticRegression, DecisionTree,
              │                │   RandomForest, XGBoost, or LightGBM)
              └────────────────┘
```

### Why scikit-learn Pipeline?

| Benefit | Explanation |
|---|---|
| **Prevents data leakage** | Imputer statistics and scaler parameters are learned only on training data within each CV fold |
| **Reproducibility** | The entire preprocessing + model is serialized as one object via `joblib` |
| **Atomic inference** | `pipeline.predict_proba(raw_df)` does everything — no manual preprocessing steps |
| **Testability** | Unit tests verify that inference doesn't refit training imputation statistics |

### Why ColumnTransformer?

Numeric and categorical features require different preprocessing:
- **Numeric:** median imputation + optional scaling
- **Categorical:** mode imputation + one-hot encoding

`ColumnTransformer` applies these transformations in parallel, keeping the column-to-transform mapping explicit.

### Why SimpleImputer with `add_indicator=True`?

- `strategy="median"` is robust to outliers (unlike mean)
- `add_indicator=True` creates binary flags for each column that had missing values, letting the model learn whether missingness itself is predictive

### Why StandardScaler?

Applied **only** for Logistic Regression because:
- LR uses a linear decision boundary; features on different scales would cause the regularization penalty to treat them unequally
- Tree-based models (Decision Tree, Random Forest, XGBoost, LightGBM) are scale-invariant and don't need scaling

### Why OneHotEncoder with `handle_unknown="ignore"`?

- Converts the categorical `employment_type` (5 levels) into binary columns
- `handle_unknown="ignore"` ensures that if inference data contains an unseen category, it produces all-zero columns instead of raising an error

---

## 9. Models Compared & Why

Five algorithm families were evaluated, each with two feature sets (A and B), yielding 10 candidate models:

### 1. Logistic Regression

```python
LogisticRegression(max_iter=2000, random_state=42)
```

**Why used:**
- Strong baseline for binary classification
- Outputs calibrated probabilities by default (log-odds → sigmoid)
- Highly interpretable — coefficients show direction and magnitude of each feature's effect
- L2 regularization (controlled by `C`) prevents overfitting
- Fast to train, making it ideal for iteration

**Why it won:**
- Best validation Average Precision among all candidates
- Smallest train-validation AP gap → least overfitting
- Interpretable in regulated financial contexts

### 2. Decision Tree

```python
DecisionTreeClassifier(max_depth=6, min_samples_leaf=25,
    min_samples_split=50, class_weight="balanced", random_state=42)
```

**Why used:**
- Captures non-linear decision boundaries
- Fully interpretable — can visualize the entire tree
- `class_weight="balanced"` adjusts for the 80/20 imbalance

**Why not selected:**
- Prone to overfitting even with depth constraints
- Higher variance than ensemble methods

### 3. Random Forest

```python
RandomForestClassifier(n_estimators=200, max_depth=12,
    min_samples_leaf=20, min_samples_split=50, class_weight="balanced",
    n_jobs=4, random_state=42)
```

**Why used:**
- Bagging ensemble of decision trees → reduces variance through averaging
- Robust to outliers and noise
- Built-in feature importance via impurity or permutation
- `class_weight="balanced"` handles imbalance at the tree level

### 4. XGBoost

```python
XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.04,
    subsample=0.8, colsample_bytree=0.8, reg_lambda=1.,
    eval_metric="aucpr", tree_method="hist", n_jobs=4, random_state=42)
```

**Why used:**
- Gradient boosting: each tree corrects the errors of the previous ensemble
- `tree_method="hist"` enables histogram-based splitting → faster training on large datasets
- L2 regularization (`reg_lambda`) + subsampling → controls overfitting
- `eval_metric="aucpr"` optimizes for precision-recall, appropriate for imbalanced data

### 5. LightGBM

```python
LGBMClassifier(n_estimators=300, max_depth=5, learning_rate=0.03,
    subsample=0.8, colsample_bytree=0.8, random_state=42,
    verbose=-1, n_jobs=4)
```

**Why used:**
- Leaf-wise tree growth (vs. level-wise in XGBoost) → faster convergence
- Efficient memory usage with histogram binning
- Strong performance on tabular datasets

---

## 10. Hyperparameter Tuning

### Method: GridSearchCV

```python
GridSearchCV(clone(champion), tuning_grid(family),
    scoring="average_precision",
    cv=StratifiedKFold(3, shuffle=True, random_state=42),
    n_jobs=1, refit=True)
```

### Why GridSearchCV?

- **Exhaustive search** over a defined parameter grid — guarantees finding the best combination within the grid
- **StratifiedKFold(3)** preserves class distribution in each fold, critical for imbalanced data
- Cross-validation is performed **only on training data** — the validation set is never seen during CV

### Tuning Grids

| Model | Parameters Searched |
|---|---|
| Logistic Regression | `C`: [0.01, 0.1, 1.0, 10.0] |
| Decision Tree | `max_depth`: [4, 6, 8], `min_samples_leaf`: [25, 75] |
| Random Forest | `max_depth`: [8, 12], `min_samples_leaf`: [20, 50] |
| XGBoost | `max_depth`: [3, 4, 5], `reg_lambda`: [1.0, 5.0] |
| LightGBM | `max_depth`: [4, 6], `learning_rate`: [0.03, 0.05] |

### Why `scoring="average_precision"`?

Average Precision (area under the Precision-Recall curve) is preferred over accuracy for imbalanced datasets because:
- Accuracy is dominated by the majority class (a "predict all non-default" baseline achieves 80.4%)
- AP focuses on how well the model ranks positive (default) cases
- It is threshold-independent, evaluating the full ranking quality

### Selection Rule

The tuned model replaces the baseline **only if** its validation AP ≥ the untuned baseline AP. This prevents overfitting through hyperparameter search.

**Result:** Logistic Regression with `C = 10.0` was selected (best CV AP: 0.5550).

---

## 11. Model Calibration

### What Is Calibration?

A well-calibrated model's predicted probability P = 0.3 means that ~30% of customers with that score actually default. Calibration matters because the predicted probabilities are presented directly to risk analysts.

### Method: CalibratedClassifierCV (Sigmoid / Platt Scaling)

```python
CalibratedClassifierCV(clone(champion), method="sigmoid",
    cv=StratifiedKFold(3, shuffle=True, random_state=43), n_jobs=1)
```

**How it works:**
1. Fit a logistic regression on the cross-validated predictions of the champion model
2. This maps raw predicted probabilities → calibrated probabilities
3. The calibration is learned on training folds only

### Decision: Uncalibrated Model Kept

| Metric | Raw Model | Sigmoid Calibrated |
|---|---|---|
| Validation Brier Score | 0.12065 | 0.12065 |

Since sigmoid calibration did **not** improve the Brier score, the uncalibrated model was retained. This makes sense because Logistic Regression already outputs probabilities through a sigmoid function — adding another sigmoid on top provides no benefit.

### Calibration Curve (Test Set)

The test-set calibration curve shows predicted vs. observed default rates across 10 quantile bins. The model tracks the ideal diagonal closely, confirming good inherent calibration.

---

## 12. Threshold Optimization

### Why Not Use the Default 0.50?

The default 0.50 threshold assumes equal costs for false positives and false negatives. In credit risk:
- **False Negative** (missed default): the bank loses the outstanding balance
- **False Positive** (false alarm): unnecessary manual review — annoying but cheap

However, the threshold selection strategy depends on the business priority:

### Two Threshold Strategies

| Strategy | Threshold | Test Accuracy | Test Recall | Test F1 |
|---|---|---|---|---|
| **Maximum Accuracy** (selected) | 0.48 | 84.23% | 31.34% | 0.4379 |
| **Maximum F1** | 0.2095 | ~78.5% | 61.73% | 0.5327 |

### How the Accuracy Threshold Was Selected

```python
thresholds = np.linspace(0.20, 0.80, 61)
accs = [accuracy_score(y_val, (proba >= t)) for t in thresholds]
best_threshold = thresholds[np.argmax(accs)]  # → 0.48
```

The threshold is chosen on the **validation set only** — the test set is never used for threshold selection.

### Trade-off Analysis

The dashboard includes an interactive threshold trade-off chart showing how precision, recall, F1, and accuracy change as the threshold moves from 0.05 to 0.95. This lets risk managers choose their own operating point based on business costs.

---

## 13. Evaluation Metrics Explained

### Why Multiple Metrics?

No single metric captures all aspects of model quality. Each metric answers a different question:

| Metric | Question It Answers | Credit Risk Interpretation |
|---|---|---|
| **Accuracy** | What % of all predictions are correct? | Overall correctness; can be misleading with imbalanced data (80.4% baseline) |
| **Precision** | Of customers flagged as default, what % actually default? | How much manual review effort is wasted on false alarms |
| **Recall (Sensitivity)** | Of actual defaulters, what % does the model catch? | What % of real defaults slip through undetected |
| **F1 Score** | Harmonic mean of precision and recall | Balanced measure when both false positives and false negatives matter |
| **ROC-AUC** | How well does the model separate classes across all thresholds? | Ranking quality — do defaulters consistently get higher scores than non-defaulters? |
| **Average Precision (AP)** | Area under the Precision-Recall curve | Better than ROC-AUC for imbalanced data; focuses on positive class ranking |
| **Brier Score** | Mean squared error of predicted probabilities vs. actual outcomes | Calibration quality — are the probability estimates reliable? Lower = better |
| **Confusion Matrix** | Detailed breakdown of TP, TN, FP, FN | Exact counts for cost estimation |

### Confusion Matrix Interpretation (Test Set, Threshold = 0.48)

|  | Predicted: No Default | Predicted: Default |
|---|---|---|
| **Actual: No Default** | 11,685 (TN) | 346 (FP) |
| **Actual: Default** | 2,013 (FN) | 919 (TP) |

- **919 true defaults caught** out of 2,932 actual defaults (31.34% recall)
- **346 false alarms** among 1,265 flagged accounts (72.65% precision)
- The accuracy threshold prioritizes precision over recall — fewer false alarms but more missed defaults

---

## 14. Class Imbalance Handling

The dataset has a ~80/20 non-default/default split. Several strategies address this:

### 1. `class_weight="balanced"` (Tree-Based Models)

Applied to Decision Tree and Random Forest. Automatically adjusts sample weights inversely proportional to class frequency:

```
weight_default = n_total / (2 * n_default)
weight_non_default = n_total / (2 * n_non_default)
```

This makes the model penalize misclassifying the minority class more heavily during training.

### 2. Threshold Tuning

Rather than using the default 0.50 cutoff, the threshold is optimized on the validation set. At T = 0.48, the model achieves the highest overall accuracy that still beats the 80.40% zero-rule baseline.

### 3. Evaluation Metric Choice

Using **Average Precision** (not accuracy) for model selection ensures the ranking quality for the minority class drives the selection decision.

### 4. SMOTE (Notebook Experiments)

Synthetic Minority Over-sampling Technique was explored in the notebooks as an experiment. The production training pipeline does not use SMOTE because threshold tuning and proper metric selection proved sufficient.

---

## 15. Production Results

### Performance Comparison Across Splits

| Metric | Train | Validation | Test |
|---|---|---|---|
| **Accuracy** | 83.77% | 83.71% | **84.23%** |
| **Precision** | 69.70% | 68.62% | **72.65%** |
| **Recall** | 30.43% | 31.11% | **31.34%** |
| **F1 Score** | 0.4236 | 0.4281 | **0.4379** |
| **ROC-AUC** | 0.7964 | 0.8040 | **0.7950** |
| **Average Precision** | 0.5564 | 0.5547 | **0.5670** |
| **Brier Score** | 0.1209 | 0.1206 | **0.1198** |
| **Rows** | 69,825 | 14,962 | 14,963 |
| **Default Rate** | 19.60% | 19.60% | 19.60% |

### Key Observations

1. **Train-Test gap is minimal** — accuracy differs by only 0.46 percentage points, confirming no significant overfitting
2. **Precision is high (72.65%)** — when the model flags a customer, it is correct ~73% of the time
3. **Recall is moderate (31.34%)** — the model catches about 1 in 3 actual defaults; this is a deliberate trade-off for higher precision
4. **ROC-AUC of 0.7950** — the model has good discriminatory power across all thresholds
5. **Brier score of 0.1198** — probabilities are well-calibrated

### Top Features by Permutation Importance

| Rank | Feature | Importance | Std |
|---|---|---|---|
| 1 | `missed_payment_count_12m` | 0.3655 | 0.0009 |
| 2 | `payment_amt_m5` | 0.0212 | 0.0024 |
| 3 | `payment_amt_m2` | 0.0202 | 0.0012 |
| 4 | `payment_amt_m6` | 0.0195 | 0.0021 |
| 5 | `payment_amt_m1` | 0.0194 | 0.0008 |
| 6 | `payment_amt_m4` | 0.0191 | 0.0019 |
| 7 | `payment_amt_m3` | 0.0182 | 0.0027 |
| 8 | `credit_inquiries_6m` | 0.0059 | 0.0002 |

**Key insight:** `missed_payment_count_12m` dominates with ~0.365 importance — an order of magnitude higher than any other feature. This aligns with credit risk domain knowledge: past delinquency is the strongest predictor of future default.

### Why Permutation Importance?

- **Model-agnostic:** works with any classifier, not just tree-based models
- Measures how much model performance degrades when a feature's values are randomly shuffled
- Computed on validation data, not training data, to reflect generalization importance
- Does not measure causal effects — only statistical association captured by the model

---

## 16. Deployment Architecture

### Streamlit Dashboard (4 Pages)

#### Page 1: Overview

- Key performance metrics (accuracy, ROC-AUC, AP, precision)
- Top 8 risk drivers chart (horizontal bar, Plotly)
- Portfolio baseline statistics (total customers, default rate, feature count)

#### Page 2: Assess Customer

- Quick-load preset profiles: Prime (Low Risk), Near-Prime (Moderate Risk), Subprime (High Risk)
- 6 core input fields: Monthly Income, Credit Limit, Outstanding Balance, Employment Type, DTI Ratio, Missed Payments
- Auto-computed credit utilization
- Collapsible advanced section for month-by-month billing/payment history
- Output: PD score, risk classification badge (Low/Moderate/High), key indicators, downloadable CSV

#### Page 3: Batch Scoring

- CSV upload (up to 10 MB, 10,000 rows)
- Template download (`examples/sample_customers.csv`)
- Adjustable decision threshold
- Results table with per-row probabilities and flags, downloadable

#### Page 4: Model Evidence

- Confusion matrix table
- Probability calibration curve (Plotly)
- Decision threshold trade-off chart (accuracy, precision, recall, F1 vs. threshold)
- Model specifications expander

### Caching Strategy

```python
@st.cache_resource
def cached_model(path_str, modified_ts):
    return load_artifact(path_str)
```

- `@st.cache_resource` loads the model once and reuses it across all sessions
- The cache key includes the file's modification timestamp — if the model file is updated, the cache automatically invalidates

### Serialization

The entire pipeline (FeatureEngineer + ColumnTransformer + Classifier) is serialized as a single `joblib` artifact:

```python
artifact = {"pipeline": final, "metadata": metadata}
joblib.dump(artifact, model_path, compress=3)
```

**Why joblib over pickle?**
- Efficient serialization of NumPy arrays and scikit-learn estimators
- `compress=3` reduces file size (6.5 KB compressed)
- The metadata dict travels with the pipeline — threshold, feature importance, reference ranges, and version info are all embedded

### Atomic Model Promotion

```python
temp = output_dir / "models" / "creditguard_model.tmp"
temp.write_bytes(model_path.read_bytes())
temp.replace(output_dir / "models" / "creditguard_model.joblib")
```

Writes to a `.tmp` file first, then atomically renames. This prevents the app from loading a half-written model file.

---

## 17. Safety, Governance & Monitoring

### Input Validation (`validate_inputs`)

| Check | Action |
|---|---|
| Empty or non-DataFrame input | Raises `ValueError` |
| Duplicate column names | Raises `ValueError` |
| Missing required columns | Raises `ValueError` with list |
| Non-numeric values in numeric fields | Raises `ValueError` |
| Infinity values | Raises `ValueError` |
| Negative amounts or counts | Raises `ValueError` |
| Fractional values in count fields | Raises `ValueError` |
| Unknown `employment_type` | Raises `ValueError` |
| All inputs missing for a row | Raises `ValueError` |
| Blank cells | Converted to `NaN` and imputed |

### Formula Injection Prevention (`safe_csv`)

```python
def safe_csv(frame):
    for name in result.select_dtypes(include=["object", "string"]).columns:
        result[name] = result[name].map(lambda v: "'" + v if isinstance(v, str) and
            v.lstrip().startswith(("=", "+", "-", "@", "\t", "\r")) else v)
```

When exporting CSVs, any string starting with `=`, `+`, `-`, `@`, tab, or carriage return is prefixed with a single quote. This prevents spreadsheet formula injection attacks when users open results in Excel.

### Aggregate-Only Monitoring

```python
def log_summary(summary, path):
    """Store aggregate operational metrics only; never inputs, IDs or individual scores."""
```

**What is logged:** timestamp, run_id, row count, threshold, mean probability, flagged count, missing/out-of-range counts, latency, PSI

**What is NOT logged:** customer IDs, individual probabilities, input feature values, PII

This design ensures no personally identifiable information is stored in the monitoring database.

### Population Stability Index (PSI)

```python
def probability_shift(probabilities, reference_counts):
    """PSI on fixed probability bins: distribution change, not measured accuracy."""
```

For batches ≥ 100 rows, PSI compares the current batch's probability distribution against the validation reference:
- PSI < 0.1 → no significant shift
- PSI 0.1–0.25 → moderate shift, investigate
- PSI > 0.25 → significant shift, model retraining may be needed

PSI measures **distribution drift**, not accuracy. True accuracy monitoring requires observed outcomes (did the customer actually default?).

### Out-of-Range Detection

Each prediction includes a count of features falling outside the training data's observed min/max range. This alerts users when the model is extrapolating beyond its training distribution.

---

## 18. Testing Strategy

### Test Suite: 16 Tests (`tests/test_pipeline.py`)

| Test | What It Verifies |
|---|---|
| `test_history_aggregation_and_safe_zero_ratios` | Engineered features (delayed_months, payment_coverage_ratio) compute correctly; zero denominators produce NaN, not inf |
| `test_invalid_inputs_rejected` (5 parametrized) | Negative income, fractional delays, infinity, unknown employment, non-numeric DTI all raise ValueError |
| `test_missing_cells_allowed_but_schema_required` | NaN cells pass through; missing columns and all-NaN rows are rejected |
| `test_caller_cannot_override_engineered_features_or_target` | Injecting fake `payment_coverage_ratio` or `default_next_month` columns does not change predictions |
| `test_batch_and_single_predictions_match` | Scoring 10 rows as a batch produces identical results to scoring each row individually |
| `test_missing_values_and_out_of_range_are_reported` | Missing inputs and extreme values are counted in the output |
| `test_serialized_predictions_are_identical` | Saving and reloading the model via joblib produces byte-identical predictions |
| `test_inference_does_not_refit_training_imputation` | Running inference with extreme values doesn't change the imputer's learned statistics |
| `test_threshold_is_selected_from_validation_probabilities` | Threshold selection logic works correctly; PSI returns 0 for identical distributions |
| `test_training_refuses_partition_overlap` | Overlapping customer IDs across train/val/test raises ValueError |
| `test_csv_duplicates_and_formula_identifiers` | Duplicate CSV headers raise ValueError; formula-starting strings are escaped |
| `test_aggregate_log_does_not_contain_customer_data` | The monitoring database contains row counts but NOT customer IDs or feature values |

### Why These Tests?

The test suite covers critical properties for a financial ML system:

1. **Correctness:** Feature engineering formulas produce expected values
2. **Safety:** Malformed inputs are rejected, not silently processed
3. **Integrity:** The pipeline can't be tricked by injected columns
4. **Consistency:** Batch = single-row; serialized = in-memory
5. **Privacy:** Monitoring logs contain no PII
6. **Reproducibility:** Serialization roundtrip is lossless
7. **Data Leakage Prevention:** Inference doesn't modify training statistics; partitions don't overlap

---

## 19. Project Structure

```
CreditGuard-AI/
│
├── app/
│   └── app.py                           # Streamlit dashboard (4 pages, 473 lines)
│
├── src/
│   ├── __init__.py                      # Package marker
│   ├── preprocessing.py                 # Schema validation, FeatureEngineer, pipeline builder
│   ├── train.py                         # Model comparison, GridSearchCV, calibration, evaluation
│   ├── evaluation.py                    # Metrics computation, threshold selection, PSI
│   └── predict.py                       # Scoring engine, CSV CLI, aggregate monitoring
│
├── tests/
│   ├── test_pipeline.py                 # 16 unit tests covering the full pipeline
│   └── test_app.py                      # Streamlit page smoke tests
│
├── models/
│   ├── creditguard_model.joblib         # Production model artifact (pipeline + metadata)
│   ├── model_metadata.json              # Complete metrics, importance, thresholds, versions
│   ├── creditguard_preprocessor.joblib  # Notebook-era preprocessor (not used by app)
│   └── *.joblib                         # Notebook-era experiment models (not used by app)
│
├── data/
│   ├── raw/                             # Original 100K-row CSV
│   └── processed/
│       ├── creditguard_cleaned.csv      # Deduplicated dataset
│       └── splits/                      # Train/validation/test CSVs and NumPy arrays
│
├── notebooks/
│   ├── 01_Data_Collection_and_Loading.ipynb
│   ├── 02_Exploratory_Data_Analysis.ipynb
│   ├── 03_Feature_Engineering_and_Preparation.ipynb
│   ├── 04_Feature_Selection_Experiments.ipynb
│   └── 05_Machine_Learning_Model_Development.ipynb
│
├── reports/
│   ├── MODEL_CARD.md                    # Model card with metrics and limitations
│   ├── latest_run.json                  # Pointer to the most recent training run
│   ├── prediction_events.sqlite3        # Aggregate monitoring database
│   ├── model_reports/                   # EDA and experiment CSVs from notebooks
│   └── runs/<run_id>/                   # Versioned run artifacts (model, metrics, CV results)
│
├── examples/
│   └── sample_customers.csv             # 10-row template for batch scoring
│
├── docs/
│   ├── Credit Card Default Risk Prediction System.pdf
│   └── ML_Project_Document.docx.pdf
│
├── .streamlit/config.toml               # Streamlit theme configuration
├── .vscode/settings.json                # VS Code Python interpreter settings
├── requirements.txt                     # Full notebook dependencies
├── requirements-runtime.txt             # Pinned runtime dependencies
├── requirements-dev.txt                 # Test dependencies (pytest)
├── pytest.ini                           # Pytest configuration
├── run.ps1                              # Windows launcher script
├── .gitignore                           # Git ignore rules
└── README.md                            # Project README
```

---

## 20. Technology Stack

| Component | Technology | Version | Purpose |
|---|---|---|---|
| Language | Python | 3.11.8 | Core runtime |
| ML Framework | scikit-learn | 1.9.1 | Pipeline, preprocessing, model training, evaluation |
| Gradient Boosting | XGBoost | 3.2.0 | XGBClassifier candidate model |
| Gradient Boosting | LightGBM | 4.7.0 | LGBMClassifier candidate model |
| Data Processing | pandas | 3.1.1 | DataFrame operations, CSV I/O |
| Numerical Computing | NumPy | 2.4.6 | Array operations, metric calculations |
| Scientific Computing | SciPy | 1.17.1 | Statistical functions (dependency) |
| Web Dashboard | Streamlit | 1.67.0 | Interactive UI for model deployment |
| Visualization | Plotly | 7.1.0 | Interactive charts (bar, line, scatter) |
| Serialization | joblib | 1.6.0 | Model persistence with compression |
| Testing | pytest | — | Unit test framework |
| Monitoring | SQLite3 | (stdlib) | Aggregate event logging |

---

## 21. How to Run

### Prerequisites

- Python 3.11 installed on Windows
- Project cloned to local directory

### Quick Start

```powershell
powershell -ExecutionPolicy Bypass -File .\run.ps1
```

The launcher script:
1. Locates or creates a `.venv` virtual environment with Python 3.11
2. Verifies all pinned runtime dependencies are installed
3. Launches Streamlit at `http://localhost:8501`

### Manual Setup

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-runtime.txt
.\.venv\Scripts\python.exe -m streamlit run app/app.py
```

### Retrain the Model

```powershell
.\.venv\Scripts\python.exe -m src.train
```

Options:
- `--data-dir PATH` — read splits from a different folder
- `--threshold-strategy f1` — optimize threshold for F1 instead of accuracy

### Run Tests

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
```

### Batch CLI Scoring

```powershell
.\.venv\Scripts\python.exe -m src.predict examples/sample_customers.csv --output reports/predictions.csv
```

Options:
- `--threshold 0.3` — custom decision threshold
- `--model path/to/model.joblib` — use a different model artifact

---

## 22. Limitations & Future Work

### Known Limitations

1. **Synthetic data:** The model is trained on synthetic labels. Performance metrics do not transfer to real borrowers without validation on actual credit data.
2. **EDA-informed features:** The notebooks performed whole-dataset EDA before splitting, so the test set is not a pristine external holdout. Features were designed with knowledge of the full distribution.
3. **No fairness assessment:** No analysis of disparate impact across protected groups (age, gender, region). Financial regulations may require fairness audits.
4. **No temporal validation:** The data doesn't have a time dimension. Real credit models must demonstrate performance on future (out-of-time) data.
5. **No cost-based evaluation:** The threshold was optimized for accuracy/F1, not for minimizing financial loss. A production system should use asymmetric cost matrices.
6. **Permutation importance ≠ causation:** Feature importance measures statistical association, not causal effects. `missed_payment_count_12m` being important doesn't mean causing missed payments causes default predictions.
7. **Local deployment only:** No authentication, rate limiting, or cloud deployment. Not suitable for public-facing production without additional infrastructure.

### Future Improvements

- Real-data validation with temporal train/test split
- Cost-sensitive threshold optimization using business loss functions
- SHAP values for individual prediction explanations
- Fairness metrics (demographic parity, equalized odds)
- API endpoint (FastAPI) for integration with banking systems
- A/B testing framework for model version comparison
- Automated retraining pipeline triggered by PSI drift alerts

---

## 23. Interview Q&A

### Q1: Why did you choose Logistic Regression over XGBoost or Random Forest?

Logistic Regression achieved the best validation Average Precision with the smallest train-validation gap, indicating less overfitting. In credit risk, model interpretability is valuable for regulatory compliance — LR coefficients directly show each feature's contribution. The ensemble models (Random Forest, XGBoost, LightGBM) did not outperform LR on this dataset, likely because the strongest signal (`missed_payment_count_12m`) has a nearly linear relationship with default probability.

### Q2: How did you handle the class imbalance (80/20 split)?

Three strategies: (1) `class_weight="balanced"` in tree-based models adjusts sample weights inversely proportional to class frequency during training; (2) Model selection used Average Precision instead of accuracy, which focuses on positive-class ranking quality; (3) Threshold optimization on the validation set finds the cutoff that maximizes accuracy while still beating the 80.4% majority-class baseline.

### Q3: How do you prevent data leakage?

Five mechanisms: (1) Customer ID overlap check rejects training if any ID appears in multiple partitions; (2) The scikit-learn Pipeline ensures imputer/scaler statistics are fitted only on training data; (3) FeatureEngineer is stateless — no training-time statistics leak into inference; (4) GridSearchCV uses StratifiedKFold within the training set only; (5) Threshold and calibration decisions use the validation set; the test set is evaluated only after all selections are final.

### Q4: Why is the recall only 31%? Isn't that too low?

The 0.48 threshold was selected to maximize overall accuracy. This deliberately favors precision (72.65%) over recall — meaning when the model flags someone, it's usually correct, but it misses ~69% of actual defaults. This is appropriate when false alarms are costly (e.g., unnecessary credit limit reductions harm customer relationships). If catching more defaults is the priority, the F1-optimized threshold (0.21) achieves 61.7% recall at the cost of lower precision.

### Q5: Explain the difference between ROC-AUC and Average Precision.

Both are threshold-independent. ROC-AUC plots True Positive Rate vs. False Positive Rate — it evaluates how well the model separates both classes and can be misleadingly optimistic with imbalanced data. Average Precision plots Precision vs. Recall — it focuses specifically on the positive (minority) class. For imbalanced credit default prediction, AP is the more informative metric because we care primarily about ranking defaulters correctly.

### Q6: What is the Brier Score and why does it matter?

The Brier Score is the mean squared error between predicted probabilities and actual binary outcomes (0 or 1). A lower score means better calibration. Our model's Brier score of 0.1198 means the predicted probabilities are reliable — when the model says P(default) = 0.3, approximately 30% of such customers actually default. This matters because risk analysts use the probability values directly, not just the binary flag.

### Q7: Why did you use a Pipeline instead of preprocessing separately?

A Pipeline ensures that (1) imputer median values and scaler parameters are computed only on training data during cross-validation — preventing information leakage from validation folds; (2) the entire preprocessing + model is serialized as one object, eliminating version mismatches between preprocessing code and the model; (3) inference is a single call (`pipeline.predict_proba(raw_data)`), reducing the risk of applying transformations in the wrong order.

### Q8: How does the FeatureEngineer prevent manipulation?

The FeatureEngineer always recomputes derived features from raw inputs, ignoring any pre-existing columns with the same names. If a caller passes `payment_coverage_ratio = 9999`, it gets overwritten with the actual ratio calculated from the raw payment and bill columns. A unit test (`test_caller_cannot_override_engineered_features_or_target`) explicitly verifies this behavior.

### Q9: What is Population Stability Index (PSI) and how do you use it?

PSI measures how much the distribution of model predictions has shifted between a reference population (validation set) and a new batch. It's calculated by binning probabilities into 10 equal-width bins and computing the KL-divergence-like metric. PSI < 0.1 means stable; > 0.25 suggests the model may need retraining. We compute PSI for batches ≥ 100 rows and log it in the monitoring database. Importantly, PSI detects distribution drift, not accuracy degradation — accuracy monitoring requires observed default outcomes.

### Q10: Why did you use `add_indicator=True` in SimpleImputer?

`add_indicator=True` creates a binary flag column for each feature that had any missing values. This lets the model learn whether the *fact of missingness* is predictive. For example, if customers with missing income data are more likely to default, the indicator column captures that signal rather than just imputing the median and losing the information.

### Q11: How do you ensure the model artifact is loaded safely?

Three safeguards: (1) `load_artifact()` verifies the loaded object is a dict containing exactly `{"pipeline", "metadata"}` and checks `schema_version == 1`; (2) The model is serialized with `joblib` and only loaded from the project's own `models/` directory; (3) Atomic file promotion (write to `.tmp`, then rename) prevents loading a partially-written file.

### Q12: Why SQLite for monitoring instead of a CSV or JSON file?

SQLite provides concurrent write safety (multiple Streamlit sessions or CLI runs can log simultaneously without corruption), structured queries for analysis, and atomic transactions. It's also zero-dependency (part of Python's stdlib). JSON or CSV files risk corruption under concurrent writes.

### Q13: How would you deploy this to production?

The current deployment is local (Streamlit). For production: (1) Containerize with Docker; (2) Expose a REST API via FastAPI instead of Streamlit for system-to-system integration; (3) Add authentication and rate limiting; (4) Set up CI/CD with automated testing and model validation gates; (5) Store model artifacts in a model registry (MLflow, Vertex AI); (6) Implement automated PSI monitoring with retraining triggers; (7) Add cost-based threshold optimization using historical loss data; (8) Conduct fairness audits before deployment.

### Q14: What's the difference between `StratifiedKFold` and regular `KFold`?

Regular `KFold` splits data into k folds without regard to class distribution — a fold could end up with 95% non-defaults and 5% defaults, making cross-validation noisy. `StratifiedKFold` preserves the original class ratio (~80/20) in every fold, ensuring each fold is representative. This is especially important for imbalanced datasets where random splits can produce folds with very few positive examples.

### Q15: Why compute permutation importance on validation data, not training data?

Permutation importance on training data can be misleading because the model may have memorized training patterns. Computing it on validation data measures which features are important for *generalization*. Additionally, using a subsample (1,500 rows) with 2 repeats keeps the computation fast while providing reliable estimates.

### Q16: Why is `handle_unknown="ignore"` important in OneHotEncoder?

During training, the encoder learns the known categories (Salaried, Self-employed, Contract, Business owner, Unemployed). At inference time, if a new category appears (due to data entry variation), `handle_unknown="ignore"` produces all-zero columns instead of crashing. This makes the pipeline robust to unexpected inputs.

### Q17: What would you do if the model's PSI exceeded 0.25?

A PSI > 0.25 indicates significant distribution shift. Steps: (1) Investigate the source — is it seasonal, a change in customer base, or data quality issues? (2) If it's genuine population drift, retrain the model on recent data; (3) If it's a data quality issue, fix the upstream pipeline; (4) Compare the retrained model's validation metrics against the current champion; (5) Deploy the new model only if it improves on the validation set.

### Q18: How does the threshold trade-off chart help business stakeholders?

The chart shows how precision, recall, F1, and accuracy change as the threshold moves from 0.05 to 0.95. Business stakeholders can identify their preferred operating point: a bank prioritizing fraud prevention might lower the threshold to catch more defaults (higher recall) at the cost of more false alarms (lower precision). A bank concerned about customer experience might raise the threshold to minimize false flags.

### Q19: Why did you keep the uncalibrated model?

Sigmoid calibration (Platt scaling) fits a logistic regression on cross-validated predictions to improve probability estimates. For our Logistic Regression champion, calibration didn't improve the Brier score (both scored 0.12065) because LR already outputs probabilities through a sigmoid function. Adding another sigmoid on top is redundant. We programmatically compare and select: the calibrated model is used only if it achieves a lower Brier score.

### Q20: How do you version and track training runs?

Each training run creates a timestamped directory under `reports/runs/<run_id>/` containing: (1) the serialized model; (2) complete metrics JSON with all evaluation results; (3) cross-validation results CSV; (4) model comparison leaderboard CSV; (5) SHA-256 hashes of all data partitions; (6) Python and library versions. The `model_metadata.json` in `models/` always reflects the current production artifact, and `reports/latest_run.json` points to the most recent run.
