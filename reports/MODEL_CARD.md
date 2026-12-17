# CreditGuard AI — Model Card

- **Run ID:** `20261209T083303875620Z`
- **Model:** Logistic regression (`C = 1.0`), Feature Set `A` (15 selected features from 31 raw inputs)
- **Calibration:** `sigmoid (3 training folds)` (`CalibratedClassifierCV`)
- **Dataset Partitions (100,000 synthetic profiles):** `70,000` Train / `15,000` Validation / `15,000` Holdout Test (`20.19%` default prevalence)
- **Operating Decision Threshold:** `0.3185` (selected on validation via `max_recall_at_prec_50`; updated from initial F1-optimal cutoff `0.2626`)

## Evaluation Metrics

| Metric | Validation (`15,000`) | Holdout Test (`15,000`) |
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

## Intended Use

Academic and portfolio demonstration on synthetic credit-risk data. The Streamlit application and CLI report model probability estimates and review flags, **not** automated credit approval or rejection decisions.

## Limitations

- All training, validation, and test data is 100% LLM-pipeline-generated synthetic data; scores do not establish real-world credit-risk performance.
- No real-world temporal generalization, business-cost validation, or regulatory fairness compliance has been established.
- Permutation importance and SHAP values measure statistical model dependence, not causal effects.
- Demographic attributes (`age`, `gender`, `education`, `marital_status`, `region`) are excluded from predictive features and used only for subgroup auditing.

## Reproducibility

Data generation (`src/data_gen.py`), quality validation (`src/data_validate.py`), stratified splitting (`src/split_data.py`), training (`src/train.py`), and explainability/fairness auditing (`src/audit.py`) are reproducible via deterministic seeds and SHA-256 manifests.
