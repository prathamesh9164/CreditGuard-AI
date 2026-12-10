# CreditGuard V2 — Experimental Training & Evaluation Report

- **Run ID:** `20261209T083303875620Z` (Experimental — NOT deployed to production)
- **Generated at (UTC):** `2026-12-09T08:37:27.350511+00:00`
- **Dataset ID:** `creditguard_v2` (100% synthetic LLM-pipeline data)
- **Selected Model:** `Logistic regression` (Feature Set `A`, `15` features)
- **Calibration:** `sigmoid (3 training folds)`
- **Selected Threshold (`f1` on validation):** `0.2626`

## Partition Summary

| Split | Rows | Default Prevalence |
|---|---|---|
| Train | 70,000 | 20.1929% |
| Validation | 15,000 | 20.1933% |
| Holdout Test | 15,000 | 20.1933% |

## Evaluation Metrics (Locked Model & Threshold)

| Metric | Train | Validation | Holdout Test |
|---|---|---|---|
| Accuracy | 77.6143% | 77.6867% | **77.6600%** |
| Precision | 45.8199% | 45.8744% | **45.9116%** |
| Recall | 59.5189% | 58.3691% | **59.6897%** |
| F1 Score | 0.5178 | 0.5137 | **0.5190** |
| MCC | 0.3807 | 0.3762 | **0.3822** |
| ROC-AUC | 0.7831 | 0.7805 | **0.7892** |
| Average Precision | 0.5157 | 0.5099 | **0.5254** |
| Brier Score | 0.1293 | 0.1303 | **0.1278** |
| Log Loss | 0.4124 | 0.4148 | **0.4083** |

- **Holdout Test Confusion Matrix (`[[TN, FP], [FN, TP]]`):** `[[9841, 2130], [1221, 1808]]`

## Production Champion Reference (Different Underlying Dataset)

- **Production Model:** `XGBoost` (Feature Set `B`, `T = 0.59`)
- **Production Test Metrics (V1 Dataset):** Accuracy `84.05%`, ROC-AUC `0.7943`, AP `0.5670`, Brier `0.1198`.
- **Caveat:** The production champion was trained on the older dataset where `missed_payment_count_12m` alone accounted for ~0.784 single-feature ROC-AUC. Direct metric differences do **not** establish a fair model improvement.
