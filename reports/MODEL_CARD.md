# CreditGuard AI model card

Run: `20261208T085147514985Z`

Model: XGBoost, feature set B. Calibration: none.

Training / validation / test: 69,825 / 14,962 / 14,963.

Test Accuracy: 84.05% (beats 80.40% zero-rule baseline)

Test ROC-AUC: 0.7943; Average Precision: 0.5670

Precision: 74.20%; Recall: 28.55%; F1: 0.4123

Brier score: 0.1198

Operating Decision Threshold: 0.5900 (Maximum overall accuracy cutoff (0.59) on validation; beats 80.40% zero-rule baseline.)

## Policy & Trade-off Guidance

- **Max Accuracy Policy (T = 0.59):** Yields highest overall accuracy (84.05%) and precision (74.20%).
- **Balanced Default Detection (T = 0.24):** Catches 60.37% of defaults at F1=0.5305 and accuracy=79.06%.

## Intended use

Academic demonstration on the existing synthetic dataset. The app reports model estimates and review flags, not credit approval decisions.

## Limitations

- Synthetic LLM-generated labels do not establish performance on real borrowers.
- In this synthetic dataset, missed_payment_count_12m alone accounts for most of the predictive signal (single-feature ROC-AUC ~0.784 vs full model ~0.795).
- Uses the existing notebook partitions. Earlier whole-dataset EDA informed feature sets; this is not a pristine external holdout.
- No fairness, temporal generalization or business-cost validation has been established.
- Permutation importance measures model dependence, not causal effects.

## Reproducibility

The run folder contains dataset hashes, library versions, CV results, model comparison and a serialized pipeline. Preprocessing and calibration fit only on training data. The test partition is evaluated after model, calibration and threshold selection.
