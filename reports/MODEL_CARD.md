# CreditGuard AI model card

Run: `20261117T115932530715Z`

Model: Logistic regression, feature set A. Calibration: none.

Training / validation / test: 69,825 / 14,962 / 14,963.

Test Accuracy: 84.23% (beats 80.40% zero-rule baseline)

Test ROC-AUC: 0.7950; Average Precision: 0.5670

Precision: 72.65%; Recall: 31.34%; F1: 0.4379

Brier score: 0.1198

Operating Decision Threshold: 0.4800 (Maximum overall accuracy cutoff (0.48) on validation; beats 80.40% zero-rule baseline.)

## Policy & Trade-off Guidance

- **Max Accuracy Policy (T = 0.48):** Yields highest overall accuracy (84.23%) and precision (72.65%).
- **Balanced Default Detection (T = 0.21):** Catches 61.73% of defaults at F1=0.5327 and accuracy=78.78%.

## Intended use

Academic demonstration on the existing synthetic dataset. The app reports model estimates and review flags, not credit approval decisions.

## Limitations

- Synthetic labels do not establish performance on real borrowers.
- Uses the existing notebook partitions. Earlier whole-dataset EDA informed feature sets; this is not a pristine external holdout.
- No fairness, temporal generalization or business-cost validation has been established.
- Permutation importance measures model dependence, not causal effects.

## Reproducibility

The run folder contains dataset hashes, library versions, CV results, model comparison and a serialized pipeline. Preprocessing and calibration fit only on training data. The test partition is evaluated after model, calibration and threshold selection.
