# CreditGuard AI model card

Run: `20261114T085401343636Z`

Model: Logistic regression, feature set A. Calibration: none.

Training / validation / test: 69,825 / 14,962 / 14,963.

Test ROC-AUC: 0.7950; average precision: 0.5670; F1: 0.5327; recall: 0.6173; precision: 0.4685; Brier score: 0.1198.

Threshold: 0.2095, selected by validation F1. No business-cost assumptions are asserted.

## Intended use

Academic demonstration on the existing synthetic dataset. The app reports model estimates and review flags, not credit approval decisions.

## Limitations

- Synthetic labels do not establish performance on real borrowers.
- Uses the existing notebook partitions. Earlier whole-dataset EDA informed feature sets; this is not a pristine external holdout.
- No fairness, temporal generalization or business-cost validation has been established.
- Permutation importance measures model dependence, not causal effects.

## Reproducibility

The run folder contains dataset hashes, library versions, CV results, model comparison and a serialized pipeline. Preprocessing and calibration fit only on training data. The test partition is evaluated after model, calibration and threshold selection.
