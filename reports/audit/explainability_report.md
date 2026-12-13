# CreditGuard V2 — Explainability Audit Report

- **Audit timestamp (UTC):** `2026-12-10T09:22:05.037219+00:00`
- **Dataset ID:** `creditguard_v2` (100% LLM-generated synthetic data)
- **Model artifact SHA-256:** `2b77066740716a0d79b029102676e76550b67cb20a07dfe2034037c1571d0483`
- **Split manifest SHA-256:** `47ba619a3dc550524c6d8e17ec39531bd824475b784183fc0f81b213bcae3793`
- **Selected model:** `Logistic regression` (Feature Set `A`, `T = 0.2626`)

> **Disclaimer:** Explanations describe statistical model dependence on synthetic validation data only. They do not establish causal effects or real-world credit-risk validity.

## Top 10 Features — Validation Permutation Importance (AP Drop)

| Rank | Feature | Mean Importance | Std |
|---|---|---|---|
| 1 | `missed_payment_count_12m` | 0.027226 | 0.004934 |
| 2 | `credit_utilization` | 0.026563 | 0.009784 |
| 3 | `payment_amt_m3` | 0.024472 | 0.004212 |
| 4 | `payment_amt_m6` | 0.022015 | 0.004527 |
| 5 | `payment_amt_m1` | 0.021904 | 0.003738 |
| 6 | `payment_amt_m2` | 0.021834 | 0.005233 |
| 7 | `payment_amt_m4` | 0.021009 | 0.004223 |
| 8 | `payment_amt_m5` | 0.020545 | 0.004033 |
| 9 | `debt_to_income` | 0.019553 | 0.004148 |
| 10 | `monthly_income` | 0.016534 | 0.002315 |

## SHAP Analysis (`shap.PermutationExplainer (end-to-end calibrated pipeline)`)

- Evaluated on `100` validation rows (`40` background rows).

| Rank | Feature | Mean |SHAP| |
|---|---|---|
| 1 | `credit_utilization` | 0.033073 |
| 2 | `missed_payment_count_12m` | 0.026074 |
| 3 | `monthly_income` | 0.022112 |
| 4 | `credit_limit` | 0.019946 |
| 5 | `debt_to_income` | 0.019757 |
| 6 | `payment_amt_m4` | 0.018322 |
| 7 | `payment_amt_m2` | 0.016296 |
| 8 | `payment_amt_m6` | 0.016108 |
| 9 | `payment_amt_m3` | 0.015641 |
| 10 | `payment_amt_m1` | 0.015286 |

## Representative Individual Explanations (Synthetic Records)

### `low_risk_representative` — Predicted PD: `0.0224` (Base: `0.1746`)
- `monthly_income` = `691746.1` → SHAP `-0.327371`
- `credit_limit` = `1500000.0` → SHAP `+0.212024`
- `bill_amt_m3` = `296552.35` → SHAP `+0.042553`
- `payment_amt_m5` = `331919.65` → SHAP `-0.036573`
- `credit_utilization` = `0.1274` → SHAP `-0.031977`
- `payment_amt_m6` = `298697.55` → SHAP `-0.030882`

### `median_risk_representative` — Predicted PD: `0.1283` (Base: `0.1746`)
- `delay_m3` = `2.0` → SHAP `+0.031441`
- `credit_utilization` = `0.3153` → SHAP `-0.020457`
- `credit_inquiries_6m` = `0.0` → SHAP `-0.014675`
- `monthly_income` = `72162.26` → SHAP `-0.012697`
- `payment_amt_m3` = `49500.79` → SHAP `-0.011892`
- `debt_to_income` = `0.3247` → SHAP `+0.011252`

### `high_risk_representative` — Predicted PD: `0.9628` (Base: `0.1746`)
- `credit_utilization` = `0.9226` → SHAP `+0.128753`
- `missed_payment_count_12m` = `6.0` → SHAP `+0.127416`
- `debt_to_income` = `0.6001` → SHAP `+0.096721`
- `delay_m4` = `3.0` → SHAP `+0.085289`
- `delay_m5` = `3.0` → SHAP `+0.073140`
- `delay_m2` = `3.0` → SHAP `+0.059451`
